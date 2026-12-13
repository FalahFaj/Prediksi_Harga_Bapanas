"""Script pelengkap (gap-filler & repair) data tahunan Bapanas (2023 & 2024).

Cara kerja cerdas & hemat waktu:
1. Membaca file tahunan yang belum lengkap (misal `data/raw/2023.csv` atau `data/raw/2024.csv`).
2. Menggabungkan lebih dulu data lokal yang sudah ada di `data/raw/` (misal `bapanas_2024_01.csv`,
   `bapanas_2024_02.csv`) tanpa perlu menembak API ulang.
3. Memetakan secara presisi pasangan `(tanggal, komoditas_id)` mana saja yang:
   - belum ada sama sekali, atau
   - jumlah provinsinya tidak utuh (< 38 baris).
4. Menarik HANYA pasangan `(tanggal, komoditas_id)` yang kurang ke API Bapanas menggunakan
   koneksi Keep-Alive + retry exponential backoff (5x) + auto-checkpoint per request
   (aman di-Ctrl+C kapan saja dan dilanjutkan lagi).
5. Menyimpan hasil akhir yang sudah berurutan rapi, bebas duplikat, dan utuh 2.052 baris/hari.

Contoh penggunaan:
  # 1. Cek audit detail berapa yang bolong di 2023.csv dan 2024.csv (tanpa menembak API)
  python scripts/repair_bapanas_yearly.py --year 2024 --audit-only
  python scripts/repair_bapanas_yearly.py --year 2023 --audit-only

  # 2. Lengkapi seluruh celah tahun 2024 sampai 100% utuh (366 hari = 751.032 baris)
  python scripts/repair_bapanas_yearly.py --year 2024 --workers 5

  # 3a. Lengkapi tahun 2023 HANYA pada rentang tanggal yang sudah ada (2023-12-11 s/d 2023-12-31 -> ~1.5 menit)
  python scripts/repair_bapanas_yearly.py --year 2023 --mode existing-range --workers 5

  # 3b. Lengkapi tahun 2023 PENUH 1 tahun (2023-01-01 s/d 2023-12-31) atau per bulan tertentu
  python scripts/repair_bapanas_yearly.py --year 2023 --mode full-year --workers 5
  python scripts/repair_bapanas_yearly.py --year 2023 --month 1 --workers 5
"""

from __future__ import annotations

import argparse
import calendar
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

import pandas as pd

# Gunakan katalog & fungsi tahan-timeout yang sudah teruji dari scrape_bapanas_monthly.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.scrape_bapanas_monthly import (
    COMMODITY_CATALOG_54,
    CSV_COLUMNS,
    EXPECTED_ROWS_PER_DAY,
    EXPECTED_ROWS_PER_TASK,
    fetch_single_commodity_day,
)

CATALOG_BY_ID: dict[int, dict[str, Any]] = {int(m["komoditas_id"]): m for m in COMMODITY_CATALOG_54}


def _resolve_target_file(raw_dir: Path, year: int, custom_file: Path | None) -> Path:
    """Cari file tahunan (`2023.csv` atau `bapanas_2023.csv`)."""
    if custom_file is not None:
        return custom_file
    p_short = raw_dir / f"{year}.csv"
    p_prefixed = raw_dir / f"bapanas_{year}.csv"
    if p_short.exists():
        return p_short
    if p_prefixed.exists():
        return p_prefixed
    return p_prefixed


def _collect_local_donor_files(raw_dir: Path, year: int, target_file: Path) -> list[Path]:
    """Cari file CSV lokal lain di data/raw/ yang punya data tahun terkait (misal bapanas_2024_01.csv)."""
    donors: list[Path] = []
    for p in sorted(raw_dir.glob("*.csv")):
        if p.resolve() == target_file.resolve():
            continue
        name = p.name.lower()
        if str(year) in name or "3hari" in name:
            donors.append(p)
    return donors


def _load_and_salvage_complete_pairs(
    target_file: Path,
    donor_files: list[Path],
    year: int,
) -> tuple[pd.DataFrame, set[tuple[str, int]], int]:
    """Memuat target_file + donor_files (filter khusus tahun `year`),
    membuang duplikat & grup parsial (<38 provinsi), lalu mengembalikan:
    (df_clean_complete, set_pasangan_lengkap, jumlah_pasangan_dari_donor).
    """
    year_prefix = f"{year}-"
    frames: list[pd.DataFrame] = []

    base_pairs: set[tuple[str, int]] = set()
    if target_file.exists() and target_file.stat().st_size > 0:
        df_base = pd.read_csv(target_file, dtype={"tanggal": str, "provinsi": str, "komoditas": str, "satuan": str})
        df_base = df_base[df_base["tanggal"].str.startswith(year_prefix)].copy()
        df_base = df_base.drop_duplicates(subset=["tanggal", "level_harga_id", "komoditas_id", "provinsi"], keep="last")
        c_base = df_base.groupby(["tanggal", "komoditas_id"]).size()
        base_pairs = {(str(d), int(k)) for d, k in c_base[c_base == EXPECTED_ROWS_PER_TASK].index.tolist()}
        frames.append(df_base)

    for d_path in donor_files:
        try:
            df_d = pd.read_csv(d_path, dtype={"tanggal": str, "provinsi": str, "komoditas": str, "satuan": str})
            if not set(CSV_COLUMNS).issubset(df_d.columns):
                continue
            df_d = df_d[df_d["tanggal"].str.startswith(year_prefix)][CSV_COLUMNS].copy()
            if not df_d.empty:
                frames.append(df_d)
        except Exception:
            continue

    if not frames:
        empty_df = pd.DataFrame(columns=CSV_COLUMNS)
        return empty_df, set(), 0

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["tanggal", "level_harga_id", "komoditas_id", "provinsi"],
        keep="first",
    )

    counts = combined.groupby(["tanggal", "komoditas_id"]).size()
    complete_pairs = {(str(d), int(k)) for d, k in counts[counts == EXPECTED_ROWS_PER_TASK].index.tolist()}

    if complete_pairs:
        valid_keys = pd.DataFrame(list(complete_pairs), columns=["tanggal", "komoditas_id"])
        df_clean = combined.merge(valid_keys, on=["tanggal", "komoditas_id"], how="inner")[CSV_COLUMNS]
    else:
        df_clean = pd.DataFrame(columns=CSV_COLUMNS)

    salvaged_from_donors = len(complete_pairs - base_pairs)
    return df_clean, complete_pairs, salvaged_from_donors


def print_monthly_audit(year: int, complete_pairs: set[tuple[str, int]]) -> None:
    """Menampilkan tabel audit kelengkapan per bulan dalam 1 tahun."""
    print(f"\n--- Rincian Kelengkapan Bulanan Tahun {year} ---")
    print(f"{'Bulan':<10} | {'Hari':>4} | {'Target API':>10} | {'Sudah Ada':>10} | {'Kurang':>8} | {'Lengkap %':>9}")
    print("-" * 66)
    for m in range(1, 13):
        n_days = calendar.monthrange(year, m)[1]
        prefix = f"{year}-{m:02d}-"
        done_m = sum(1 for dt_str, _ in complete_pairs if dt_str.startswith(prefix))
        target_m = n_days * len(COMMODITY_CATALOG_54)
        miss_m = target_m - done_m
        pct = (done_m / target_m) * 100.0
        print(f"{year}-{m:02d}   | {n_days:>4} | {target_m:>10,} | {done_m:>10,} | {miss_m:>8,} | {pct:>8.2f}%")
    print("-" * 66)


def repair_year(
    year: int,
    target_file: Path,
    mode: str = "full-year",
    month: int | None = None,
    start_date_str: str | None = None,
    end_date_str: str | None = None,
    workers: int = 5,
    timeout_sec: float = 30.0,
    max_retries: int = 5,
    use_donors: bool = True,
    audit_only: bool = False,
) -> int:
    raw_dir = target_file.parent
    donors = _collect_local_donor_files(raw_dir, year, target_file) if use_donors else []

    print(f"=== AUDIT & REPAIR BAPANAS TAHUN {year} ===")
    print(f"File utama   : {target_file} ({'ADA' if target_file.exists() else 'BELUM ADA'})")
    if donors:
        print(f"Donor lokal  : {[p.name for p in donors]}")

    df_clean, complete_pairs, salvaged_count = _load_and_salvage_complete_pairs(target_file, donors, year)

    # Tentukan rentang tanggal target
    if start_date_str and end_date_str:
        start_dt = datetime.strptime(start_date_str, "%Y-%m-%d").date()
        end_dt = datetime.strptime(end_date_str, "%Y-%m-%d").date()
    elif month is not None:
        last_d = calendar.monthrange(year, month)[1]
        start_dt = date(year, month, 1)
        end_dt = date(year, month, last_d)
    elif mode == "existing-range" and not df_clean.empty:
        start_dt = datetime.strptime(df_clean["tanggal"].min(), "%Y-%m-%d").date()
        end_dt = datetime.strptime(df_clean["tanggal"].max(), "%Y-%m-%d").date()
    else:
        start_dt = date(year, 1, 1)
        end_dt = date(year, 12, 31)

    n_days = (end_dt - start_dt).days + 1
    target_dates = [start_dt + timedelta(days=i) for i in range(n_days)]

    pending_tasks: list[tuple[date, dict[str, Any]]] = []
    for d in target_dates:
        iso_d = d.strftime("%Y-%m-%d")
        for meta in COMMODITY_CATALOG_54:
            if (iso_d, int(meta["komoditas_id"])) not in complete_pairs:
                pending_tasks.append((d, meta))

    total_scope_tasks = n_days * len(COMMODITY_CATALOG_54)
    done_in_scope = total_scope_tasks - len(pending_tasks)

    print_monthly_audit(year, complete_pairs)
    print(f"Rentang aktif dipilih : {start_dt} s/d {end_dt} ({n_days} hari)")
    print(f"Tambahan dari donor   : +{salvaged_count:,} kombinasi berhasil diselamatkan tanpa API!")
    print(f"Status pada rentang   : {done_in_scope:,} / {total_scope_tasks:,} lengkap ({done_in_scope/total_scope_tasks*100:.2f}%)")
    print(f"Sisa perlu ditarik API: {len(pending_tasks):,} kombinasi (estimasi ~{len(pending_tasks) * 3.8 / max(workers, 1) / 60:.1f} menit dengan {workers} workers)")

    if audit_only:
        print("\n[Mode --audit-only selesai] Tidak ada perubahan file atau request API yang dijalankan.")
        return 0

    # Tulis dulu baseline bersih (+ hasil salvage donor) ke target_file agar langsung tersimpan aman
    target_file.parent.mkdir(parents=True, exist_ok=True)
    if salvaged_count > 0 or not target_file.exists():
        df_sorted = df_clean.sort_values(["tanggal", "level_harga_id", "komoditas_id", "provinsi"]).reset_index(drop=True)
        df_sorted[CSV_COLUMNS].to_csv(target_file, index=False)
        print(f"[Checkpoint] Menyimpan {len(df_sorted):,} baris bersih awal (+donor) ke {target_file}")

    if not pending_tasks:
        print("[SUKSES 100%] Tidak ada celah tersisa pada rentang ini!")
        return 0

    write_header = not target_file.exists() or target_file.stat().st_size == 0
    write_lock = threading.Lock()
    done_count = 0
    retried_tasks = 0
    failed_jobs: list[dict[str, Any]] = []
    t_start = time.time()

    with open(target_file, mode="a", newline="", encoding="utf-8") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
            f_out.flush()

        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(
                    fetch_single_commodity_day,
                    target_date=d,
                    meta=meta,
                    timeout_sec=timeout_sec,
                    max_retries=max_retries,
                ): (d, meta)
                for d, meta in pending_tasks
            }

            try:
                for fut in as_completed(future_map):
                    d, meta = future_map[fut]
                    iso_d = d.strftime("%Y-%m-%d")
                    done_count += 1
                    try:
                        rows, attempts_used = fut.result()
                        if attempts_used > 1:
                            retried_tasks += 1
                        with write_lock:
                            writer.writerows(rows)
                            f_out.flush()
                    except Exception as err:
                        failed_jobs.append(
                            {
                                "tanggal": iso_d,
                                "level_harga_id": meta["level_harga_id"],
                                "komoditas_id": meta["komoditas_id"],
                                "komoditas": meta["komoditas"],
                                "error": str(err),
                            }
                        )
                        print(f"  [GAGAL] {iso_d} | ID {meta['komoditas_id']} ({meta['komoditas']}): {err}")

                    if done_count % 50 == 0 or done_count == len(pending_tasks):
                        elapsed = time.time() - t_start
                        rate = done_count / max(elapsed, 0.1)
                        eta_m = (len(pending_tasks) - done_count) / max(rate, 1e-6) / 60.0
                        print(
                            f"  Progres: {done_count:,}/{len(pending_tasks):,} "
                            f"({done_count / len(pending_tasks) * 100:5.1f}%) | "
                            f"pulih-retry={retried_tasks} | gagal={len(failed_jobs)} | "
                            f"elapsed={elapsed:,.0f}s | ETA={eta_m:.1f} mnt"
                        )
            except KeyboardInterrupt:
                print("\n[Dihentikan pengguna] Semua hasil sejauh ini sudah tersimpan! Jalankan ulang perintah yang sama untuk resume.")
                pool.shutdown(wait=False, cancel_futures=True)
                return 130

    # Deduplikasi & pengurutan akhir
    print("\nMerapikan urutan kronologis dan memverifikasi kelengkapan akhir...")
    df_final = pd.read_csv(target_file, dtype={"tanggal": str, "provinsi": str, "komoditas": str, "satuan": str})
    df_final = (
        df_final.drop_duplicates(subset=["tanggal", "level_harga_id", "komoditas_id", "provinsi"], keep="last")
        .sort_values(["tanggal", "level_harga_id", "komoditas_id", "provinsi"])
        .reset_index(drop=True)
    )
    df_final[CSV_COLUMNS].to_csv(target_file, index=False)

    # Cek kelengkapan pada rentang target
    in_scope = df_final[(df_final["tanggal"] >= start_dt.strftime("%Y-%m-%d")) & (df_final["tanggal"] <= end_dt.strftime("%Y-%m-%d"))]
    expected_rows = n_days * EXPECTED_ROWS_PER_DAY
    per_day = in_scope.groupby("tanggal").size()
    bad_days = int((per_day != EXPECTED_ROWS_PER_DAY).sum()) + (n_days - len(per_day))

    print("\n=== HASIL AKHIR REPAIR ===")
    print(f"File tersimpan        : {target_file}")
    print(f"Total baris keseluruhan: {len(df_final):,} baris ({df_final['tanggal'].nunique()} hari unik)")
    print(f"Baris pada rentang uji: {len(in_scope):,} / {expected_rows:,} baris target")
    print(f"Berhasil pulih retry  : {retried_tasks} request")
    print(f"Hari belum 2.052 baris: {bad_days} hari")

    fail_log = target_file.with_suffix(".failed.json")
    if failed_jobs or bad_days > 0:
        fail_log.write_text(json.dumps(failed_jobs, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[PERHATIAN] Masih ada {len(failed_jobs)} kombinasi gagal -> {fail_log}. Jalankan ulang perintah untuk menambal sisanya.")
        return 1

    if fail_log.exists():
        fail_log.unlink()
    print(f"[SUKSES 100%] Rentang {start_dt} s/d {end_dt} pada {target_file.name} sudah utuh tanpa satu pun komoditas terlewat!")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit & pelengkap otomatis (gap-filler) CSV tahunan Bapanas.")
    p.add_argument("--year", type=int, required=True, choices=[2022, 2023, 2024, 2025, 2026], help="Tahun yang ingin dilengkapi (misal 2023 atau 2024)")
    p.add_argument("--file", type=Path, help="Opsional: path spesifik CSV (default: otomatis cari data/raw/<year>.csv)")
    p.add_argument(
        "--mode",
        choices=["full-year", "existing-range"],
        default="full-year",
        help="'full-year' melengkapi 1 Jan - 31 Des penuh; 'existing-range' hanya menambal tanggal awal..akhir yang sudah ada di file",
    )
    p.add_argument("--month", type=int, choices=range(1, 13), help="Opsional: tambal khusus 1 bulan tertentu saja (1-12)")
    p.add_argument("--start-date", type=str, help="Opsional: batas awal YYYY-MM-DD")
    p.add_argument("--end-date", type=str, help="Opsional: batas akhir YYYY-MM-DD")
    p.add_argument("--workers", type=int, default=5, help="Jumlah worker paralel (default: 5)")
    p.add_argument("--timeout", type=float, default=30.0, help="Timeout baca HTTP per request dalam detik (default: 30)")
    p.add_argument("--retries", type=int, default=5, help="Maksimal retry exponential backoff (default: 5)")
    p.add_argument("--no-donors", action="store_true", help="Nonaktifkan penggabungan otomatis dari file bulanan lokal")
    p.add_argument("--audit-only", action="store_true", help="Hanya tampilkan laporan audit bulanan tanpa mengubah file / request API")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    raw_dir = PROJECT_ROOT / "data" / "raw"
    target_file = _resolve_target_file(raw_dir, args.year, args.file)

    return repair_year(
        year=args.year,
        target_file=target_file,
        mode=args.mode,
        month=args.month,
        start_date_str=args.start_date,
        end_date_str=args.end_date,
        workers=args.workers,
        timeout_sec=args.timeout,
        max_retries=args.retries,
        use_donors=not args.no_donors,
        audit_only=args.audit_only,
    )


if __name__ == "__main__":
    sys.exit(main())
