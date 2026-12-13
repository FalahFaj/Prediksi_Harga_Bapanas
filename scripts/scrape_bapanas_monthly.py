"""Scraper bulanan Panel Harga Pangan Bapanas yang tahan timeout & mendukung auto-resume.

Fitur ketahanan utama:
1. Thread-local HTTP Keep-Alive Session (1 koneksi TLS persisten per worker).
2. Retry otomatis dengan exponential backoff + jitter untuk Timeout, ConnectionError,
   HTTP 429/5xx, maupun respons JSON tidak valid.
3. Checkpoint & Auto-Resume per (tanggal, komoditas_id):
   - Setiap (tanggal, komoditas_id) yang berhasil selalu menghasilkan tepat 38 baris provinsi
     dan langsung di-flush ke CSV.
   - Jika proses terputus (Wi-Fi mati / Ctrl+C / timeout ekstrem), cukup jalankan ulang
     perintah yang sama: pasangan (tanggal, komoditas_id) yang sudah lengkap 38 baris
     otomatis dilewati dan hanya menarik sisanya.
4. Audit kelengkapan akhir: memverifikasi setiap tanggal memiliki tepat 2.052 baris
   (54 komoditas_id x 38 provinsi) dan mencatat job gagal (jika ada) ke file log JSON.

Contoh penggunaan:
  # Tarik 1 bulan penuh (misal Desember 2023 -> data/raw/bapanas_2023_12.csv)
  python scripts/scrape_bapanas_monthly.py --year 2023 --month 12

  # Uji coba rentang tanggal tertentu (misal 20-21 Desember 2023)
  python scripts/scrape_bapanas_monthly.py --start-date 2023-12-20 --end-date 2023-12-21 --output data/raw/test_2hari.csv

  # Gabungkan seluruh file bulanan suatu tahun menjadi 1 file tahunan (bapanas_2023.csv)
  python scripts/scrape_bapanas_monthly.py --merge-year 2023
"""

from __future__ import annotations

import argparse
import calendar
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

API_URL = "https://api-panelhargav2.badanpangan.go.id/api/front/harga-peta-provinsi"

CSV_COLUMNS = [
    "tanggal",
    "level_harga_id",
    "level_harga",
    "komoditas_id",
    "komoditas",
    "satuan",
    "provinsi",
    "harga",
]

# Master 38 Provinsi sesuai skema dataset Bapanas
PROVINCES_38: list[str] = [
    "Aceh",
    "Bali",
    "Banten",
    "Bengkulu",
    "D.I Yogyakarta",
    "DKI Jakarta",
    "Gorontalo",
    "Jambi",
    "Jawa Barat",
    "Jawa Tengah",
    "Jawa Timur",
    "Kalimantan Barat",
    "Kalimantan Selatan",
    "Kalimantan Tengah",
    "Kalimantan Timur",
    "Kalimantan Utara",
    "Kepulauan Bangka Belitung",
    "Kepulauan Riau",
    "Lampung",
    "Maluku",
    "Maluku Utara",
    "Nusa Tenggara Barat",
    "Nusa Tenggara Timur",
    "Papua",
    "Papua Barat",
    "Papua Barat Daya",
    "Papua Pegunungan",
    "Papua Selatan",
    "Papua Tengah",
    "Riau",
    "Sulawesi Barat",
    "Sulawesi Selatan",
    "Sulawesi Tengah",
    "Sulawesi Tenggara",
    "Sulawesi Utara",
    "Sumatera Barat",
    "Sumatera Selatan",
    "Sumatera Utara",
]

# Master 54 komoditas_id lintas 3 level_harga
COMMODITY_CATALOG_54: list[dict[str, Any]] = [
    # Level 1: Produsen (14 komoditas)
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 2, "komoditas": "GKP Tingkat Petani", "satuan": "Rp/Kg"},
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 4, "komoditas": "GKG Tingkat Penggilingan", "satuan": "Rp/Kg"},
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 5, "komoditas": "Beras Medium Penggilingan", "satuan": "Rp/Kg"},
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 6, "komoditas": "Beras Premium Penggilingan", "satuan": "Rp/Kg"},
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 7, "komoditas": "Jagung Pipilan Kering", "satuan": "Rp/Kg"},
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 8, "komoditas": "Kedelai Biji Kering (Lokal)", "satuan": "Rp/Kg"},
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 9, "komoditas": "Bawang Merah", "satuan": "Rp/Kg"},
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 10, "komoditas": "Cabai Merah Keriting", "satuan": "Rp/Kg"},
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 11, "komoditas": "Cabai Rawit Merah", "satuan": "Rp/Kg"},
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 12, "komoditas": "Sapi (Hidup)", "satuan": "Rp/Kg"},
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 13, "komoditas": "Ayam Ras Pedaging (Hidup)", "satuan": "Rp/Kg"},
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 14, "komoditas": "Telur Ayam Ras", "satuan": "Rp/Kg"},
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 125, "komoditas": "Cabai Merah Besar", "satuan": "Rp/Kg"},
    {"level_harga_id": 1, "level_harga": "Produsen", "komoditas_id": 148, "komoditas": "Gula Konsumsi di Petani/Pabrik Gula", "satuan": "Rp/Kg"},
    # Level 2: Pedagang Grosir (13 komoditas)
    {"level_harga_id": 2, "level_harga": "Pedagang Grosir", "komoditas_id": 15, "komoditas": "Beras Premium", "satuan": "Rp/Kg"},
    {"level_harga_id": 2, "level_harga": "Pedagang Grosir", "komoditas_id": 16, "komoditas": "Beras Medium", "satuan": "Rp/Kg"},
    {"level_harga_id": 2, "level_harga": "Pedagang Grosir", "komoditas_id": 17, "komoditas": "Kedelai Biji Kering (Impor)", "satuan": "Rp/Kg"},
    {"level_harga_id": 2, "level_harga": "Pedagang Grosir", "komoditas_id": 18, "komoditas": "Bawang Merah", "satuan": "Rp/Kg"},
    {"level_harga_id": 2, "level_harga": "Pedagang Grosir", "komoditas_id": 19, "komoditas": "Bawang Putih Bonggol", "satuan": "Rp/Kg"},
    {"level_harga_id": 2, "level_harga": "Pedagang Grosir", "komoditas_id": 20, "komoditas": "Cabai Merah Keriting", "satuan": "Rp/Kg"},
    {"level_harga_id": 2, "level_harga": "Pedagang Grosir", "komoditas_id": 21, "komoditas": "Cabai Rawit Merah", "satuan": "Rp/Kg"},
    {"level_harga_id": 2, "level_harga": "Pedagang Grosir", "komoditas_id": 22, "komoditas": "Daging Sapi Murni Tingkat Pemotong/RPH", "satuan": "Rp/Kg"},
    {"level_harga_id": 2, "level_harga": "Pedagang Grosir", "komoditas_id": 23, "komoditas": "Daging Ayam Ras", "satuan": "Rp/Kg"},
    {"level_harga_id": 2, "level_harga": "Pedagang Grosir", "komoditas_id": 24, "komoditas": "Telur Ayam Ras", "satuan": "Rp/Kg"},
    {"level_harga_id": 2, "level_harga": "Pedagang Grosir", "komoditas_id": 25, "komoditas": "Gula Konsumsi", "satuan": "Rp/Kg"},
    {"level_harga_id": 2, "level_harga": "Pedagang Grosir", "komoditas_id": 26, "komoditas": "Minyak Goreng Kemasan Sederhana", "satuan": "Rp/Liter"},
    {"level_harga_id": 2, "level_harga": "Pedagang Grosir", "komoditas_id": 103, "komoditas": "Jagung Tk Peternak", "satuan": "Rp/Kg"},
    # Level 3: Konsumen (27 komoditas)
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 27, "komoditas": "Beras Premium", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 28, "komoditas": "Beras Medium", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 29, "komoditas": "Kedelai Biji Kering (Impor)", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 30, "komoditas": "Bawang Merah", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 31, "komoditas": "Bawang Putih Bonggol", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 32, "komoditas": "Cabai Merah Keriting", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 33, "komoditas": "Cabai Rawit Merah", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 34, "komoditas": "Daging Sapi Murni", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 35, "komoditas": "Daging Ayam Ras", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 36, "komoditas": "Telur Ayam Ras", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 37, "komoditas": "Gula Konsumsi", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 38, "komoditas": "Minyak Goreng Kemasan", "satuan": "Rp/Liter"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 40, "komoditas": "Tepung Terigu (Curah)", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 101, "komoditas": "Minyak Goreng Curah", "satuan": "Rp/Liter"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 102, "komoditas": "Jagung Tk Peternak", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 104, "komoditas": "Ikan Kembung", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 105, "komoditas": "Ikan Tongkol", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 106, "komoditas": "Ikan Bandeng", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 107, "komoditas": "Garam Konsumsi", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 108, "komoditas": "Tepung Terigu Kemasan", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 109, "komoditas": "Beras SPHP", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 126, "komoditas": "Cabai Merah Besar", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 127, "komoditas": "Minyakita", "satuan": "Rp/Liter"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 149, "komoditas": "Daging Kerbau Beku (Impor Luar Negeri)", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 152, "komoditas": "Daging Kerbau Segar (Lokal)", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 165, "komoditas": "Beras Medium Non SPHP", "satuan": "Rp/Kg"},
    {"level_harga_id": 3, "level_harga": "Konsumen", "komoditas_id": 166, "komoditas": "Beras Khusus (Lokal)", "satuan": "Rp/Kg"},
]

EXPECTED_ROWS_PER_TASK = len(PROVINCES_38)  # 38
EXPECTED_ROWS_PER_DAY = len(COMMODITY_CATALOG_54) * EXPECTED_ROWS_PER_TASK  # 2052

_thread_local = threading.local()


def _get_session() -> requests.Session:
    """Mengembalikan HTTP Session per thread agar koneksi TLS Keep-Alive aman & cepat."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": "Mozilla/5.0 (compatible; BapanasAcademicResearch/1.0)",
            }
        )
        _thread_local.session = sess
    return sess


def _parse_price(raw_val: Any) -> float | None:
    """Konversi field rata_rata_geometrik ke float (atau None jika kosong / <= 0)."""
    if raw_val in (None, "", "-"):
        return None
    try:
        val = float(raw_val)
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


def fetch_single_commodity_day(
    target_date: date,
    meta: dict[str, Any],
    timeout_sec: float = 30.0,
    max_retries: int = 5,
    base_backoff: float = 2.0,
) -> tuple[list[dict[str, Any]], int]:
    """Menarik 1 pasangan (tanggal, komoditas_id) dengan retry exponential backoff.

    Mengembalikan (38 baris provinsi standar, jumlah_percobaan).
    Melempar RuntimeError hanya jika seluruh percobaan (1 + max_retries) tetap gagal.
    """
    iso_date = target_date.strftime("%Y-%m-%d")
    dmy = target_date.strftime("%d/%m/%Y")
    params = {
        "level_harga_id": meta["level_harga_id"],
        "komoditas_id": meta["komoditas_id"],
        "period_date": f"{dmy} - {dmy}",
        "multi_status_map[0]": "",
        "multi_province_id[0]": "",
    }

    last_err: Exception | None = None
    total_attempts = max_retries + 1

    for attempt in range(1, total_attempts + 1):
        try:
            sess = _get_session()
            resp = sess.get(API_URL, params=params, timeout=(10.0, timeout_sec))

            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()

            payload = resp.json()
            if payload.get("status") != "success":
                raise ValueError(f"Status API bukan 'success': {payload.get('status')} - {payload.get('message')}")

            items = payload.get("data")
            if not isinstance(items, list):
                raise ValueError(f"Field 'data' bukan list: {type(items)}")

            price_by_prov: dict[str, float | None] = {}
            for item in items:
                p_name = str(item.get("province_name", "")).strip()
                if p_name:
                    price_by_prov[p_name] = _parse_price(item.get("rata_rata_geometrik"))

            # Selalu petakan tepat ke 38 provinsi standar (yang belum ada di API menjadi kosong/NaN)
            rows: list[dict[str, Any]] = []
            for prov in PROVINCES_38:
                val = price_by_prov.get(prov)
                rows.append(
                    {
                        "tanggal": iso_date,
                        "level_harga_id": meta["level_harga_id"],
                        "level_harga": meta["level_harga"],
                        "komoditas_id": meta["komoditas_id"],
                        "komoditas": meta["komoditas"],
                        "satuan": meta["satuan"],
                        "provinsi": prov,
                        "harga": "" if val is None else val,
                    }
                )
            return rows, attempt

        except Exception as exc:
            last_err = exc
            if attempt < total_attempts:
                sleep_s = base_backoff * (2 ** (attempt - 1)) + random.uniform(0.1, 0.9)
                time.sleep(sleep_s)

    raise RuntimeError(
        f"Gagal setelah {total_attempts} percobaan pada ({iso_date}, komoditas_id={meta['komoditas_id']}): {last_err}"
    )


def _load_completed_checkpoint(output_csv: Path) -> set[tuple[str, int]]:
    """Membaca file output yang sudah ada, membersihkan grup yang terpotong (<38 baris),
    dan mengembalikan himpunan (tanggal, komoditas_id) yang sudah lengkap 38 baris.
    """
    if not output_csv.exists() or output_csv.stat().st_size == 0:
        return set()

    df_existing = pd.read_csv(output_csv, dtype={"tanggal": str, "provinsi": str, "komoditas": str, "satuan": str})
    if df_existing.empty:
        return set()

    df_existing = df_existing.drop_duplicates(
        subset=["tanggal", "level_harga_id", "komoditas_id", "provinsi"],
        keep="last",
    )
    counts = df_existing.groupby(["tanggal", "komoditas_id"]).size()
    complete_pairs = set(counts[counts == EXPECTED_ROWS_PER_TASK].index.tolist())

    # Jika ada baris parsial (< 38 provinsi karena proses sebelumnya terputus), tulis ulang hanya yang lengkap
    incomplete_count = int((counts != EXPECTED_ROWS_PER_TASK).sum())
    if incomplete_count > 0:
        print(f"[Resume] Membersihkan {incomplete_count} grup parsial (<38 provinsi) dari file sebelumnya...")
        valid_keys = pd.DataFrame(list(complete_pairs), columns=["tanggal", "komoditas_id"])
        df_clean = df_existing.merge(valid_keys, on=["tanggal", "komoditas_id"], how="inner")
        df_clean[CSV_COLUMNS].to_csv(output_csv, index=False)

    return {(str(dt), int(kid)) for dt, kid in complete_pairs}


def scrape_date_range(
    start_dt: date,
    end_dt: date,
    output_csv: Path,
    workers: int = 4,
    timeout_sec: float = 30.0,
    max_retries: int = 5,
) -> int:
    """Menarik seluruh 54 komoditas x 38 provinsi untuk setiap hari pada [start_dt, end_dt]."""
    if end_dt < start_dt:
        raise ValueError(f"end_date ({end_dt}) lebih kecil dari start_date ({start_dt})")

    n_days = (end_dt - start_dt).days + 1
    all_dates = [start_dt + timedelta(days=i) for i in range(n_days)]
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    completed = _load_completed_checkpoint(output_csv)
    total_tasks = n_days * len(COMMODITY_CATALOG_54)

    pending_tasks: list[tuple[date, dict[str, Any]]] = []
    for d in all_dates:
        iso_d = d.strftime("%Y-%m-%d")
        for meta in COMMODITY_CATALOG_54:
            if (iso_d, int(meta["komoditas_id"])) not in completed:
                pending_tasks.append((d, meta))

    print(f"=== SCRAPER BAPANAS ({start_dt} s/d {end_dt} | {n_days} hari) ===")
    print(f"Target output       : {output_csv}")
    print(f"Total kombinasi API : {total_tasks:,} ({n_days} hari x 54 komoditas)")
    print(f"Sudah selesai       : {len(completed):,} kombinasi (auto-resume)")
    print(f"Akan ditarik        : {len(pending_tasks):,} kombinasi | workers={workers}, timeout={timeout_sec}s, retries={max_retries}")

    if not pending_tasks:
        print("Seluruh data pada rentang ini sudah lengkap 100%. Tidak ada request API tambahan.")
        return 0

    write_header = not output_csv.exists() or output_csv.stat().st_size == 0
    write_lock = threading.Lock()
    done_count = 0
    retried_tasks = 0
    failed_jobs: list[dict[str, Any]] = []
    t_start = time.time()

    with open(output_csv, mode="a", newline="", encoding="utf-8") as f_out:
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

                    if done_count % 27 == 0 or done_count == len(pending_tasks):
                        elapsed = time.time() - t_start
                        rate = done_count / max(elapsed, 0.1)
                        eta_s = (len(pending_tasks) - done_count) / max(rate, 1e-6)
                        print(
                            f"  Progres: {done_count:,}/{len(pending_tasks):,} "
                            f"({done_count / len(pending_tasks) * 100:5.1f}%) | "
                            f"pulih-retry={retried_tasks} | gagal={len(failed_jobs)} | "
                            f"elapsed={elapsed:,.0f}s | ETA={eta_s / 60:.1f} mnt"
                        )
            except KeyboardInterrupt:
                print("\n[Dihentikan pengguna] Checkpoint aman tersimpan! Jalankan ulang perintah yang sama untuk melanjutkan.")
                pool.shutdown(wait=False, cancel_futures=True)
                return 130

    # Rapikan urutan kronologis & deduplikasi akhir
    df_final = pd.read_csv(output_csv, dtype={"tanggal": str, "provinsi": str, "komoditas": str, "satuan": str})
    df_final = (
        df_final.drop_duplicates(subset=["tanggal", "level_harga_id", "komoditas_id", "provinsi"], keep="last")
        .sort_values(["tanggal", "level_harga_id", "komoditas_id", "provinsi"])
        .reset_index(drop=True)
    )
    df_final[CSV_COLUMNS].to_csv(output_csv, index=False)

    expected_total_rows = n_days * EXPECTED_ROWS_PER_DAY
    per_day_counts = df_final.groupby("tanggal").size()
    incomplete_days = per_day_counts[per_day_counts != EXPECTED_ROWS_PER_DAY]

    print("\n=== RINGKASAN AUDIT KELENGKAPAN ===")
    print(f"Total baris tersimpan : {len(df_final):,} / {expected_total_rows:,} baris target")
    print(f"Baris harga terisi    : {int(df_final['harga'].notna().sum()):,} | NaN alami: {int(df_final['harga'].isna().sum()):,}")
    print(f"Berhasil pulih retry  : {retried_tasks} request")
    print(f"Tanggal belum 2.052   : {len(incomplete_days)} hari")

    fail_log_path = output_csv.with_suffix(".failed.json")
    if failed_jobs or len(incomplete_days) > 0:
        fail_log_path.write_text(json.dumps(failed_jobs, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[PERHATIAN] Ada {len(failed_jobs)} kombinasi gagal -> dicatat di {fail_log_path}")
        print("Jalankan ulang perintah yang sama untuk menarik khusus bagian yang belum lengkap.")
        return 1

    if fail_log_path.exists():
        fail_log_path.unlink()
    print("[SUKSES 100%] Seluruh tanggal memiliki tepat 2.052 baris (54 komoditas x 38 provinsi) tanpa celah timeout!")
    return 0


def merge_monthly_to_yearly(year: int, raw_dir: Path) -> int:
    """Menggabungkan seluruh file bapanas_<year>_MM.csv menjadi bapanas_<year>.csv."""
    pattern = f"bapanas_{year}_*.csv"
    files = sorted(raw_dir.glob(pattern))
    if not files:
        print(f"Tidak ditemukan file bulanan dengan pola {raw_dir / pattern}")
        return 1

    print(f"Menggabungkan {len(files)} file bulanan tahun {year}...")
    frames = [pd.read_csv(p, dtype={"tanggal": str}) for p in files]
    merged = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["tanggal", "level_harga_id", "komoditas_id", "provinsi"], keep="last")
        .sort_values(["tanggal", "level_harga_id", "komoditas_id", "provinsi"])
        .reset_index(drop=True)
    )
    out_path = raw_dir / f"bapanas_{year}.csv"
    merged[CSV_COLUMNS].to_csv(out_path, index=False)
    print(
        f"Selesai -> {out_path} ({len(merged):,} baris | "
        f"{merged['tanggal'].min()} s/d {merged['tanggal'].max()} | "
        f"{merged['tanggal'].nunique()} hari unik)"
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scraper bulanan Bapanas tahan timeout + auto-resume.")
    parser.add_argument("--year", type=int, help="Tahun yang ingin ditarik (contoh: 2024)")
    parser.add_argument("--month", type=int, choices=range(1, 13), help="Bulan 1-12 (contoh: 1 untuk Januari)")
    parser.add_argument("--start-date", type=str, help="Opsional: tanggal mulai YYYY-MM-DD (menggantikan --year/--month)")
    parser.add_argument("--end-date", type=str, help="Opsional: tanggal akhir YYYY-MM-DD (menggantikan --year/--month)")
    parser.add_argument("--output", type=Path, help="Path CSV output (default: data/raw/bapanas_YYYY_MM.csv)")
    parser.add_argument("--workers", type=int, default=4, help="Jumlah worker paralel moderat (default: 4)")
    parser.add_argument("--timeout", type=float, default=30.0, help="Batas timeout baca HTTP per request dalam detik (default: 30)")
    parser.add_argument("--retries", type=int, default=5, help="Jumlah maksimal retry per request (default: 5)")
    parser.add_argument("--merge-year", type=int, help="Gabungkan file bulanan bapanas_YYYY_MM.csv menjadi bapanas_YYYY.csv")
    return parser.parse_args()


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"

    args = parse_args()

    if args.merge_year is not None:
        return merge_monthly_to_yearly(args.merge_year, raw_dir)

    if args.start_date and args.end_date:
        start_dt = datetime.strptime(args.start_date, "%Y-%m-%d").date()
        end_dt = datetime.strptime(args.end_date, "%Y-%m-%d").date()
        out_csv = args.output or (raw_dir / f"bapanas_{start_dt:%Y%m%d}_{end_dt:%Y%m%d}.csv")
    elif args.year and args.month:
        last_day = calendar.monthrange(args.year, args.month)[1]
        start_dt = date(args.year, args.month, 1)
        end_dt = date(args.year, args.month, last_day)
        # Batasi agar tidak menarik melampaui tanggal hari ini jika bulan sedang berjalan
        today = date.today()
        if start_dt <= today < end_dt:
            end_dt = today
        out_csv = args.output or (raw_dir / f"bapanas_{args.year}_{args.month:02d}.csv")
    else:
        print("Error: Berikan --year YYYY --month MM, ATAU --start-date YYYY-MM-DD --end-date YYYY-MM-DD, ATAU --merge-year YYYY.")
        return 2

    return scrape_date_range(
        start_dt=start_dt,
        end_dt=end_dt,
        output_csv=out_csv,
        workers=args.workers,
        timeout_sec=args.timeout,
        max_retries=args.retries,
    )


if __name__ == "__main__":
    sys.exit(main())
