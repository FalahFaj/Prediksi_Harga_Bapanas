"""Modul Step 0 (Inspeksi Awal) & Data Ingestion CSV tahunan Bapanas -> Parquet ringkas."""

from pathlib import Path
import re
import numpy as np
import pandas as pd

from src.config import (
    COL_DATE,
    COL_HARGA,
    COL_KOMODITAS,
    COL_KOMODITAS_ID,
    COL_LEVEL,
    COL_LEVEL_ID,
    COL_PROVINSI,
    COL_SATUAN,
    DEDUP_COLS,
    GROUP_COLS,
    MERGED_PARQUET,
    RAW_DATA_DIR,
    RAW_REQUIRED_COLS,
    TABLES_DIR,
)

# Hanya ambil file CSV tahunan di root data/raw/ seperti 2023.csv, 2024.csv, bapanas_2025.csv, bapanas_2026.csv
# (mengabaikan file potongan bulanan bapanas_2024_01.csv, contoh 3hari, atau subfolder PIHPS lama)
YEARLY_CSV_PATTERN = re.compile(r"^(?:bapanas_)?(20\d{2})\.csv$", re.IGNORECASE)


def discover_yearly_csvs(raw_dir: Path = RAW_DATA_DIR) -> list[tuple[int, Path]]:
    """Memetakan file CSV tahunan Bapanas di root data/raw/ secara terurut menurut tahun."""
    matched: dict[int, Path] = {}
    for path in sorted(raw_dir.glob("*.csv")):
        m = YEARLY_CSV_PATTERN.match(path.name)
        if not m:
            continue
        year = int(m.group(1))
        # Jika ada 2025.csv dan bapanas_2025.csv sekaligus, prioritaskan file yang lebih besar
        if year not in matched or path.stat().st_size > matched[year].stat().st_size:
            matched[year] = path
    return sorted(matched.items(), key=lambda x: x[0])


def inspect_raw_data(
    raw_dir: Path = RAW_DATA_DIR,
    tables_dir: Path = TABLES_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Step 0 — Inspeksi menyeluruh seluruh file CSV tahunan Bapanas di data/raw/.

    Menghasilkan & menyimpan 3 tabel audit di reports/tables/:
    1. step0_bapanas_inspection.csv        (ringkasan per file tahunan)
    2. step0_missing_by_year_level.csv     (persentase missing per tahun x level_harga)
    3. step0_commodity_catalog.csv         (katalog lengkap 54 komoditas_id & satuan)
    """
    yearly_files = discover_yearly_csvs(raw_dir)
    if not yearly_files:
        raise FileNotFoundError(
            f"Tidak ditemukan file CSV tahunan (pola 20XX.csv / bapanas_20XX.csv) di {raw_dir}"
        )

    tables_dir.mkdir(parents=True, exist_ok=True)
    file_rows: list[dict] = []
    year_level_frames: list[pd.DataFrame] = []
    catalog_frames: list[pd.DataFrame] = []

    for year, csv_path in yearly_files:
        df = pd.read_csv(csv_path, dtype={COL_DATE: str, COL_PROVINSI: str, COL_KOMODITAS: str, COL_SATUAN: str})
        missing_cols = [c for c in RAW_REQUIRED_COLS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Kolom wajib hilang pada {csv_path.name}: {missing_cols}")

        df[COL_HARGA] = pd.to_numeric(df[COL_HARGA], errors="coerce")
        n_rows = int(len(df))
        n_days = int(df[COL_DATE].nunique())
        n_missing = int(df[COL_HARGA].isna().sum())
        n_nonpos = int((df[COL_HARGA] <= 0).sum())
        n_dups = int(df.duplicated(subset=DEDUP_COLS).sum())

        file_rows.append(
            {
                "Tahun": year,
                "FileName": csv_path.name,
                "SizeMB": round(csv_path.stat().st_size / (1024 * 1024), 2),
                "NumRows": n_rows,
                "UniqueDays": n_days,
                "MinDate": str(df[COL_DATE].min()),
                "MaxDate": str(df[COL_DATE].max()),
                "UniqueKomoditasID": int(df[COL_KOMODITAS_ID].nunique()),
                "UniqueProvinsi": int(df[COL_PROVINSI].nunique()),
                "ValidHarga": n_rows - n_missing,
                "MissingHarga": n_missing,
                "MissingPct": round(n_missing / max(n_rows, 1) * 100.0, 2),
                "NonPositiveHarga": n_nonpos,
                "DuplicateKeys": n_dups,
            }
        )

        yl = (
            df.groupby([COL_LEVEL_ID, COL_LEVEL], as_index=False)
            .agg(
                TotalRows=(COL_HARGA, "size"),
                ValidHarga=(COL_HARGA, "count"),
                MissingHarga=(COL_HARGA, lambda s: int(s.isna().sum())),
                UniqueKomoditasID=(COL_KOMODITAS_ID, "nunique"),
            )
        )
        yl.insert(0, "Tahun", year)
        yl["MissingPct"] = (yl["MissingHarga"] / yl["TotalRows"] * 100.0).round(2)
        year_level_frames.append(yl)

        catalog_frames.append(
            df[[COL_LEVEL_ID, COL_LEVEL, COL_KOMODITAS_ID, COL_KOMODITAS, COL_SATUAN]].drop_duplicates()
        )

    df_files = pd.DataFrame(file_rows)
    df_year_level = pd.concat(year_level_frames, ignore_index=True).sort_values(["Tahun", COL_LEVEL_ID]).reset_index(drop=True)
    df_catalog = (
        pd.concat(catalog_frames, ignore_index=True)
        .drop_duplicates(subset=[COL_KOMODITAS_ID])
        .sort_values([COL_LEVEL_ID, COL_KOMODITAS_ID])
        .reset_index(drop=True)
    )

    df_files.to_csv(tables_dir / "step0_bapanas_inspection.csv", index=False)
    df_year_level.to_csv(tables_dir / "step0_missing_by_year_level.csv", index=False)
    df_catalog.to_csv(tables_dir / "step0_commodity_catalog.csv", index=False)

    return df_files, df_year_level, df_catalog


def load_and_merge_raw_data(
    raw_dir: Path = RAW_DATA_DIR,
    save_path: Path | None = MERGED_PARQUET,
) -> pd.DataFrame:
    """Menggabungkan seluruh CSV tahunan Bapanas, validasi skema, deduplikasi batas tahun,
    optimasi tipe data hemat RAM (float32, int8/int16), dan simpan ke Parquet (~15 MB).
    """
    yearly_files = discover_yearly_csvs(raw_dir)
    if not yearly_files:
        raise FileNotFoundError(f"Tidak ditemukan file CSV tahunan Bapanas di {raw_dir}")

    frames: list[pd.DataFrame] = []
    for _, csv_path in yearly_files:
        df = pd.read_csv(
            csv_path,
            usecols=RAW_REQUIRED_COLS,
            dtype={
                COL_DATE: str,
                COL_LEVEL_ID: np.int8,
                COL_LEVEL: str,
                COL_KOMODITAS_ID: np.int16,
                COL_KOMODITAS: str,
                COL_SATUAN: str,
                COL_PROVINSI: str,
                COL_HARGA: np.float32,
            },
        )
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)

    # Bersihkan whitespace string & konversi tanggal
    merged[COL_DATE] = pd.to_datetime(merged[COL_DATE], format="%Y-%m-%d", errors="coerce")
    for col in [COL_LEVEL, COL_KOMODITAS, COL_SATUAN, COL_PROVINSI]:
        merged[col] = merged[col].astype(str).str.strip()

    # Deduplikasi pada kunci unik (tanggal, level_harga_id, komoditas_id, provinsi)
    before_dedup = len(merged)
    merged = (
        merged.dropna(subset=[COL_DATE])
        .drop_duplicates(subset=DEDUP_COLS, keep="last")
        .sort_values(GROUP_COLS + [COL_DATE])
        .reset_index(drop=True)
    )
    dropped_dups = before_dedup - len(merged)
    if dropped_dups > 0:
        print(f"[Ingestion] Menghapus {dropped_dups:,} baris duplikat lintas batas tahun.")

    # Gunakan tipe category untuk kolom teks berulang agar ukuran Parquet sangat ringkas (~10-18 MB)
    for col in [COL_LEVEL, COL_KOMODITAS, COL_SATUAN, COL_PROVINSI]:
        merged[col] = merged[col].astype("category")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(save_path, index=False, compression="snappy")

    return merged


if __name__ == "__main__":
    print("=== STEP 0: INSPEKSI DATASET TAHUNAN BAPANAS ===")
    df_files, df_yl, df_cat = inspect_raw_data()
    print(df_files.to_string(index=False))

    print("\n=== RINGKASAN MISSING VALUE PER TAHUN x LEVEL HARGA ===")
    print(df_yl.to_string(index=False))

    print(f"\nTotal katalog komoditas_id unik: {len(df_cat)} (nama unik: {df_cat[COL_KOMODITAS].nunique()})")

    print("\n=== MENGGABUNGKAN & MENYIMPAN KE PARQUET RINGKAS ===")
    merged_df = load_and_merge_raw_data()
    size_mb = MERGED_PARQUET.stat().st_size / (1024 * 1024)
    print(f"Shape hasil gabungan : {merged_df.shape[0]:,} baris x {merged_df.shape[1]} kolom")
    print(f"Rentang tanggal      : {merged_df[COL_DATE].min().date()} s/d {merged_df[COL_DATE].max().date()} ({merged_df[COL_DATE].nunique():,} hari)")
    print(f"Provinsi unik        : {merged_df[COL_PROVINSI].nunique()}")
    print(f"Komoditas ID unik    : {merged_df[COL_KOMODITAS_ID].nunique()}")
    print(f"Valid harga          : {int(merged_df[COL_HARGA].notna().sum()):,} | Missing: {int(merged_df[COL_HARGA].isna().sum()):,} ({merged_df[COL_HARGA].isna().mean()*100:.2f}%)")
    print(f"File Parquet siap upload: {MERGED_PARQUET} ({size_mb:.2f} MB)")
