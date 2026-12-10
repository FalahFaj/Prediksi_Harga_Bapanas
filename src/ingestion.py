"""Modul Step 0 (Inspeksi) & Data Ingestion dari data/raw/ ke format long standar."""

from pathlib import Path
import pandas as pd

from src.config import (
    COL_COMMODITY,
    COL_DATE,
    COL_MARKET,
    COL_PRICE,
    COL_PROVINCE,
    COMMODITY_SLUG_MAP,
    GROUP_COLS,
    MARKET_FOLDER_MAP,
    MERGED_RAW_PARQUET,
    RAW_DATA_DIR,
    RAW_DATE_COLUMN,
    TABLES_DIR,
)


def _extract_commodity_from_filename(filename: str) -> tuple[str, str]:
    """Ekstrak slug dan nama standar komoditas dari nama file CSV."""
    stem = Path(filename).stem.lower()
    for slug, name in sorted(COMMODITY_SLUG_MAP.items(), key=lambda x: len(x[0]), reverse=True):
        if slug in stem:
            return slug, name
    raise ValueError(f"Tidak dapat memetakan komoditas dari nama file: {filename}")


def discover_raw_files(raw_dir: Path = RAW_DATA_DIR) -> list[dict]:
    """Memetakan seluruh file CSV valid di data/raw/ sambil mengabaikan .ipynb_checkpoints."""
    records: list[dict] = []
    for market_folder, market_label in MARKET_FOLDER_MAP.items():
        market_path = raw_dir / market_folder
        if not market_path.exists():
            continue

        for csv_path in sorted(market_path.rglob("*.csv")):
            # Abaikan file di dalam folder tersembunyi seperti .ipynb_checkpoints
            if any(part.startswith(".") for part in csv_path.relative_to(raw_dir).parts):
                continue

            slug, commodity_name = _extract_commodity_from_filename(csv_path.name)
            records.append(
                {
                    "market_folder": market_folder,
                    "market_type": market_label,
                    "commodity_slug": slug,
                    "commodity_name": commodity_name,
                    "file_path": csv_path,
                }
            )
    return records


def inspect_raw_data(
    raw_dir: Path = RAW_DATA_DIR,
    save_path: Path | None = TABLES_DIR / "step0_raw_inspection.csv",
) -> pd.DataFrame:
    """Inspeksi seluruh file CSV di data/raw/ (Step 0).

    Mengembalikan ringkasan per file: jenis pasar, komoditas, jumlah baris,
    jumlah kolom provinsi, rentang tanggal, missing values, dan nilai <= 0.
    """
    files = discover_raw_files(raw_dir)
    if not files:
        raise FileNotFoundError(f"Tidak ditemukan file CSV di {raw_dir}")

    summary_rows: list[dict] = []
    for item in files:
        df_raw = pd.read_csv(item["file_path"])
        date_col = RAW_DATE_COLUMN if RAW_DATE_COLUMN in df_raw.columns else df_raw.columns[0]
        prov_cols = [c for c in df_raw.columns if c != date_col]

        dates = pd.to_datetime(df_raw[date_col], errors="coerce")
        values = df_raw[prov_cols].apply(pd.to_numeric, errors="coerce")

        total_cells = int(values.size)
        missing_cells = int(values.isna().sum().sum())
        zero_or_neg = int((values <= 0).sum().sum())

        summary_rows.append(
            {
                COL_MARKET: item["market_type"],
                COL_COMMODITY: item["commodity_name"],
                "FileName": item["file_path"].name,
                "DateColumn": date_col,
                "NumRows": int(len(df_raw)),
                "NumProvinceCols": int(len(prov_cols)),
                "MinDate": dates.min().strftime("%Y-%m-%d") if dates.notna().any() else None,
                "MaxDate": dates.max().strftime("%Y-%m-%d") if dates.notna().any() else None,
                "TotalCells": total_cells,
                "MissingCells": missing_cells,
                "MissingPct": round((missing_cells / total_cells) * 100, 2) if total_cells else 0.0,
                "ZeroOrNegCells": zero_or_neg,
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values([COL_MARKET, COL_COMMODITY]).reset_index(drop=True)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(save_path, index=False)

    return summary_df


def load_and_merge_raw_data(
    raw_dir: Path = RAW_DATA_DIR,
    save_path: Path | None = MERGED_RAW_PARQUET,
) -> pd.DataFrame:
    """Membaca seluruh CSV wide-format di data/raw/, melakukan melt ke long format,
    menstandarisasi kolom (Date, ProvinceName, CommodityName, MarketType, Price),
    serta menyimpannya ke Parquet.
    """
    files = discover_raw_files(raw_dir)
    if not files:
        raise FileNotFoundError(f"Tidak ditemukan file CSV di {raw_dir}")

    frames: list[pd.DataFrame] = []
    for item in files:
        df_raw = pd.read_csv(item["file_path"])
        date_col = RAW_DATE_COLUMN if RAW_DATE_COLUMN in df_raw.columns else df_raw.columns[0]
        prov_cols = [c for c in df_raw.columns if c != date_col]

        df_long = df_raw.melt(
            id_vars=[date_col],
            value_vars=prov_cols,
            var_name=COL_PROVINCE,
            value_name=COL_PRICE,
        )
        df_long = df_long.rename(columns={date_col: COL_DATE})
        df_long[COL_COMMODITY] = item["commodity_name"]
        df_long[COL_MARKET] = item["market_type"]
        frames.append(df_long)

    merged = pd.concat(frames, ignore_index=True)
    merged[COL_DATE] = pd.to_datetime(merged[COL_DATE], errors="coerce")
    merged[COL_PRICE] = pd.to_numeric(merged[COL_PRICE], errors="coerce")

    for col in GROUP_COLS:
        merged[col] = merged[col].astype(str).str.strip()

    # Urutkan kronologis per grup
    merged = (
        merged[[COL_DATE, COL_PROVINCE, COL_COMMODITY, COL_MARKET, COL_PRICE]]
        .sort_values(GROUP_COLS + [COL_DATE])
        .reset_index(drop=True)
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(save_path, index=False)

    return merged


if __name__ == "__main__":
    print("=== STEP 0: INSPEKSI DATASET MENTAH ===")
    inspection_df = inspect_raw_data()
    print(f"Total file terinspeksi: {len(inspection_df)}")
    print(inspection_df.to_string(index=False))

    print("\n=== DATA INGESTION (WIDE -> LONG PARQUET) ===")
    merged_df = load_and_merge_raw_data()
    print(f"Shape hasil gabungan: {merged_df.shape}")
    print(f"Rentang tanggal: {merged_df[COL_DATE].min().date()} s/d {merged_df[COL_DATE].max().date()}")
    print(f"Jumlah provinsi unik: {merged_df[COL_PROVINCE].nunique()}")
    print(f"Jumlah komoditas unik: {merged_df[COL_COMMODITY].nunique()}")
    print(f"Jumlah jenis pasar unik: {merged_df[COL_MARKET].nunique()}")
    print(f"Total missing Price: {merged_df[COL_PRICE].isna().sum():,}")
    print(f"Disimpan ke: {MERGED_RAW_PARQUET}")
