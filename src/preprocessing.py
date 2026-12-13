"""Modul Preprocessing Bapanas (Anti-Leakage & Group-Aware):
1. Audit anomali harga <= 0 & outlier ekstrem (batas dihitung HANYA pada Train Set!).
2. Reindexing kalender harian (freq='D') mulai dari `first_valid_date` tiap seri
   (TIDAK backfill ke belakang untuk 4 DOB Papua / komoditas baru seperti Beras SPHP & Minyakita).
3. Filtering seri layak: panjang aktif >= 180 hari, missing rate <= 40%, aktif di 30 hari terakhir.
4. Imputasi terisolasi per (provinsi, komoditas_id): interpolate(method='time', limit=7) + ffill(limit=7).
5. Menyimpan bapanas_cleaned.parquet + valid_series_catalog.json + tabel audit CSV.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    CLEANED_PARQUET,
    COL_DATE,
    COL_HARGA,
    COL_KOMODITAS,
    COL_KOMODITAS_ID,
    COL_LEVEL,
    COL_LEVEL_ID,
    COL_PROVINSI,
    COL_SATUAN,
    FFILL_LIMIT_DAYS,
    GROUP_COLS,
    INTERPOLATE_LIMIT_DAYS,
    MAX_MISSING_RATE,
    MERGED_PARQUET,
    MIN_ACTIVE_DAYS,
    MIN_VALID_PRICE,
    OUTLIER_IQR_MULTIPLIER,
    OUTLIER_MAX_RATIO_MEDIAN,
    OUTLIER_MIN_RATIO_MEDIAN,
    RECENT_ACTIVE_DAYS,
    TABLES_DIR,
    TEST_HORIZON_DAYS,
    VALID_SERIES_CATALOG,
)


def _compute_train_only_outlier_bounds(df: pd.DataFrame, test_start_date: pd.Timestamp) -> pd.DataFrame:
    """Menghitung batas bawah/atas outlier ekstrem per (provinsi, komoditas_id)
    HANYA dari observasi pada Train Set (tanggal < test_start_date) agar 100% bebas data leakage.
    """
    train_valid = df[(df[COL_DATE] < test_start_date) & (df[COL_HARGA] >= MIN_VALID_PRICE)]
    stats = (
        train_valid.groupby(GROUP_COLS, observed=True)[COL_HARGA]
        .agg(
            q25=lambda s: float(np.nanpercentile(s, 25)),
            median="median",
            q75=lambda s: float(np.nanpercentile(s, 75)),
            n_train="count",
        )
        .reset_index()
    )
    iqr = (stats["q75"] - stats["q25"]).clip(lower=stats["median"] * 0.05)

    # Batas ketat tapi aman untuk komoditas volatil seperti cabai (harus melanggar IQR ekstrem DAN rasio median)
    stats["lower_bound"] = np.minimum(
        stats["q25"] - OUTLIER_IQR_MULTIPLIER * iqr,
        stats["median"] * OUTLIER_MIN_RATIO_MEDIAN,
    ).clip(lower=MIN_VALID_PRICE)
    stats["upper_bound"] = np.maximum(
        stats["q75"] + OUTLIER_IQR_MULTIPLIER * iqr,
        stats["median"] * OUTLIER_MAX_RATIO_MEDIAN,
    )
    return stats[[COL_PROVINSI, COL_KOMODITAS_ID, "median", "lower_bound", "upper_bound"]]


def audit_and_clean_anomalies(
    df: pd.DataFrame,
    test_start_date: pd.Timestamp,
    audit_path: Path | None = TABLES_DIR / "audit_anomalies.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mengaudit nilai harga <= 0 / < MIN_VALID_PRICE dan salah ketik ekstrem per seri
    (berbasis batas Train Set), lalu mengubahnya menjadi NaN sebelum imputasi.
    """
    out = df.copy()
    bounds = _compute_train_only_outlier_bounds(out, test_start_date)
    out = out.merge(bounds, on=GROUP_COLS, how="left")

    has_price = out[COL_HARGA].notna()
    cond_nonpos = has_price & (out[COL_HARGA] < MIN_VALID_PRICE)
    cond_low = has_price & (~cond_nonpos) & out["lower_bound"].notna() & (out[COL_HARGA] < out["lower_bound"])
    cond_high = has_price & out["upper_bound"].notna() & (out[COL_HARGA] > out["upper_bound"])
    is_anom = cond_nonpos | cond_low | cond_high

    reasons = np.select(
        [cond_nonpos, cond_low, cond_high],
        ["non_positive_or_tiny", "below_extreme_bound", "above_extreme_bound"],
        default="",
    )

    anom_df = out.loc[
        is_anom,
        [COL_DATE, COL_PROVINSI, COL_LEVEL, COL_KOMODITAS_ID, COL_KOMODITAS, COL_HARGA, "median", "lower_bound", "upper_bound"],
    ].copy()
    anom_df = anom_df.rename(columns={COL_HARGA: "OriginalHarga", "median": "TrainMedian"})
    anom_df["Reason"] = reasons[is_anom]
    anom_df = anom_df.reset_index(drop=True)

    out.loc[is_anom, COL_HARGA] = np.nan
    out = out.drop(columns=["median", "lower_bound", "upper_bound"])

    if audit_path is not None:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        anom_df.to_csv(audit_path, index=False)

    return out, anom_df


def filter_reindex_and_impute(
    df: pd.DataFrame,
    min_active_days: int = MIN_ACTIVE_DAYS,
    max_missing_rate: float = MAX_MISSING_RATE,
    recent_active_days: int = RECENT_ACTIVE_DAYS,
    interpolate_limit: int = INTERPOLATE_LIMIT_DAYS,
    ffill_limit: int = FFILL_LIMIT_DAYS,
    save_path: Path | None = CLEANED_PARQUET,
    audit_path: Path | None = TABLES_DIR / "audit_series_filtering.csv",
    catalog_path: Path | None = VALID_SERIES_CATALOG,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pipeline inti Bapanas per seri (provinsi, komoditas_id):
    1. Hitung first_valid_date & last_valid_date setiap seri (TANPA backfill sebelum seri aktif!).
    2. Terapkan 3 syarat filtering seri (panjang >= 180 hari, missing <= 40%, aktif 30 hari terakhir).
    3. Reindex freq='D' dari first_valid_date s/d global_max_date untuk seri yang lolos.
    4. Imputasi terisolasi per grup: interpolate(method='time', limit=7) -> ffill(limit=7).
    """
    df = df.copy()
    df[COL_DATE] = pd.to_datetime(df[COL_DATE])
    for col in [COL_PROVINSI, COL_LEVEL, COL_KOMODITAS, COL_SATUAN]:
        df[col] = df[col].astype(str)

    global_min_date = df[COL_DATE].min()
    global_max_date = df[COL_DATE].max()
    recent_cutoff = global_max_date - pd.Timedelta(days=recent_active_days)

    # Katalog seluruh kombinasi teoretis (38 provinsi x 54 komoditas_id = 2.052 seri)
    meta_komoditas = (
        df[[COL_LEVEL_ID, COL_LEVEL, COL_KOMODITAS_ID, COL_KOMODITAS, COL_SATUAN]]
        .drop_duplicates(subset=[COL_KOMODITAS_ID])
        .sort_values([COL_LEVEL_ID, COL_KOMODITAS_ID])
    )
    all_provs = sorted(df[COL_PROVINSI].unique().tolist())

    grid_rows = []
    for p in all_provs:
        tmp = meta_komoditas.copy()
        tmp[COL_PROVINSI] = p
        grid_rows.append(tmp)
    all_series_df = pd.concat(grid_rows, ignore_index=True)

    # Statistik observasi valid per seri
    valid_df = df.dropna(subset=[COL_HARGA])
    valid_stats = (
        valid_df.groupby(GROUP_COLS, as_index=False)
        .agg(
            ValidDays=(COL_DATE, "nunique"),
            FirstValidDate=(COL_DATE, "min"),
            LastValidDate=(COL_DATE, "max"),
        )
    )

    audit_df = all_series_df.merge(valid_stats, on=GROUP_COLS, how="left")
    audit_df["ValidDays"] = audit_df["ValidDays"].fillna(0).astype(int)
    audit_df["ActiveSpanDays"] = np.where(
        audit_df["FirstValidDate"].notna(),
        (global_max_date - audit_df["FirstValidDate"]).dt.days + 1,
        0,
    ).astype(int)
    audit_df["MissingInActiveSpan"] = (audit_df["ActiveSpanDays"] - audit_df["ValidDays"]).clip(lower=0)
    audit_df["MissingRateActive"] = np.where(
        audit_df["ActiveSpanDays"] > 0,
        audit_df["MissingInActiveSpan"] / audit_df["ActiveSpanDays"],
        1.0,
    )
    audit_df["MissingRatePct"] = (audit_df["MissingRateActive"] * 100.0).round(2)
    audit_df["IsActiveRecent"] = audit_df["LastValidDate"].notna() & (audit_df["LastValidDate"] >= recent_cutoff)

    conditions = [
        audit_df["ValidDays"] == 0,
        audit_df["ActiveSpanDays"] < min_active_days,
        audit_df["MissingRateActive"] > max_missing_rate,
        ~audit_df["IsActiveRecent"],
    ]
    choices = [
        "DROPPED_NEVER_ACTIVE",
        "DROPPED_LT_180_DAYS",
        "DROPPED_MISSING_GT_40PCT",
        "DROPPED_INACTIVE_RECENT",
    ]
    audit_df["Status"] = np.select(conditions, choices, default="KEPT")

    kept_audit = audit_df[audit_df["Status"] == "KEPT"].copy().sort_values([COL_LEVEL_ID, COL_KOMODITAS_ID, COL_PROVINSI])
    kept_lookup = {
        (row[COL_PROVINSI], int(row[COL_KOMODITAS_ID])): row
        for _, row in kept_audit.iterrows()
    }

    # Reindex & imputasi group-aware HANYA untuk seri yang lolos filter (mulai dari first_valid_date masing-masing!)
    df_kept_raw = df.merge(kept_audit[GROUP_COLS], on=GROUP_COLS, how="inner")
    cleaned_parts: list[pd.DataFrame] = []
    remaining_na_map: dict[tuple[str, int], int] = {}

    for (prov, kid), grp in df_kept_raw.groupby(GROUP_COLS, sort=False):
        meta = kept_lookup[(prov, int(kid))]
        first_dt = pd.Timestamp(meta["FirstValidDate"])
        daily_idx = pd.date_range(first_dt, global_max_date, freq="D")

        g = (
            grp[[COL_DATE, COL_HARGA]]
            .drop_duplicates(subset=[COL_DATE], keep="last")
            .set_index(COL_DATE)
            .reindex(daily_idx)
        )
        was_missing = g[COL_HARGA].isna()

        # Imputasi terisolasi per seri: interpolate(time, limit=7) lalu ffill(limit=7)
        s = g[COL_HARGA].interpolate(method="time", limit=interpolate_limit)
        s = s.ffill(limit=ffill_limit)

        rem_na = int(s.isna().sum())
        remaining_na_map[(prov, int(kid))] = rem_na

        part = pd.DataFrame(
            {
                COL_DATE: daily_idx,
                COL_LEVEL_ID: np.int8(meta[COL_LEVEL_ID]),
                COL_LEVEL: str(meta[COL_LEVEL]),
                COL_KOMODITAS_ID: np.int16(kid),
                COL_KOMODITAS: str(meta[COL_KOMODITAS]),
                COL_SATUAN: str(meta[COL_SATUAN]),
                COL_PROVINSI: str(prov),
                COL_HARGA: s.to_numpy(dtype=np.float32),
                "is_imputed": (was_missing & s.notna()).to_numpy(dtype=bool),
            }
        )
        cleaned_parts.append(part)

    df_cleaned = pd.concat(cleaned_parts, ignore_index=True)
    df_cleaned = df_cleaned.sort_values(GROUP_COLS + [COL_DATE]).reset_index(drop=True)

    # Optimasi RAM dengan category dtype
    for col in [COL_LEVEL, COL_KOMODITAS, COL_SATUAN, COL_PROVINSI]:
        df_cleaned[col] = df_cleaned[col].astype("category")

    # Catat sisa NaN pasca limit imputasi pada tabel audit
    audit_df["RemainingNaAfterImpute"] = [
        remaining_na_map.get((r[COL_PROVINSI], int(r[COL_KOMODITAS_ID])), 0)
        for _, r in audit_df.iterrows()
    ]
    audit_df["FirstValidDate"] = audit_df["FirstValidDate"].dt.strftime("%Y-%m-%d")
    audit_df["LastValidDate"] = audit_df["LastValidDate"].dt.strftime("%Y-%m-%d")

    if audit_path is not None:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_df.to_csv(audit_path, index=False)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df_cleaned.to_parquet(save_path, index=False, compression="snappy")

    if catalog_path is not None:
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        kept_records = [
            {
                COL_PROVINSI: row[COL_PROVINSI],
                COL_LEVEL_ID: int(row[COL_LEVEL_ID]),
                COL_LEVEL: row[COL_LEVEL],
                COL_KOMODITAS_ID: int(row[COL_KOMODITAS_ID]),
                COL_KOMODITAS: row[COL_KOMODITAS],
                COL_SATUAN: row[COL_SATUAN],
                "first_valid_date": row["FirstValidDate"],
                "last_valid_date": row["LastValidDate"],
                "active_span_days": int(row["ActiveSpanDays"]),
                "missing_rate_pct": float(row["MissingRatePct"]),
            }
            for _, row in audit_df[audit_df["Status"] == "KEPT"].sort_values([COL_LEVEL_ID, COL_KOMODITAS_ID, COL_PROVINSI]).iterrows()
        ]
        catalog = {
            "global_min_date": global_min_date.strftime("%Y-%m-%d"),
            "global_max_date": global_max_date.strftime("%Y-%m-%d"),
            "total_theoretical_series": int(len(audit_df)),
            "total_kept_series": int(len(kept_records)),
            "total_dropped_series": int(len(audit_df) - len(kept_records)),
            "filter_rules": {
                "min_active_days": min_active_days,
                "max_missing_rate": max_missing_rate,
                "recent_active_days": recent_active_days,
                "interpolate_limit_days": interpolate_limit,
                "ffill_limit_days": ffill_limit,
            },
            "valid_series": kept_records,
        }
        with open(catalog_path, "w", encoding="utf-8") as f:
            json.dump(catalog, f, indent=2, ensure_ascii=False)

    return df_cleaned, audit_df


def run_preprocessing_pipeline(
    input_path: Path = MERGED_PARQUET,
    save_path: Path = CLEANED_PARQUET,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Menjalankan seluruh tahap preprocessing Bapanas secara end-to-end."""
    df_raw = pd.read_parquet(input_path)
    df_raw[COL_DATE] = pd.to_datetime(df_raw[COL_DATE])
    max_date = df_raw[COL_DATE].max()
    test_start_date = max_date - pd.Timedelta(days=TEST_HORIZON_DAYS - 1)

    df_no_anom, anom_df = audit_and_clean_anomalies(df_raw, test_start_date=test_start_date)
    df_cleaned, audit_df = filter_reindex_and_impute(df_no_anom, save_path=save_path)
    return df_cleaned, anom_df, audit_df


if __name__ == "__main__":
    print("=== MENJALANKAN PIPELINE PREPROCESSING BAPANAS ===")
    cleaned, anomalies, series_audit = run_preprocessing_pipeline()
    print(f"Total anomali ekstrem dibersihkan : {len(anomalies):,}")
    print("\n--- Status Filtering Seri (2.052 kombinasi teoretis) ---")
    print(series_audit["Status"].value_counts().to_string())
    print("\n--- Seri Lolos per Level Harga ---")
    print(series_audit[series_audit["Status"] == "KEPT"].groupby(COL_LEVEL).size().to_string())
    print(f"\nShape dataset bersih              : {cleaned.shape[0]:,} baris x {cleaned.shape[1]} kolom")
    print(f"Total baris hasil imputasi        : {int(cleaned['is_imputed'].sum()):,} ({cleaned['is_imputed'].mean()*100:.2f}%)")
    print(f"Sisa NaN (jeda > 14 hari alami)   : {int(cleaned[COL_HARGA].isna().sum()):,}")
    print(f"Disimpan ke                       : {CLEANED_PARQUET}")
    print(f"Katalog seri valid disimpan ke    : {VALID_SERIES_CATALOG}")
