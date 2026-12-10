"""Modul Preprocessing: audit anomali, reindexing kalender harian, filtering seri, dan imputasi group-aware."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    CLEANED_PARQUET,
    COL_COMMODITY,
    COL_DATE,
    COL_MARKET,
    COL_PRICE,
    COL_PROVINCE,
    COMMODITY_PRICE_BOUNDS,
    GROUP_COLS,
    INTERPOLATE_LIMIT_DAYS,
    MARKET_FOLDER_MAP,
    MAX_MISSING_RATE,
    MERGED_RAW_PARQUET,
    MIN_VALID_PRICE,
    RECENT_ACTIVE_DAYS,
    TABLES_DIR,
    VALID_SERIES_METADATA,
)


def _flag_linear_ramps_to_outliers(
    series_prices: pd.Series,
    outlier_mask: pd.Series,
) -> pd.Series:
    """Mendeteksi artefak interpolasi linear (ramp) yang langsung menuju/dari outlier ekstrem.

    Contoh kasus aktual di data mentah: Kalimantan Selatan - Gula Pasir - Pasar Modern
    (Apr-Jun 2024) memiliki salah ketik Rp605.500 yang oleh preprocessing asal diinterpolasi
    linear +Rp14.700/hari selama ~40 hari sehingga 2 hari awal ramp (Rp32.200, Rp46.900)
    masih di bawah batas Rp60.000 namun jelas bagian dari artefak ramp yang sama.
    """
    if not outlier_mask.any():
        return outlier_mask

    prices = series_prices.to_numpy(dtype=float)
    flagged = outlier_mask.to_numpy(dtype=bool).copy()
    n = len(prices)
    diffs = np.diff(prices)

    # Cari tepi kiri (menuju outlier) yang memiliki kemiringan konstan sama dengan hari pertama outlier
    changed = True
    while changed:
        changed = False
        for i in range(1, n - 1):
            if not flagged[i] and flagged[i + 1]:
                step_in = prices[i] - prices[i - 1]
                step_next = prices[i + 1] - prices[i]
                # Jika kemiringan identik (artefak interpolasi linear) dan lonjakan tidak wajar (>25%)
                if (
                    abs(step_in) > 0
                    and np.isclose(step_in, step_next, rtol=1e-4, atol=1e-2)
                    and abs(step_in) / max(abs(prices[i - 1]), 1.0) > 0.25
                ):
                    flagged[i] = True
                    changed = True

        # Cari tepi kanan (keluar dari outlier) dengan pola serupa
        for i in range(n - 2, 0, -1):
            if not flagged[i] and flagged[i - 1]:
                step_prev = prices[i] - prices[i - 1]
                step_out = prices[i + 1] - prices[i]
                if (
                    abs(step_out) > 0
                    and np.isclose(step_prev, step_out, rtol=1e-4, atol=1e-2)
                    and abs(step_out) / max(abs(prices[i + 1]), 1.0) > 0.25
                ):
                    flagged[i] = True
                    changed = True

    return pd.Series(flagged, index=series_prices.index)


def audit_and_clean_anomalies(
    df: pd.DataFrame,
    bounds_map: dict[str, tuple[float, float]] = COMMODITY_PRICE_BOUNDS,
    audit_path: Path | None = TABLES_DIR / "audit_anomalies.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mengaudit harga <= 0 atau anomali digit ekstrem di luar batas wajar komoditas,
    mencatatnya ke tabel audit, dan mengubahnya menjadi NaN sebelum imputasi.
    """
    df_clean = df.copy().sort_values(GROUP_COLS + [COL_DATE]).reset_index(drop=True)

    lower = df_clean[COL_COMMODITY].map(lambda c: bounds_map[c][0])
    upper = df_clean[COL_COMMODITY].map(lambda c: bounds_map[c][1])

    cond_non_pos = df_clean[COL_PRICE].notna() & (df_clean[COL_PRICE] < MIN_VALID_PRICE)
    cond_below = df_clean[COL_PRICE].notna() & (~cond_non_pos) & (df_clean[COL_PRICE] < lower)
    cond_above = df_clean[COL_PRICE].notna() & (df_clean[COL_PRICE] > upper)
    direct_outlier = cond_non_pos | cond_below | cond_above

    # Deteksi artefak linear ramp yang menempel langsung pada outlier ekstrem (group-aware)
    expanded_outlier = direct_outlier.copy()
    affected_groups = df_clean.loc[direct_outlier, GROUP_COLS].drop_duplicates()
    if len(affected_groups) > 0:
        for _, g_key in affected_groups.iterrows():
            mask_grp = (
                (df_clean[COL_PROVINCE] == g_key[COL_PROVINCE])
                & (df_clean[COL_COMMODITY] == g_key[COL_COMMODITY])
                & (df_clean[COL_MARKET] == g_key[COL_MARKET])
            )
            idx = df_clean.index[mask_grp]
            expanded_grp = _flag_linear_ramps_to_outliers(
                df_clean.loc[idx, COL_PRICE],
                direct_outlier.loc[idx],
            )
            expanded_outlier.loc[idx] = expanded_grp

    cond_ramp = expanded_outlier & (~direct_outlier)

    reasons = np.select(
        [cond_non_pos, cond_below, cond_above, cond_ramp],
        ["non_positive_price", "below_domain_bound", "above_domain_bound", "linear_ramp_to_outlier"],
        default="",
    )

    anomalies_df = df_clean.loc[expanded_outlier, [COL_DATE] + GROUP_COLS + [COL_PRICE]].copy()
    anomalies_df = anomalies_df.rename(columns={COL_PRICE: "OriginalPrice"})
    anomalies_df["LowerBound"] = lower.loc[expanded_outlier].values
    anomalies_df["UpperBound"] = upper.loc[expanded_outlier].values
    anomalies_df["Reason"] = reasons[expanded_outlier]
    anomalies_df = anomalies_df.reset_index(drop=True)

    # Ubah seluruh nilai anomali menjadi NaN agar diimputasi ulang secara group-aware
    df_clean.loc[expanded_outlier, COL_PRICE] = np.nan

    if audit_path is not None:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        anomalies_df.to_csv(audit_path, index=False)

    return df_clean, anomalies_df


def reindex_daily_per_series(df: pd.DataFrame) -> pd.DataFrame:
    """Reindexing setiap seri waktu (ProvinceName, CommodityName, MarketType)
    ke frekuensi harian penuh (freq='D') tanpa pernah mencampur antar grup.
    """
    df = df.copy()
    df[COL_DATE] = pd.to_datetime(df[COL_DATE])
    min_date = df[COL_DATE].min()
    max_date = df[COL_DATE].max()
    full_dates = pd.date_range(min_date, max_date, freq="D")

    # Ambil seluruh kombinasi seri yang ada di dataset
    existing_series = df[GROUP_COLS].drop_duplicates().sort_values(GROUP_COLS).reset_index(drop=True)

    # Cartesian product: setiap seri x kalender harian penuh
    n_series = len(existing_series)
    n_days = len(full_dates)
    grid = existing_series.loc[existing_series.index.repeat(n_days)].reset_index(drop=True)
    grid[COL_DATE] = np.tile(full_dates.to_numpy(), n_series)

    # Gabungkan dengan observasi aktual (tanpa duplikasi tanggal)
    df_dedup = df.drop_duplicates(subset=GROUP_COLS + [COL_DATE], keep="last")
    reindexed = grid.merge(
        df_dedup[[COL_DATE] + GROUP_COLS + [COL_PRICE]],
        on=GROUP_COLS + [COL_DATE],
        how="left",
    )

    reindexed = (
        reindexed[[COL_DATE] + GROUP_COLS + [COL_PRICE]]
        .sort_values(GROUP_COLS + [COL_DATE])
        .reset_index(drop=True)
    )
    return reindexed


def _impute_single_series(group: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Imputasi group-aware untuk 1 seri waktu: interpolate(method='time', limit=7) -> ffill -> bfill."""
    g = group.sort_values(COL_DATE).set_index(COL_DATE)
    s = g[COL_PRICE].interpolate(method="time", limit=limit)
    s = s.ffill().bfill()
    g[COL_PRICE] = s
    return g.reset_index()


def filter_and_impute_series(
    df_reindexed: pd.DataFrame,
    max_missing_rate: float = MAX_MISSING_RATE,
    recent_active_days: int = RECENT_ACTIVE_DAYS,
    interpolate_limit: int = INTERPOLATE_LIMIT_DAYS,
    save_path: Path | None = CLEANED_PARQUET,
    audit_table_path: Path | None = TABLES_DIR / "audit_missing_series.csv",
    metadata_path: Path | None = VALID_SERIES_METADATA,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Menyaring seri dengan missing rate > 40% atau tidak aktif di periode terbaru,
    mencatat seluruh 1.020 kombinasi teoretis pada tabel audit, lalu mengimputasi
    seri yang lolos secara group-aware.
    """
    df = df_reindexed.copy()
    df[COL_DATE] = pd.to_datetime(df[COL_DATE])
    min_date = df[COL_DATE].min()
    max_date = df[COL_DATE].max()
    total_days = int((max_date - min_date).days + 1)
    recent_cutoff = max_date - pd.Timedelta(days=recent_active_days)

    all_provinces = sorted(df[COL_PROVINCE].unique())
    all_commodities = sorted(df[COL_COMMODITY].unique())
    all_markets = list(MARKET_FOLDER_MAP.values())

    # Audit seluruh 34 x 10 x 3 = 1.020 kombinasi teoretis
    full_combos = pd.MultiIndex.from_product(
        [all_provinces, all_commodities, all_markets],
        names=GROUP_COLS,
    ).to_frame(index=False)

    valid_obs = df.dropna(subset=[COL_PRICE])
    stats = (
        valid_obs.groupby(GROUP_COLS)
        .agg(
            ValidDays=(COL_DATE, "nunique"),
            FirstValidDate=(COL_DATE, "min"),
            LastValidDate=(COL_DATE, "max"),
        )
        .reset_index()
    )

    audit_df = full_combos.merge(stats, on=GROUP_COLS, how="left")
    audit_df["TotalCalendarDays"] = total_days
    audit_df["ValidDays"] = audit_df["ValidDays"].fillna(0).astype(int)
    audit_df["MissingDays"] = audit_df["TotalCalendarDays"] - audit_df["ValidDays"]
    audit_df["MissingRate"] = audit_df["MissingDays"] / audit_df["TotalCalendarDays"]
    audit_df["MissingRatePct"] = (audit_df["MissingRate"] * 100).round(2)
    audit_df["IsActiveRecent"] = audit_df["LastValidDate"].notna() & (audit_df["LastValidDate"] >= recent_cutoff)

    conditions = [
        audit_df["ValidDays"] == 0,
        audit_df["MissingRate"] > max_missing_rate,
        ~audit_df["IsActiveRecent"],
    ]
    choices = [
        "DROPPED_NOT_IN_RAW",
        "DROPPED_MISSING_GT_40PCT",
        "DROPPED_INACTIVE_RECENT",
    ]
    audit_df["Status"] = np.select(conditions, choices, default="KEPT")
    audit_df["FirstValidDate"] = audit_df["FirstValidDate"].dt.strftime("%Y-%m-%d")
    audit_df["LastValidDate"] = audit_df["LastValidDate"].dt.strftime("%Y-%m-%d")

    if audit_table_path is not None:
        audit_table_path.parent.mkdir(parents=True, exist_ok=True)
        audit_df.to_csv(audit_table_path, index=False)

    # Filter hanya seri yang lolos
    kept_keys = audit_df.loc[audit_df["Status"] == "KEPT", GROUP_COLS].copy()
    df_kept = df.merge(kept_keys, on=GROUP_COLS, how="inner")
    df_kept = df_kept.sort_values(GROUP_COLS + [COL_DATE]).reset_index(drop=True)

    # Catat flag apakah baris hasil imputasi sebelum imputasi dijalankan
    df_kept["IsImputed"] = df_kept[COL_PRICE].isna()

    # Imputasi group-aware: interpolate(method='time', limit=7) -> ffill -> bfill
    # Karena seluruh seri sudah di-reindex harian penuh (freq='D'),
    # interpolasi per seri dengan index Date dijamin terisolasi 100% per grup.
    imputed_parts = []
    for _, grp in df_kept.groupby(GROUP_COLS, sort=False):
        imputed_parts.append(_impute_single_series(grp, limit=interpolate_limit))

    df_cleaned = pd.concat(imputed_parts, ignore_index=True)
    df_cleaned = df_cleaned.sort_values(GROUP_COLS + [COL_DATE]).reset_index(drop=True)

    # Validasi akhir kualitas data bersih
    remaining_na = int(df_cleaned[COL_PRICE].isna().sum())
    non_positive = int((df_cleaned[COL_PRICE] <= 0).sum())
    if remaining_na > 0 or non_positive > 0:
        raise ValueError(
            f"Validasi gagal setelah imputasi: remaining_na={remaining_na}, non_positive={non_positive}"
        )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df_cleaned.to_parquet(save_path, index=False)

    if metadata_path is not None:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        valid_combos = [
            {
                COL_PROVINCE: row[COL_PROVINCE],
                COL_COMMODITY: row[COL_COMMODITY],
                COL_MARKET: row[COL_MARKET],
            }
            for _, row in kept_keys.sort_values(GROUP_COLS).iterrows()
        ]
        metadata = {
            "min_date": min_date.strftime("%Y-%m-%d"),
            "max_date": max_date.strftime("%Y-%m-%d"),
            "total_calendar_days": total_days,
            "total_theoretical_series": int(len(audit_df)),
            "total_kept_series": int(len(kept_keys)),
            "total_dropped_series": int(len(audit_df) - len(kept_keys)),
            "provinces": sorted(kept_keys[COL_PROVINCE].unique().tolist()),
            "commodities": sorted(kept_keys[COL_COMMODITY].unique().tolist()),
            "market_types": sorted(kept_keys[COL_MARKET].unique().tolist()),
            "valid_combinations": valid_combos,
        }
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

    return df_cleaned, audit_df


def run_preprocessing_pipeline(
    input_path: Path = MERGED_RAW_PARQUET,
    save_path: Path = CLEANED_PARQUET,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Menjalankan seluruh tahap preprocessing secara end-to-end."""
    df_raw = pd.read_parquet(input_path)
    df_no_anom, anomalies_df = audit_and_clean_anomalies(df_raw)
    df_reindexed = reindex_daily_per_series(df_no_anom)
    df_cleaned, audit_series_df = filter_and_impute_series(df_reindexed, save_path=save_path)
    return df_cleaned, anomalies_df, audit_series_df


if __name__ == "__main__":
    print("=== MENJALANKAN PIPELINE PREPROCESSING ===")
    cleaned_df, anom_df, series_audit_df = run_preprocessing_pipeline()
    print(f"Total baris anomali dibersihkan : {len(anom_df):,}")
    if len(anom_df) > 0:
        print(
            anom_df.groupby([COL_PROVINCE, COL_COMMODITY, COL_MARKET, "Reason"])
            .agg(Count=("OriginalPrice", "count"), MinPrice=("OriginalPrice", "min"), MaxPrice=("OriginalPrice", "max"))
            .to_string()
        )
    print("\n=== AUDIT STATUS SERI (1.020 KOMBINASI TEORETIS) ===")
    print(series_audit_df["Status"].value_counts().to_string())
    print(f"\nShape dataset bersih            : {cleaned_df.shape}")
    print(f"Total observasi hasil imputasi  : {int(cleaned_df['IsImputed'].sum()):,} ({cleaned_df['IsImputed'].mean()*100:.2f}%)")
    print(f"Missing Price tersisa           : {int(cleaned_df[COL_PRICE].isna().sum())}")
    print(f"Disimpan ke                     : {CLEANED_PARQUET}")
    print(f"Metadata valid disimpan ke      : {VALID_SERIES_METADATA}")
