"""Modul Feature Engineering (100% rekursif, group-aware, dan bebas data leakage)."""

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_COLS,
    CLEANED_PARQUET,
    COL_COMMODITY,
    COL_DATE,
    COL_MARKET,
    COL_PRICE,
    COL_PROVINCE,
    FEATURE_COLS,
    FEATURES_PARQUET,
    GROUP_COLS,
    LAG_DAYS,
    NUMERIC_FEATURE_COLS,
    ROLLING_MEAN_WINDOWS,
    ROLLING_MINMAX_WINDOWS,
    ROLLING_STD_WINDOWS,
)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan fitur kalender dan representasi siklikal (sin/cos month & dow).

    100% dapat dihitung secara deterministik untuk tanggal masa depan mana pun.
    """
    out = df.copy()
    dt = pd.to_datetime(out[COL_DATE])

    out["day_of_week"] = dt.dt.day_of_week.astype(np.int8)
    out["day_of_month"] = dt.dt.day.astype(np.int8)
    out["month"] = dt.dt.month.astype(np.int8)
    out["quarter"] = dt.dt.quarter.astype(np.int8)
    out["week_of_year"] = dt.dt.isocalendar().week.astype(np.int16)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(np.int8)

    out["sin_month"] = np.sin(2.0 * np.pi * out["month"] / 12.0).astype(np.float32)
    out["cos_month"] = np.cos(2.0 * np.pi * out["month"] / 12.0).astype(np.float32)
    out["sin_dow"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0).astype(np.float32)
    out["cos_dow"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0).astype(np.float32)

    return out


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan lag features, rolling window statistics (setelah shift(1)),
    dan momentum harga secara STRICTLY group-aware per (ProvinceName, CommodityName, MarketType).
    """
    # WAJIB urutkan menaik berdasarkan grup + tanggal sebelum shift/rolling
    out = df.sort_values(GROUP_COLS + [COL_DATE]).reset_index(drop=True).copy()

    grouped_price = out.groupby(GROUP_COLS, sort=False)[COL_PRICE]

    # 1. Lag Features
    for lag in LAG_DAYS:
        out[f"lag_{lag}"] = grouped_price.shift(lag).astype(np.float32)

    # Lag tambahan khusus perhitungan pct_change_7 (lag_1 vs lag_8)
    lag_8 = grouped_price.shift(8)

    # 2. Rolling Window Statistics — WAJIB pakai shift(1) terlebih dahulu agar bebas leakage
    shifted_price = grouped_price.shift(1)
    # Buat groupby baru di atas series yang sudah di-shift(1) menggunakan kunci grup yang sama
    shifted_grouped = shifted_price.groupby(
        [out[COL_PROVINCE], out[COL_COMMODITY], out[COL_MARKET]],
        sort=False,
    )

    for w in ROLLING_MEAN_WINDOWS:
        out[f"rolling_mean_{w}"] = (
            shifted_grouped.rolling(window=w, min_periods=w)
            .mean()
            .reset_index(level=[0, 1, 2], drop=True)
            .astype(np.float32)
        )

    for w in ROLLING_STD_WINDOWS:
        std_vals = (
            shifted_grouped.rolling(window=w, min_periods=w)
            .std(ddof=1)
            .reset_index(level=[0, 1, 2], drop=True)
        )
        # Hilangkan noise floating-point (< Rp0.01) akibat catastrophic cancellation pada seri konstan
        out[f"rolling_std_{w}"] = std_vals.where(std_vals.isna() | (std_vals >= 1e-2), 0.0).astype(np.float32)

    for w in ROLLING_MINMAX_WINDOWS:
        out[f"rolling_min_{w}"] = (
            shifted_grouped.rolling(window=w, min_periods=w)
            .min()
            .reset_index(level=[0, 1, 2], drop=True)
            .astype(np.float32)
        )
        out[f"rolling_max_{w}"] = (
            shifted_grouped.rolling(window=w, min_periods=w)
            .max()
            .reset_index(level=[0, 1, 2], drop=True)
            .astype(np.float32)
        )

    # 3. Momentum / Perubahan Harga (hanya memakai nilai masa lalu)
    out["pct_change_1"] = ((out["lag_1"] - out["lag_2"]) / out["lag_2"]).astype(np.float32)
    out["pct_change_7"] = ((out["lag_1"] - lag_8) / lag_8).astype(np.float32)

    return out


def compute_single_step_features(
    history_prices: np.ndarray | list[float],
    target_date: pd.Timestamp,
    province: str,
    market_type: str,
) -> dict[str, Any]:
    """Menghitung 1 baris fitur secara rekursif untuk tanggal `target_date`
    berdasarkan array riwayat harga harian berurutan menaik sampai hari (t-1).

    Menjamin konsistensi 100% antara pipeline training (features.py) dan inferensi rekursif (forecaster.py).
    Minimal membutuhkan 30 hari riwayat harga terakhir.
    """
    hist = np.asarray(history_prices, dtype=np.float64)
    if len(hist) < 30:
        raise ValueError(f"Minimal 30 hari riwayat harga dibutuhkan, ditemukan {len(hist)} hari.")

    dt = pd.Timestamp(target_date)
    dow = int(dt.day_of_week)
    month = int(dt.month)

    last_7 = hist[-7:]
    last_14 = hist[-14:]
    last_30 = hist[-30:]

    lag_1 = float(hist[-1])
    lag_2 = float(hist[-2])
    lag_8 = float(hist[-8])

    return {
        COL_PROVINCE: province,
        COL_MARKET: market_type,
        "lag_1": lag_1,
        "lag_2": lag_2,
        "lag_3": float(hist[-3]),
        "lag_7": float(hist[-7]),
        "lag_14": float(hist[-14]),
        "lag_21": float(hist[-21]),
        "lag_30": float(hist[-30]),
        "rolling_mean_7": float(np.mean(last_7)),
        "rolling_mean_14": float(np.mean(last_14)),
        "rolling_mean_30": float(np.mean(last_30)),
        "rolling_std_7": float(np.std(last_7, ddof=1)),
        "rolling_std_30": float(np.std(last_30, ddof=1)),
        "rolling_min_7": float(np.min(last_7)),
        "rolling_max_7": float(np.max(last_7)),
        "pct_change_1": float((lag_1 - lag_2) / lag_2),
        "pct_change_7": float((lag_1 - lag_8) / lag_8),
        "day_of_week": dow,
        "day_of_month": int(dt.day),
        "month": month,
        "quarter": int(dt.quarter),
        "week_of_year": int(dt.isocalendar().week),
        "is_weekend": int(dow >= 5),
        "sin_month": float(np.sin(2.0 * np.pi * month / 12.0)),
        "cos_month": float(np.cos(2.0 * np.pi * month / 12.0)),
        "sin_dow": float(np.sin(2.0 * np.pi * dow / 7.0)),
        "cos_dow": float(np.cos(2.0 * np.pi * dow / 7.0)),
    }


def verify_no_leakage_and_group_isolation(
    df_features: pd.DataFrame,
    df_cleaned: pd.DataFrame,
    n_sample_series: int = 15,
) -> dict[str, Any]:
    """Audit otomatis anti-leakage & isolasi grup:
    1. Memastikan tidak ada NaN atau nilai infinite pada fitur numerik.
    2. Memverifikasi lag_1, rolling_mean_7, rolling_std_30, pct_change_7 terhadap riwayat murni per grup.
    3. Memverifikasi konsistensi exact antara pipeline batch dan `compute_single_step_features()`.
    """
    missing_cols = [c for c in FEATURE_COLS if c not in df_features.columns]
    if missing_cols:
        raise ValueError(f"Kolom fitur hilang: {missing_cols}")

    na_count = int(df_features[FEATURE_COLS].isna().sum().sum())
    if na_count > 0:
        raise ValueError(f"Masih ditemukan {na_count} NaN pada kolom fitur.")

    num_vals = df_features[NUMERIC_FEATURE_COLS].to_numpy(dtype=np.float64)
    if not np.isfinite(num_vals).all():
        raise ValueError("Ditemukan nilai infinite pada fitur numerik.")

    # Uji konsistensi sampel seri (termasuk batas awal setelah warmup 30 hari)
    rng = np.random.default_rng(42)
    unique_keys = df_features[GROUP_COLS].drop_duplicates().reset_index(drop=True)
    sample_idx = rng.choice(len(unique_keys), size=min(n_sample_series, len(unique_keys)), replace=False)

    max_abs_diff = 0.0
    checked_rows = 0

    for idx in sample_idx:
        key = unique_keys.iloc[idx]
        clean_grp = (
            df_cleaned[
                (df_cleaned[COL_PROVINCE] == key[COL_PROVINCE])
                & (df_cleaned[COL_COMMODITY] == key[COL_COMMODITY])
                & (df_cleaned[COL_MARKET] == key[COL_MARKET])
            ]
            .sort_values(COL_DATE)
            .reset_index(drop=True)
        )
        feat_grp = (
            df_features[
                (df_features[COL_PROVINCE] == key[COL_PROVINCE])
                & (df_features[COL_COMMODITY] == key[COL_COMMODITY])
                & (df_features[COL_MARKET] == key[COL_MARKET])
            ]
            .sort_values(COL_DATE)
            .reset_index(drop=True)
        )

        # Uji hari pertama pasca-warmup (t = index 30 pada clean_grp) dan hari terakhir
        for pos in [30, len(clean_grp) // 2, len(clean_grp) - 1]:
            target_date = clean_grp.loc[pos, COL_DATE]
            history_strict_past = clean_grp.loc[: pos - 1, COL_PRICE].to_numpy()
            expected = compute_single_step_features(
                history_prices=history_strict_past,
                target_date=target_date,
                province=key[COL_PROVINCE],
                market_type=key[COL_MARKET],
            )
            actual_row = feat_grp[feat_grp[COL_DATE] == target_date].iloc[0]
            for col in NUMERIC_FEATURE_COLS:
                diff = abs(float(actual_row[col]) - float(expected[col]))
                # Toleransi float32 relatif terhadap magnitudo harga
                tol = max(1e-3, abs(float(expected[col])) * 1e-5)
                if diff > tol:
                    raise AssertionError(
                        f"Mismatch/leakage terdeteksi pada {tuple(key)} tanggal {target_date.date()} "
                        f"kolom {col}: actual={actual_row[col]}, expected={expected[col]}"
                    )
                max_abs_diff = max(max_abs_diff, diff)
            checked_rows += 1

    return {
        "status": "PASSED",
        "na_count": na_count,
        "checked_series": int(len(sample_idx)),
        "checked_rows": checked_rows,
        "max_abs_diff_vs_recursive_fn": round(max_abs_diff, 6),
    }


def build_feature_dataset(
    df_cleaned: pd.DataFrame,
    save_path: Path | None = FEATURES_PARQUET,
    run_verification: bool = True,
) -> pd.DataFrame:
    """Pipeline lengkap feature engineering (lag, rolling, momentum, kalender, siklikal)
    dan penyimpanan dataset siap latih ke format .parquet.
    """
    df_feat = add_lag_and_rolling_features(df_cleaned)
    df_feat = add_calendar_features(df_feat)

    # Buang 30 hari warmup awal per seri (yang memiliki NaN pada lag_30 / rolling_30)
    df_feat = df_feat.dropna(subset=NUMERIC_FEATURE_COLS).reset_index(drop=True)

    # Konversi fitur kategorikal ke dtype category native (LightGBM / XGBoost)
    for col in CATEGORICAL_COLS:
        categories = sorted(df_feat[col].astype(str).unique().tolist())
        df_feat[col] = pd.Categorical(df_feat[col].astype(str), categories=categories)

    ordered_cols = [COL_DATE, COL_COMMODITY] + FEATURE_COLS + [COL_PRICE]
    if "IsImputed" in df_feat.columns:
        ordered_cols.append("IsImputed")
    df_feat = df_feat[ordered_cols]

    if run_verification:
        verif = verify_no_leakage_and_group_isolation(df_feat, df_cleaned)
        print(f"Anti-leakage & group-isolation audit: {verif}")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df_feat.to_parquet(save_path, index=False)

    return df_feat


if __name__ == "__main__":
    print("=== MENJALANKAN PIPELINE FEATURE ENGINEERING ===")
    cleaned = pd.read_parquet(CLEANED_PARQUET)
    features_df = build_feature_dataset(cleaned, save_path=FEATURES_PARQUET, run_verification=True)
    print(f"Shape dataset fitur siap latih : {features_df.shape}")
    print(f"Rentang tanggal fitur          : {features_df[COL_DATE].min().date()} s/d {features_df[COL_DATE].max().date()}")
    print(f"Jumlah fitur total             : {len(FEATURE_COLS)} ({len(CATEGORICAL_COLS)} kategorikal + {len(NUMERIC_FEATURE_COLS)} numerik)")
    print(f"Tipe kolom kategorikal         : { {c: str(features_df[c].dtype) for c in CATEGORICAL_COLS} }")
    print(f"Disimpan ke                    : {FEATURES_PARQUET}")
