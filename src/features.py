"""Modul Feature Engineering Bapanas (100% rekursif, group-aware, bebas leakage, & scale-invariant).

Seluruh fitur lag & rolling dihitung pada skala `log1p(harga)` agar 1 Global Model per
`level_harga` dapat mempelajari 13–27 komoditas dengan skala harga berbeda (Rp5.000 s/d Rp165.000)
secara proporsional, ditambah rasio bebas-skala (`pct_change_1`, `pct_change_7`, `ratio_lag1_mean30`)
serta fitur kalender & siklikal.
"""

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_COLS,
    CLEANED_PARQUET,
    COL_DATE,
    COL_HARGA,
    COL_KOMODITAS,
    COL_KOMODITAS_ID,
    COL_LEVEL,
    COL_LEVEL_ID,
    COL_PROVINSI,
    COL_SATUAN,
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
    """Menambahkan 10 fitur kalender & siklikal yang deterministik untuk tanggal masa depan."""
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
    """Membentuk lag, rolling stats (pasca shift(1)), momentum, dan rasio
    secara STRICTLY group-aware per (provinsi, komoditas_id).
    """
    out = df.sort_values(GROUP_COLS + [COL_DATE]).reset_index(drop=True).copy()
    out["harga_log"] = np.log1p(out[COL_HARGA].to_numpy(dtype=np.float64)).astype(np.float32)

    grp_keys = [out[COL_PROVINSI], out[COL_KOMODITAS_ID]]
    grouped_log = out["harga_log"].groupby(grp_keys, sort=False, observed=True)
    grouped_raw = out[COL_HARGA].groupby(grp_keys, sort=False, observed=True)

    # 1. Lag Features pada skala log1p(harga)
    for lag in LAG_DAYS:
        out[f"lag_{lag}"] = grouped_log.shift(lag).astype(np.float32)

    # 2. Rolling Window Statistics pada skala log1p(harga) — WAJIB shift(1) dulu agar bebas leakage!
    shifted_log = grouped_log.shift(1)
    shifted_log_grp = shifted_log.groupby(grp_keys, sort=False, observed=True)

    for w in ROLLING_MEAN_WINDOWS:
        out[f"rolling_mean_{w}"] = (
            shifted_log_grp.rolling(window=w, min_periods=w)
            .mean()
            .reset_index(level=[0, 1], drop=True)
            .astype(np.float32)
        )

    for w in ROLLING_STD_WINDOWS:
        std_vals = (
            shifted_log_grp.rolling(window=w, min_periods=w)
            .std(ddof=1)
            .reset_index(level=[0, 1], drop=True)
        )
        # Hilangkan noise floating-point catastrophic cancellation pada seri konstan
        out[f"rolling_std_{w}"] = std_vals.where(std_vals.isna() | (std_vals >= 1e-5), 0.0).astype(np.float32)

    for w in ROLLING_MINMAX_WINDOWS:
        out[f"rolling_min_{w}"] = (
            shifted_log_grp.rolling(window=w, min_periods=w)
            .min()
            .reset_index(level=[0, 1], drop=True)
            .astype(np.float32)
        )
        out[f"rolling_max_{w}"] = (
            shifted_log_grp.rolling(window=w, min_periods=w)
            .max()
            .reset_index(level=[0, 1], drop=True)
            .astype(np.float32)
        )

    # 3. Momentum & Rasio pada skala Rupiah asli (bebas skala & 100% kausal pasca shift(1))
    raw_lag1 = grouped_raw.shift(1)
    raw_lag2 = grouped_raw.shift(2)
    raw_lag8 = grouped_raw.shift(8)
    raw_mean30 = (
        raw_lag1.groupby(grp_keys, sort=False, observed=True)
        .rolling(window=30, min_periods=30)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )

    out["pct_change_1"] = ((raw_lag1 / raw_lag2) - 1.0).astype(np.float32)
    out["pct_change_7"] = ((raw_lag1 / raw_lag8) - 1.0).astype(np.float32)
    out["ratio_lag1_mean30"] = (raw_lag1 / raw_mean30).astype(np.float32)

    return out


def compute_single_step_features(
    history_prices: np.ndarray | list[float],
    target_date: pd.Timestamp,
    provinsi: str,
    komoditas_id: int | str,
) -> dict[str, Any]:
    """Menghitung tepat 1 baris fitur (29 kolom) secara rekursif untuk tanggal `target_date`
    berdasarkan array riwayat harga Rupiah harian berurutan menaik sampai hari (t-1).

    Menjamin konsistensi 100% antara pipeline training (features.py) dan
    simulasi rekursif / inferensi (evaluate.py & forecaster.py).
    """
    hist_raw = np.asarray(history_prices, dtype=np.float64)
    if len(hist_raw) < 30:
        raise ValueError(f"Minimal 30 hari riwayat harga dibutuhkan, ditemukan {len(hist_raw)} hari.")

    hist_log = np.log1p(hist_raw)
    dt = pd.Timestamp(target_date)
    dow = int(dt.day_of_week)
    month = int(dt.month)

    last_7_log = hist_log[-7:]
    last_14_log = hist_log[-14:]
    last_30_log = hist_log[-30:]

    std7 = float(np.std(last_7_log, ddof=1))
    std30 = float(np.std(last_30_log, ddof=1))
    if std7 < 1e-5:
        std7 = 0.0
    if std30 < 1e-5:
        std30 = 0.0

    raw_lag1 = float(hist_raw[-1])
    raw_lag2 = float(hist_raw[-2])
    raw_lag8 = float(hist_raw[-8])
    raw_mean30 = float(np.mean(hist_raw[-30:]))

    return {
        COL_PROVINSI: str(provinsi),
        COL_KOMODITAS_ID: str(int(komoditas_id)),
        "lag_1": float(hist_log[-1]),
        "lag_2": float(hist_log[-2]),
        "lag_3": float(hist_log[-3]),
        "lag_7": float(hist_log[-7]),
        "lag_14": float(hist_log[-14]),
        "lag_21": float(hist_log[-21]),
        "lag_30": float(hist_log[-30]),
        "rolling_mean_7": float(np.mean(last_7_log)),
        "rolling_mean_14": float(np.mean(last_14_log)),
        "rolling_mean_30": float(np.mean(last_30_log)),
        "rolling_std_7": std7,
        "rolling_std_30": std30,
        "rolling_min_7": float(np.min(last_7_log)),
        "rolling_max_7": float(np.max(last_7_log)),
        "pct_change_1": float((raw_lag1 / raw_lag2) - 1.0),
        "pct_change_7": float((raw_lag1 / raw_lag8) - 1.0),
        "ratio_lag1_mean30": float(raw_lag1 / raw_mean30),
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
    """Audit otomatis anti-leakage & kesesuaian exact terhadap compute_single_step_features()."""
    na_count = int(df_features[FEATURE_COLS + [COL_HARGA, "harga_log"]].isna().sum().sum())
    if na_count > 0:
        raise ValueError(f"Ditemukan {na_count} nilai NaN pada dataset fitur siap latih!")

    num_vals = df_features[NUMERIC_FEATURE_COLS].to_numpy(dtype=np.float64)
    if not np.isfinite(num_vals).all():
        raise ValueError("Ditemukan nilai infinite pada fitur numerik!")

    rng = np.random.default_rng(42)
    unique_keys = df_features[[COL_PROVINSI, COL_KOMODITAS_ID]].drop_duplicates().reset_index(drop=True)
    sample_idx = rng.choice(len(unique_keys), size=min(n_sample_series, len(unique_keys)), replace=False)

    max_abs_diff = 0.0
    checked_rows = 0

    for idx in sample_idx:
        prov = str(unique_keys.loc[idx, COL_PROVINSI])
        kid = int(str(unique_keys.loc[idx, COL_KOMODITAS_ID]))

        clean_grp = (
            df_cleaned[
                (df_cleaned[COL_PROVINSI].astype(str) == prov)
                & (df_cleaned[COL_KOMODITAS_ID].astype(int) == kid)
            ]
            .sort_values(COL_DATE)
            .reset_index(drop=True)
        )
        feat_grp = (
            df_features[
                (df_features[COL_PROVINSI].astype(str) == prov)
                & (df_features[COL_KOMODITAS_ID].astype(str) == str(kid))
            ]
            .sort_values(COL_DATE)
            .reset_index(drop=True)
        )
        if feat_grp.empty:
            continue

        # Uji baris pertama, tengah, dan terakhir dari feat_grp
        for fpos in sorted({0, len(feat_grp) // 2, len(feat_grp) - 1}):
            target_dt = feat_grp.loc[fpos, COL_DATE]
            c_idx = int(clean_grp.index[clean_grp[COL_DATE] == target_dt][0])
            if c_idx < 30:
                continue
            hist_strict_past = clean_grp.loc[c_idx - 30 : c_idx - 1, COL_HARGA].to_numpy(dtype=np.float64)
            if np.isnan(hist_strict_past).any():
                continue

            expected = compute_single_step_features(hist_strict_past, target_dt, prov, kid)
            actual = feat_grp.loc[fpos]
            for col in NUMERIC_FEATURE_COLS:
                diff = abs(float(actual[col]) - float(expected[col]))
                tol = max(1e-4, abs(float(expected[col])) * 1e-4)
                if diff > tol:
                    raise AssertionError(
                        f"Mismatch/leakage terdeteksi pada ({prov}, ID={kid}) tanggal {target_dt.date()} "
                        f"kolom {col}: actual={actual[col]}, expected={expected[col]}"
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
    """Pipeline lengkap pembentukan 29 fitur rekursif dan penyimpanan ke .parquet."""
    df_feat = add_lag_and_rolling_features(df_cleaned)
    df_feat = add_calendar_features(df_feat)

    # Buang 30 hari warmup awal tiap seri & baris yang memiliki target/fitur NaN (akibat gap >14 hari)
    df_feat = df_feat.dropna(subset=NUMERIC_FEATURE_COLS + [COL_HARGA, "harga_log"]).reset_index(drop=True)

    # Fitur kategorikal native untuk LightGBM & XGBoost (komoditas_id sebagai string kategori agar seragam)
    prov_cats = sorted(df_feat[COL_PROVINSI].astype(str).unique().tolist())
    kid_cats = sorted(df_feat[COL_KOMODITAS_ID].astype(int).astype(str).unique().tolist(), key=lambda x: int(x))
    df_feat[COL_PROVINSI] = pd.Categorical(df_feat[COL_PROVINSI].astype(str), categories=prov_cats)
    df_feat[COL_KOMODITAS_ID] = pd.Categorical(df_feat[COL_KOMODITAS_ID].astype(int).astype(str), categories=kid_cats)

    for col in [COL_LEVEL, COL_KOMODITAS, COL_SATUAN]:
        df_feat[col] = df_feat[col].astype("category")

    keep_cols = [
        COL_DATE,
        COL_LEVEL_ID,
        COL_LEVEL,
        COL_KOMODITAS,
        COL_SATUAN,
        *FEATURE_COLS,
        COL_HARGA,
        "harga_log",
    ]
    if "is_imputed" in df_feat.columns:
        keep_cols.append("is_imputed")

    df_feat = df_feat[keep_cols]

    if run_verification:
        verif = verify_no_leakage_and_group_isolation(df_feat, df_cleaned)
        print(f"Anti-leakage & group-isolation audit: {verif}")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df_feat.to_parquet(save_path, index=False, compression="snappy")

    return df_feat


if __name__ == "__main__":
    print("=== MENJALANKAN PIPELINE FEATURE ENGINEERING BAPANAS ===")
    cleaned = pd.read_parquet(CLEANED_PARQUET)
    feat_df = build_feature_dataset(cleaned, save_path=FEATURES_PARQUET, run_verification=True)
    size_mb = FEATURES_PARQUET.stat().st_size / (1024 * 1024)
    print(f"Shape dataset fitur siap latih : {feat_df.shape[0]:,} baris x {feat_df.shape[1]} kolom ({size_mb:.2f} MB)")
    print(f"Rentang tanggal fitur          : {feat_df[COL_DATE].min().date()} s/d {feat_df[COL_DATE].max().date()}")
    print(f"Total fitur (X)                : {len(FEATURE_COLS)} ({len(CATEGORICAL_COLS)} kategorikal + {len(NUMERIC_FEATURE_COLS)} numerik)")
    print(f"Tipe kolom kategorikal         : { {c: str(feat_df[c].dtype) for c in CATEGORICAL_COLS} }")
    print(f"Disimpan ke                    : {FEATURES_PARQUET}")
