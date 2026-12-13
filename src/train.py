"""Modul Modeling Bapanas:
- Chronological Train/Test split (90 hari terakhir sebagai Test Set).
- Baseline: Naive (lag_1) & Seasonal Naive (lag_7).
- 3 Global Model per level_harga (Produsen, Pedagang Grosir, Konsumen) x 2 algoritma (LightGBM & XGBoost).
- Transformasi target Log-Residual: y_delta_log = log1p(harga) - lag_1 (L1 loss), direkonstruksi via
  np.expm1(lag_1 + y_pred_delta_log) sehingga proporsional lintas 54 komoditas & bebas gagal ekstrapolasi.
- Deteksi otomatis GPU CUDA (RTX 2060 di server Jupyter) untuk XGBoost & fallback aman ke CPU di laptop.
"""

import json
import os
from pathlib import Path
from typing import Any
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb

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
    LEVEL_NAME_TO_SLUG,
    LEVEL_ORDER,
    METADATA_DIR,
    MIN_VALID_PRICE,
    MODEL_REGISTRY_PATH,
    MODELS_DIR,
    N_TIME_SERIES_SPLITS,
    RANDOM_STATE,
    TABLES_DIR,
    TEST_HORIZON_DAYS,
    TEST_PREDS_1STEP_PARQUET,
)

warnings.filterwarnings("ignore", category=UserWarning)

LGBM_PARAM_GRID: list[dict[str, Any]] = [
    {
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 100,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    },
    {
        "num_leaves": 63,
        "max_depth": 8,
        "min_child_samples": 60,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
    },
    {
        "num_leaves": 95,
        "max_depth": 10,
        "min_child_samples": 50,
        "learning_rate": 0.02,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    },
]

XGB_PARAM_GRID: list[dict[str, Any]] = [
    {
        "max_depth": 5,
        "min_child_weight": 50,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    },
    {
        "max_depth": 7,
        "min_child_weight": 30,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
    },
    {
        "max_depth": 9,
        "min_child_weight": 25,
        "learning_rate": 0.02,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    },
]


def detect_xgb_device() -> str:
    """Deteksi otomatis dukungan GPU CUDA untuk XGBoost; otomatis fallback ke CPU jika tidak tersedia."""
    if os.environ.get("FORCE_CPU", "0") == "1":
        return "cpu"
    try:
        X_tiny = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]], dtype=np.float32)
        y_tiny = np.array([0.01, -0.01, 0.02, -0.02], dtype=np.float32)
        probe = xgb.XGBRegressor(n_estimators=2, tree_method="hist", device="cuda", max_depth=2)
        probe.fit(X_tiny, y_tiny, verbose=False)
        return "cuda"
    except Exception:
        return "cpu"


def _quick_metrics_rp(y_true_rp: np.ndarray, y_pred_rp: np.ndarray) -> dict[str, float]:
    err = y_true_rp - y_pred_rp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err / np.maximum(y_true_rp, 1e-8))) * 100.0)
    return {"MAE_Rp": mae, "RMSE_Rp": rmse, "MAPE_Pct": mape}


def chronological_train_test_split(
    df: pd.DataFrame,
    test_days: int = TEST_HORIZON_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Pemisahan Train/Test murni kronologis (Test Set = `test_days` hari terakhir)."""
    df = df.copy()
    df[COL_DATE] = pd.to_datetime(df[COL_DATE])
    max_date = df[COL_DATE].max()
    test_start_date = max_date - pd.Timedelta(days=test_days - 1)

    df_train = df[df[COL_DATE] < test_start_date].copy()
    df_test = df[df[COL_DATE] >= test_start_date].copy()
    assert df_train[COL_DATE].max() < df_test[COL_DATE].min(), "Terdeteksi kebocoran tanggal Train/Test!"
    return df_train, df_test, test_start_date


def _date_based_time_series_splits(
    dates: pd.Series,
    n_splits: int = N_TIME_SERIES_SPLITS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window TimeSeriesSplit berbasis TANGGAL UNIK (zero cross-province date leakage)."""
    unique_dates = np.sort(dates.unique())
    tscv = TimeSeriesSplit(n_splits=n_splits)
    date_values = dates.to_numpy()
    splits: list[tuple[np.ndarray, np.ndarray]] = []

    for tr_d_idx, va_d_idx in tscv.split(unique_dates):
        tr_max = unique_dates[tr_d_idx[-1]]
        va_min = unique_dates[va_d_idx[0]]
        va_max = unique_dates[va_d_idx[-1]]
        tr_idx = np.flatnonzero(date_values <= tr_max)
        va_idx = np.flatnonzero((date_values >= va_min) & (date_values <= va_max))
        splits.append((tr_idx, va_idx))
    return splits


def predict_from_bundle(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Memprediksi harga pada skala Rupiah asli (setelah np.expm1()) dari model bundle .joblib."""
    X_in = X[bundle["feature_cols"]].copy()
    for col, cats in bundle["categories"].items():
        if col == COL_KOMODITAS_ID:
            X_in[col] = pd.Categorical(X_in[col].astype(str), categories=cats)
        else:
            X_in[col] = pd.Categorical(X_in[col].astype(str), categories=cats)

    raw_pred = np.asarray(bundle["model"].predict(X_in), dtype=np.float64)
    target_mode = bundle.get("target_mode", "log1p_delta_from_lag1")

    if target_mode == "log1p_delta_from_lag1":
        pred_log = X_in["lag_1"].to_numpy(dtype=np.float64) + raw_pred
        pred_rp = np.expm1(np.clip(pred_log, 0.0, 15.0))
    elif target_mode == "log1p_direct":
        pred_rp = np.expm1(np.clip(raw_pred, 0.0, 15.0))
    else:
        pred_rp = raw_pred

    return np.maximum(pred_rp, MIN_VALID_PRICE)


def predict_baselines(df_test: pd.DataFrame) -> pd.DataFrame:
    """Prediksi 1-step Baseline Naive (y_{t-1}) dan Seasonal Naive (y_{t-7}) pada skala Rupiah asli."""
    out = df_test[
        [COL_DATE, COL_LEVEL_ID, COL_LEVEL, COL_KOMODITAS_ID, COL_KOMODITAS, COL_SATUAN, COL_PROVINSI, COL_HARGA]
    ].copy()
    out["pred_naive"] = np.expm1(df_test["lag_1"].to_numpy(dtype=np.float64))
    out["pred_seasonal_naive"] = np.expm1(df_test["lag_7"].to_numpy(dtype=np.float64))
    return out


def _tune_and_fit_lgbm(
    df_tr: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[lgb.LGBMRegressor, dict[str, Any], list[dict[str, Any]]]:
    """Tuning LightGBM (log-residual target + L1 loss) dengan expanding TimeSeriesSplit."""
    X_all = df_tr[FEATURE_COLS]
    y_rp = df_tr[COL_HARGA].to_numpy(dtype=np.float64)
    y_log = df_tr["harga_log"].to_numpy(dtype=np.float64)
    lag1_log = df_tr["lag_1"].to_numpy(dtype=np.float64)
    y_delta_log = y_log - lag1_log

    cv_rows: list[dict[str, Any]] = []
    best_mape = np.inf
    best_cfg: dict[str, Any] = {}
    best_trees = 200

    for cfg_idx, params in enumerate(LGBM_PARAM_GRID):
        f_mae, f_rmse, f_mape, f_iter = [], [], [], []
        for tr_idx, va_idx in splits:
            model = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=800,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
                **params,
            )
            model.fit(
                X_all.iloc[tr_idx],
                y_delta_log[tr_idx],
                eval_X=X_all.iloc[va_idx],
                eval_y=y_delta_log[va_idx],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            pred_log = lag1_log[va_idx] + model.predict(X_all.iloc[va_idx])
            pred_rp = np.maximum(np.expm1(np.clip(pred_log, 0.0, 15.0)), MIN_VALID_PRICE)
            m = _quick_metrics_rp(y_rp[va_idx], pred_rp)
            f_mae.append(m["MAE_Rp"])
            f_rmse.append(m["RMSE_Rp"])
            f_mape.append(m["MAPE_Pct"])
            f_iter.append(max(int(model.best_iteration_ or 120), 40))

        mean_mape = float(np.mean(f_mape))
        avg_trees = int(np.clip(round(float(np.mean(f_iter)) * 1.1), 50, 800))
        cv_rows.append(
            {
                "Model": "LightGBM",
                "ConfigID": cfg_idx,
                "CV_MAE_Rp": round(float(np.mean(f_mae)), 2),
                "CV_RMSE_Rp": round(float(np.mean(f_rmse)), 2),
                "CV_MAPE_Pct": round(mean_mape, 4),
                "OptimalTrees": avg_trees,
                "Params": json.dumps(params),
            }
        )
        if mean_mape < best_mape:
            best_mape = mean_mape
            best_cfg = params.copy()
            best_trees = avg_trees

    final_model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=best_trees,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
        **best_cfg,
    )
    final_model.fit(X_all, y_delta_log)

    return final_model, {"best_params": {**best_cfg, "n_estimators": best_trees}, "cv_best_mape": round(best_mape, 4)}, cv_rows


def _tune_and_fit_xgb(
    df_tr: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    device: str,
) -> tuple[xgb.XGBRegressor, dict[str, Any], list[dict[str, Any]]]:
    """Tuning XGBoost (log-residual target + L1 loss + native categorical + CUDA auto-detect)."""
    X_all = df_tr[FEATURE_COLS]
    y_rp = df_tr[COL_HARGA].to_numpy(dtype=np.float64)
    y_log = df_tr["harga_log"].to_numpy(dtype=np.float64)
    lag1_log = df_tr["lag_1"].to_numpy(dtype=np.float64)
    y_delta_log = y_log - lag1_log

    cv_rows: list[dict[str, Any]] = []
    best_mape = np.inf
    best_cfg: dict[str, Any] = {}
    best_trees = 200

    for cfg_idx, params in enumerate(XGB_PARAM_GRID):
        f_mae, f_rmse, f_mape, f_iter = [], [], [], []
        for tr_idx, va_idx in splits:
            model = xgb.XGBRegressor(
                objective="reg:absoluteerror",
                eval_metric="mae",
                n_estimators=800,
                tree_method="hist",
                device=device,
                enable_categorical=True,
                early_stopping_rounds=40,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                **params,
            )
            model.fit(
                X_all.iloc[tr_idx],
                y_delta_log[tr_idx],
                eval_set=[(X_all.iloc[va_idx], y_delta_log[va_idx])],
                verbose=False,
            )
            pred_log = lag1_log[va_idx] + model.predict(X_all.iloc[va_idx])
            pred_rp = np.maximum(np.expm1(np.clip(pred_log, 0.0, 15.0)), MIN_VALID_PRICE)
            m = _quick_metrics_rp(y_rp[va_idx], pred_rp)
            f_mae.append(m["MAE_Rp"])
            f_rmse.append(m["RMSE_Rp"])
            f_mape.append(m["MAPE_Pct"])
            bi = getattr(model, "best_iteration", None)
            f_iter.append(max(int((bi + 1) if bi is not None else 120), 40))

        mean_mape = float(np.mean(f_mape))
        avg_trees = int(np.clip(round(float(np.mean(f_iter)) * 1.1), 50, 800))
        cv_rows.append(
            {
                "Model": "XGBoost",
                "ConfigID": cfg_idx,
                "CV_MAE_Rp": round(float(np.mean(f_mae)), 2),
                "CV_RMSE_Rp": round(float(np.mean(f_rmse)), 2),
                "CV_MAPE_Pct": round(mean_mape, 4),
                "OptimalTrees": avg_trees,
                "Params": json.dumps({**params, "device": device}),
            }
        )
        if mean_mape < best_mape:
            best_mape = mean_mape
            best_cfg = params.copy()
            best_trees = avg_trees

    final_model = xgb.XGBRegressor(
        objective="reg:absoluteerror",
        eval_metric="mae",
        n_estimators=best_trees,
        tree_method="hist",
        device=device,
        enable_categorical=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **best_cfg,
    )
    final_model.fit(X_all, y_delta_log, verbose=False)
    # Reset device ke CPU sebelum disimpan agar 100% portabel saat dipakai inferensi di laptop non-CUDA
    final_model.set_params(device="cpu")

    return final_model, {"best_params": {**best_cfg, "n_estimators": best_trees}, "cv_best_mape": round(best_mape, 4)}, cv_rows


def _save_recent_history_cache(
    cleaned_path: Path = CLEANED_PARQUET,
    out_path: Path = METADATA_DIR / "recent_history_60d.parquet",
) -> None:
    """Menyimpan 60 hari riwayat harga bersih terakhir (~200 KB) di artifacts/metadata/
    agar forecaster.py dapat dijalankan di laptop tanpa membawa file cleaned parquet besar.
    """
    if not cleaned_path.exists():
        return
    df_c = pd.read_parquet(cleaned_path)
    df_c[COL_DATE] = pd.to_datetime(df_c[COL_DATE])
    cutoff = df_c[COL_DATE].max() - pd.Timedelta(days=65)
    recent = df_c[df_c[COL_DATE] >= cutoff].sort_values(GROUP_COLS + [COL_DATE]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    recent.to_parquet(out_path, index=False, compression="snappy")


def train_level_models(
    df_features: pd.DataFrame | None = None,
    models_dir: Path = MODELS_DIR,
    metadata_dir: Path = METADATA_DIR,
    tables_dir: Path = TABLES_DIR,
    cv_splits: int = N_TIME_SERIES_SPLITS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Melatih 3 Global Model per level_harga (Produsen, Pedagang Grosir, Konsumen)
    untuk LightGBM dan XGBoost (total 6 artefak .joblib), serta menyimpan model_registry.json.
    """
    if df_features is None:
        df_features = pd.read_parquet(FEATURES_PARQUET)

    models_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    xgb_device = detect_xgb_device()
    print(f"Hardware terdeteksi -> LightGBM: CPU ({os.cpu_count()} threads) | XGBoost: {xgb_device.upper()}")

    # Pastikan tipe kategorikal konsisten
    df_features = df_features.copy()
    prov_cats = sorted(df_features[COL_PROVINSI].astype(str).unique().tolist())
    kid_cats = sorted(df_features[COL_KOMODITAS_ID].astype(str).unique().tolist(), key=lambda x: int(x))
    df_features[COL_PROVINSI] = pd.Categorical(df_features[COL_PROVINSI].astype(str), categories=prov_cats)
    df_features[COL_KOMODITAS_ID] = pd.Categorical(df_features[COL_KOMODITAS_ID].astype(str), categories=kid_cats)

    df_train, df_test, test_start_date = chronological_train_test_split(df_features)
    train_range = (df_train[COL_DATE].min().strftime("%Y-%m-%d"), df_train[COL_DATE].max().strftime("%Y-%m-%d"))
    test_range = (df_test[COL_DATE].min().strftime("%Y-%m-%d"), df_test[COL_DATE].max().strftime("%Y-%m-%d"))
    print(f"Chronological Split -> Train: {train_range[0]} s/d {train_range[1]} ({len(df_train):,} baris)")
    print(f"Chronological Split -> Test : {test_range[0]} s/d {test_range[1]} ({len(df_test):,} baris)")

    all_cv_rows: list[dict[str, Any]] = []
    test_pred_frames: list[pd.DataFrame] = []
    registry_levels: dict[str, Any] = {}

    for level_name in LEVEL_ORDER:
        slug = LEVEL_NAME_TO_SLUG[level_name]
        tr_l = df_train[df_train[COL_LEVEL].astype(str) == level_name].sort_values(COL_DATE).reset_index(drop=True)
        te_l = df_test[df_test[COL_LEVEL].astype(str) == level_name].sort_values(GROUP_COLS + [COL_DATE]).reset_index(drop=True)
        if tr_l.empty or te_l.empty:
            continue

        # Kategori khusus level ini agar bersih
        level_cats = {
            COL_PROVINSI: prov_cats,
            COL_KOMODITAS_ID: kid_cats,
        }
        splits = _date_based_time_series_splits(tr_l[COL_DATE], n_splits=cv_splits)

        print(f"\n--- Melatih Global Model Level: {level_name} (Train={len(tr_l):,} | Test={len(te_l):,}) ---")

        # 1. LightGBM
        lgbm_model, lgbm_meta, lgbm_cv = _tune_and_fit_lgbm(tr_l, splits)
        for r in lgbm_cv:
            r[COL_LEVEL] = level_name
        all_cv_rows.extend(lgbm_cv)

        lgbm_bundle = {
            "model": lgbm_model,
            "model_type": "LightGBM",
            "level_harga": level_name,
            "target_mode": "log1p_delta_from_lag1",
            "feature_cols": FEATURE_COLS,
            "categorical_cols": CATEGORICAL_COLS,
            "categories": level_cats,
            "best_params": lgbm_meta["best_params"],
            "cv_best_mape_pct": lgbm_meta["cv_best_mape"],
            "train_date_range": train_range,
            "test_date_range": test_range,
        }
        lgbm_path = models_dir / f"lgbm_{slug}.joblib"
        joblib.dump(lgbm_bundle, lgbm_path, compress=3)

        # 2. XGBoost
        xgb_model, xgb_meta, xgb_cv = _tune_and_fit_xgb(tr_l, splits, device=xgb_device)
        for r in xgb_cv:
            r[COL_LEVEL] = level_name
        all_cv_rows.extend(xgb_cv)

        xgb_bundle = {
            "model": xgb_model,
            "model_type": "XGBoost",
            "level_harga": level_name,
            "target_mode": "log1p_delta_from_lag1",
            "feature_cols": FEATURE_COLS,
            "categorical_cols": CATEGORICAL_COLS,
            "categories": level_cats,
            "best_params": xgb_meta["best_params"],
            "cv_best_mape_pct": xgb_meta["cv_best_mape"],
            "train_date_range": train_range,
            "test_date_range": test_range,
        }
        xgb_path = models_dir / f"xgb_{slug}.joblib"
        joblib.dump(xgb_bundle, xgb_path, compress=3)

        # 3. Prediksi 1-step Test Set
        pred_df = predict_baselines(te_l)
        pred_df["pred_lgbm"] = predict_from_bundle(lgbm_bundle, te_l)
        pred_df["pred_xgb"] = predict_from_bundle(xgb_bundle, te_l)
        test_pred_frames.append(pred_df)

        m_naive = _quick_metrics_rp(pred_df[COL_HARGA].to_numpy(), pred_df["pred_naive"].to_numpy())
        m_lgbm = _quick_metrics_rp(pred_df[COL_HARGA].to_numpy(), pred_df["pred_lgbm"].to_numpy())
        m_xgb = _quick_metrics_rp(pred_df[COL_HARGA].to_numpy(), pred_df["pred_xgb"].to_numpy())

        # Pemilihan pemenang berbasis CV MAPE (anti-leakage) + catat performa Test Set
        cv_winner = "LightGBM" if lgbm_meta["cv_best_mape"] <= xgb_meta["cv_best_mape"] else "XGBoost"
        test_winner = "LightGBM" if m_lgbm["MAPE_Pct"] <= m_xgb["MAPE_Pct"] else "XGBoost"
        selected_path = lgbm_path if cv_winner == "LightGBM" else xgb_path

        registry_levels[level_name] = {
            "slug": slug,
            "lgbm_model_path": str(lgbm_path.relative_to(models_dir.parent.parent)).replace("\\", "/"),
            "xgb_model_path": str(xgb_path.relative_to(models_dir.parent.parent)).replace("\\", "/"),
            "lgbm_cv_mape_pct": lgbm_meta["cv_best_mape"],
            "xgb_cv_mape_pct": xgb_meta["cv_best_mape"],
            "lgbm_test_mape_pct": round(m_lgbm["MAPE_Pct"], 4),
            "xgb_test_mape_pct": round(m_xgb["MAPE_Pct"], 4),
            "cv_selected_model": cv_winner,
            "test_best_model": test_winner,
            "selected_model_path": str(selected_path.relative_to(models_dir.parent.parent)).replace("\\", "/"),
        }

        print(
            f"  [{level_name:15s}] Test 1-step MAPE -> Naive: {m_naive['MAPE_Pct']:.4f}% | "
            f"LGBM: {m_lgbm['MAPE_Pct']:.4f}% (MAE Rp{m_lgbm['MAE_Rp']:,.1f}) | "
            f"XGB: {m_xgb['MAPE_Pct']:.4f}% (MAE Rp{m_xgb['MAE_Rp']:,.1f}) | CV Winner: {cv_winner}"
        )

    cv_df = pd.DataFrame(all_cv_rows)[
        [COL_LEVEL, "Model", "ConfigID", "CV_MAE_Rp", "CV_RMSE_Rp", "CV_MAPE_Pct", "OptimalTrees", "Params"]
    ]
    cv_df.to_csv(tables_dir / "cv_tuning_results.csv", index=False)

    df_test_preds = pd.concat(test_pred_frames, ignore_index=True)
    df_test_preds.to_parquet(TEST_PREDS_1STEP_PARQUET, index=False, compression="snappy")

    _save_recent_history_cache()

    registry = {
        "dataset": "Bapanas Panel Harga Pangan (3 Tahun)",
        "architecture": "3 Global Models per level_harga (Produsen, Pedagang Grosir, Konsumen)",
        "target_mode": "log1p_delta_from_lag1",
        "cv_scheme": f"Date-based Expanding TimeSeriesSplit ({cv_splits} folds)",
        "xgb_training_device": xgb_device,
        "train_start": train_range[0],
        "train_end": train_range[1],
        "test_start": test_range[0],
        "test_end": test_range[1],
        "feature_cols": FEATURE_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "levels": registry_levels,
    }
    with open(MODEL_REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)

    return df_test_preds, cv_df, registry


if __name__ == "__main__":
    print("=== MENJALANKAN PIPELINE TRAINING BAPANAS (3 GLOBAL MODELS x 2 ALGORITMA) ===")
    preds_1step, cv_res, reg = train_level_models()
    print(f"\nTotal model tersimpan : {len(reg['levels']) * 2} file (.joblib) di {MODELS_DIR}")
    print(f"Prediksi 1-step Test  : {preds_1step.shape} -> {TEST_PREDS_1STEP_PARQUET}")
    print(f"Hasil CV Tuning       : {len(cv_res)} baris -> {TABLES_DIR / 'cv_tuning_results.csv'}")
    print(f"Model Registry        : {MODEL_REGISTRY_PATH}")
