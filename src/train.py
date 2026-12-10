"""Modul Modeling: chronological split, Baseline (Naive/Seasonal Naive),
expanding-window TimeSeriesSplit tuning, serta 1 Global Model per komoditas
(LightGBM Regressor & XGBoost Regressor) dengan target residual (delta dari lag_1).
"""

import json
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
    COL_COMMODITY,
    COL_DATE,
    COL_MARKET,
    COL_PRICE,
    COL_PROVINCE,
    COMMODITY_PRICE_BOUNDS,
    COMMODITY_SLUG_MAP,
    FEATURE_COLS,
    FEATURES_PARQUET,
    METADATA_DIR,
    MIN_VALID_PRICE,
    MODELS_DIR,
    N_TIME_SERIES_SPLITS,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TABLES_DIR,
    TEST_HORIZON_MONTHS,
)

warnings.filterwarnings("ignore", category=UserWarning)

# Reverse map: "Cabai Rawit" -> "cabai_rawit"
NAME_TO_SLUG = {v: k for k, v in COMMODITY_SLUG_MAP.items()}

# Grid kandidat hyperparameter ringkas untuk expanding-window TimeSeriesSplit CV
LGBM_PARAM_GRID: list[dict[str, Any]] = [
    {
        "num_leaves": 15,
        "max_depth": 5,
        "min_child_samples": 100,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    },
    {
        "num_leaves": 31,
        "max_depth": 7,
        "min_child_samples": 60,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
    },
    {
        "num_leaves": 63,
        "max_depth": 9,
        "min_child_samples": 40,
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
        "max_depth": 4,
        "min_child_weight": 50,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    },
    {
        "max_depth": 6,
        "min_child_weight": 30,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
    },
    {
        "max_depth": 8,
        "min_child_weight": 20,
        "learning_rate": 0.02,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
    },
]


def _quick_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err / np.maximum(y_true, 1e-8))) * 100.0)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


def chronological_train_test_split(
    df: pd.DataFrame,
    test_months: int = TEST_HORIZON_MONTHS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Memisahkan data Train dan Test secara murni kronologis (anti random split).

    Test Set mencakup ~`test_months` bulan terakhir hingga tanggal maksimum dataset.
    Mengembalikan (df_train, df_test, test_start_date).
    """
    df = df.copy()
    df[COL_DATE] = pd.to_datetime(df[COL_DATE])
    max_date = df[COL_DATE].max()
    # 3 bulan terakhir: contoh max_date = 2026-02-12 -> test_start = 2025-11-13 (92 hari)
    test_start_date = (max_date - pd.DateOffset(months=test_months)) + pd.Timedelta(days=1)

    df_train = df[df[COL_DATE] < test_start_date].copy()
    df_test = df[df[COL_DATE] >= test_start_date].copy()

    # Validasi ketat tidak ada tumpang tindih tanggal
    assert df_train[COL_DATE].max() < df_test[COL_DATE].min(), "Terdeteksi kebocoran tanggal Train/Test!"
    return df_train, df_test, test_start_date


def _date_based_time_series_splits(
    dates: pd.Series,
    n_splits: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Membuat expanding-window TimeSeriesSplit berbasis TANGGAL UNIK
    sehingga semua provinsi & pasar pada tanggal yang sama selalu berada di fold yang sama.
    """
    unique_dates = np.sort(dates.unique())
    tscv = TimeSeriesSplit(n_splits=n_splits)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    date_values = dates.to_numpy()

    for tr_date_idx, va_date_idx in tscv.split(unique_dates):
        tr_max_date = unique_dates[tr_date_idx[-1]]
        va_min_date = unique_dates[va_date_idx[0]]
        va_max_date = unique_dates[va_date_idx[-1]]

        tr_mask = date_values <= tr_max_date
        va_mask = (date_values >= va_min_date) & (date_values <= va_max_date)
        splits.append((np.flatnonzero(tr_mask), np.flatnonzero(va_mask)))
    return splits


def predict_from_bundle(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Melakukan prediksi harga (Rp) dari artefak model bundle (.joblib) secara konsisten."""
    X_in = X[bundle["feature_cols"]].copy()
    for col, cats in bundle["categories"].items():
        X_in[col] = pd.Categorical(X_in[col].astype(str), categories=cats)

    raw_pred = np.asarray(bundle["model"].predict(X_in), dtype=np.float64)
    if bundle.get("target_mode") == "delta_from_lag1":
        y_pred = X_in["lag_1"].to_numpy(dtype=np.float64) + raw_pred
    else:
        y_pred = raw_pred

    return np.maximum(y_pred, MIN_VALID_PRICE)


def predict_baselines(df_test: pd.DataFrame) -> pd.DataFrame:
    """Menghasilkan prediksi 1-step Baseline Naive (`lag_1`) dan Seasonal Naive (`lag_7`)."""
    out = df_test[[COL_DATE, COL_PROVINCE, COL_COMMODITY, COL_MARKET, COL_PRICE]].copy()
    out["pred_naive"] = df_test["lag_1"].to_numpy(dtype=np.float64)
    out["pred_seasonal_naive"] = df_test["lag_7"].to_numpy(dtype=np.float64)
    return out


def _tune_and_fit_lgbm(
    df_train_comm: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[lgb.LGBMRegressor, dict[str, Any], list[dict[str, Any]]]:
    """Tuning LightGBM (delta target + L1 loss) memakai expanding-window TimeSeriesSplit,
    lalu refit pada 100% data Train komoditas dengan jumlah iterasi optimal CV.
    """
    X_all = df_train_comm[FEATURE_COLS]
    y_price = df_train_comm[COL_PRICE].to_numpy(dtype=np.float64)
    lag1 = df_train_comm["lag_1"].to_numpy(dtype=np.float64)
    y_delta = y_price - lag1

    cv_records: list[dict[str, Any]] = []
    best_score = np.inf
    best_cfg: dict[str, Any] = {}
    best_iters = 150

    for cfg_idx, params in enumerate(LGBM_PARAM_GRID):
        fold_maes, fold_rmses, fold_mapes, fold_iters = [], [], [], []
        for tr_idx, va_idx in splits:
            model = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=600,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
                **params,
            )
            model.fit(
                X_all.iloc[tr_idx],
                y_delta[tr_idx],
                eval_X=X_all.iloc[va_idx],
                eval_y=y_delta[va_idx],
                callbacks=[lgb.early_stopping(35, verbose=False)],
            )
            pred_price = np.maximum(lag1[va_idx] + model.predict(X_all.iloc[va_idx]), MIN_VALID_PRICE)
            m = _quick_metrics(y_price[va_idx], pred_price)
            fold_maes.append(m["MAE"])
            fold_rmses.append(m["RMSE"])
            fold_mapes.append(m["MAPE"])
            fold_iters.append(max(int(model.best_iteration_ or 100), 30))

        mean_mae = float(np.mean(fold_maes))
        mean_rmse = float(np.mean(fold_rmses))
        mean_mape = float(np.mean(fold_mapes))
        avg_iter = int(np.clip(round(float(np.mean(fold_iters)) * 1.1), 50, 600))

        rec = {
            "Model": "LightGBM",
            "ConfigID": cfg_idx,
            "CV_MAE": round(mean_mae, 2),
            "CV_RMSE": round(mean_rmse, 2),
            "CV_MAPE": round(mean_mape, 4),
            "OptimalTrees": avg_iter,
            "Params": json.dumps(params),
        }
        cv_records.append(rec)

        if mean_mae < best_score:
            best_score = mean_mae
            best_cfg = params.copy()
            best_iters = avg_iter

    # Refit final pada 100% Train Set komoditas
    final_model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=best_iters,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
        **best_cfg,
    )
    final_model.fit(X_all, y_delta)

    best_meta = {
        "best_params": {**best_cfg, "n_estimators": best_iters, "objective": "regression_l1"},
        "cv_best_mae": round(best_score, 2),
    }
    return final_model, best_meta, cv_records


def _tune_and_fit_xgb(
    df_train_comm: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[xgb.XGBRegressor, dict[str, Any], list[dict[str, Any]]]:
    """Tuning XGBoost (delta target + L1 loss + native categorical) memakai expanding-window
    TimeSeriesSplit, lalu refit pada 100% data Train komoditas.
    """
    X_all = df_train_comm[FEATURE_COLS]
    y_price = df_train_comm[COL_PRICE].to_numpy(dtype=np.float64)
    lag1 = df_train_comm["lag_1"].to_numpy(dtype=np.float64)
    y_delta = y_price - lag1

    cv_records: list[dict[str, Any]] = []
    best_score = np.inf
    best_cfg: dict[str, Any] = {}
    best_iters = 150

    for cfg_idx, params in enumerate(XGB_PARAM_GRID):
        fold_maes, fold_rmses, fold_mapes, fold_iters = [], [], [], []
        for tr_idx, va_idx in splits:
            model = xgb.XGBRegressor(
                objective="reg:absoluteerror",
                eval_metric="mae",
                n_estimators=600,
                tree_method="hist",
                enable_categorical=True,
                early_stopping_rounds=35,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                **params,
            )
            model.fit(
                X_all.iloc[tr_idx],
                y_delta[tr_idx],
                eval_set=[(X_all.iloc[va_idx], y_delta[va_idx])],
                verbose=False,
            )
            pred_price = np.maximum(lag1[va_idx] + model.predict(X_all.iloc[va_idx]), MIN_VALID_PRICE)
            m = _quick_metrics(y_price[va_idx], pred_price)
            fold_maes.append(m["MAE"])
            fold_rmses.append(m["RMSE"])
            fold_mapes.append(m["MAPE"])
            best_it = getattr(model, "best_iteration", None)
            fold_iters.append(max(int((best_it + 1) if best_it is not None else 100), 30))

        mean_mae = float(np.mean(fold_maes))
        mean_rmse = float(np.mean(fold_rmses))
        mean_mape = float(np.mean(fold_mapes))
        avg_iter = int(np.clip(round(float(np.mean(fold_iters)) * 1.1), 50, 600))

        rec = {
            "Model": "XGBoost",
            "ConfigID": cfg_idx,
            "CV_MAE": round(mean_mae, 2),
            "CV_RMSE": round(mean_rmse, 2),
            "CV_MAPE": round(mean_mape, 4),
            "OptimalTrees": avg_iter,
            "Params": json.dumps(params),
        }
        cv_records.append(rec)

        if mean_mae < best_score:
            best_score = mean_mae
            best_cfg = params.copy()
            best_iters = avg_iter

    # Refit final pada 100% Train Set komoditas
    final_model = xgb.XGBRegressor(
        objective="reg:absoluteerror",
        eval_metric="mae",
        n_estimators=best_iters,
        tree_method="hist",
        enable_categorical=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **best_cfg,
    )
    final_model.fit(X_all, y_delta, verbose=False)

    best_meta = {
        "best_params": {**best_cfg, "n_estimators": best_iters, "objective": "reg:absoluteerror"},
        "cv_best_mae": round(best_score, 2),
    }
    return final_model, best_meta, cv_records


def train_commodity_models(
    df_features: pd.DataFrame | None = None,
    models_dir: Path = MODELS_DIR,
    metadata_dir: Path = METADATA_DIR,
    tables_dir: Path = TABLES_DIR,
    cv_splits: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Melatih 1 Global Model per komoditas (total 10 komoditas) untuk LightGBM dan XGBoost,
    menghasilkan prediksi 1-step pada Test Set untuk Baseline, LightGBM, dan XGBoost,
    serta menyimpan artefak model (.joblib) dan registry metadata (.json).
    """
    if df_features is None:
        df_features = pd.read_parquet(FEATURES_PARQUET)

    models_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Pastikan kategori konsisten secara global
    categories_map: dict[str, list[str]] = {}
    for col in CATEGORICAL_COLS:
        cats = sorted(df_features[col].astype(str).unique().tolist())
        df_features[col] = pd.Categorical(df_features[col].astype(str), categories=cats)
        categories_map[col] = cats

    df_train, df_test, test_start_date = chronological_train_test_split(df_features)
    train_range = (
        df_train[COL_DATE].min().strftime("%Y-%m-%d"),
        df_train[COL_DATE].max().strftime("%Y-%m-%d"),
    )
    test_range = (
        df_test[COL_DATE].min().strftime("%Y-%m-%d"),
        df_test[COL_DATE].max().strftime("%Y-%m-%d"),
    )

    print(f"Chronological Split -> Train: {train_range[0]} s/d {train_range[1]} ({len(df_train):,} baris)")
    print(f"Chronological Split -> Test : {test_range[0]} s/d {test_range[1]} ({len(df_test):,} baris)")

    commodities = sorted(df_train[COL_COMMODITY].unique().tolist())
    all_cv_rows: list[dict[str, Any]] = []
    test_pred_frames: list[pd.DataFrame] = []
    registry_commodities: dict[str, Any] = {}

    for comm in commodities:
        slug = NAME_TO_SLUG[comm]
        tr_c = df_train[df_train[COL_COMMODITY] == comm].sort_values(COL_DATE).reset_index(drop=True)
        te_c = df_test[df_test[COL_COMMODITY] == comm].sort_values([COL_PROVINCE, COL_MARKET, COL_DATE]).reset_index(drop=True)

        splits = _date_based_time_series_splits(tr_c[COL_DATE], n_splits=cv_splits)

        # 1. LightGBM
        lgbm_model, lgbm_meta, lgbm_cv = _tune_and_fit_lgbm(tr_c, splits)
        for r in lgbm_cv:
            r[COL_COMMODITY] = comm
        all_cv_rows.extend(lgbm_cv)

        lgbm_bundle = {
            "model": lgbm_model,
            "model_type": "LightGBM",
            "commodity": comm,
            "target_mode": "delta_from_lag1",
            "feature_cols": FEATURE_COLS,
            "categorical_cols": CATEGORICAL_COLS,
            "categories": categories_map,
            "price_bounds": COMMODITY_PRICE_BOUNDS[comm],
            "best_params": lgbm_meta["best_params"],
            "cv_best_mae": lgbm_meta["cv_best_mae"],
            "train_date_range": train_range,
            "test_date_range": test_range,
        }
        lgbm_path = models_dir / f"lgbm_{slug}.joblib"
        joblib.dump(lgbm_bundle, lgbm_path, compress=3)

        # 2. XGBoost
        xgb_model, xgb_meta, xgb_cv = _tune_and_fit_xgb(tr_c, splits)
        for r in xgb_cv:
            r[COL_COMMODITY] = comm
        all_cv_rows.extend(xgb_cv)

        xgb_bundle = {
            "model": xgb_model,
            "model_type": "XGBoost",
            "commodity": comm,
            "target_mode": "delta_from_lag1",
            "feature_cols": FEATURE_COLS,
            "categorical_cols": CATEGORICAL_COLS,
            "categories": categories_map,
            "price_bounds": COMMODITY_PRICE_BOUNDS[comm],
            "best_params": xgb_meta["best_params"],
            "cv_best_mae": xgb_meta["cv_best_mae"],
            "train_date_range": train_range,
            "test_date_range": test_range,
        }
        xgb_path = models_dir / f"xgb_{slug}.joblib"
        joblib.dump(xgb_bundle, xgb_path, compress=3)

        # 3. Prediksi 1-step Test Set (Baselines + LightGBM + XGBoost)
        pred_df = predict_baselines(te_c)
        pred_df["pred_lgbm"] = predict_from_bundle(lgbm_bundle, te_c)
        pred_df["pred_xgb"] = predict_from_bundle(xgb_bundle, te_c)
        test_pred_frames.append(pred_df)

        # Pilih model terbaik per komoditas berdasarkan CV MAE (anti-leakage!)
        best_model_name = "LightGBM" if lgbm_meta["cv_best_mae"] <= xgb_meta["cv_best_mae"] else "XGBoost"
        registry_commodities[comm] = {
            "slug": slug,
            "lgbm_model_path": str(lgbm_path.relative_to(models_dir.parent.parent)).replace("\\", "/"),
            "xgb_model_path": str(xgb_path.relative_to(models_dir.parent.parent)).replace("\\", "/"),
            "lgbm_cv_mae": lgbm_meta["cv_best_mae"],
            "xgb_cv_mae": xgb_meta["cv_best_mae"],
            "selected_best_model": best_model_name,
            "selected_model_path": str(
                (lgbm_path if best_model_name == "LightGBM" else xgb_path).relative_to(models_dir.parent.parent)
            ).replace("\\", "/"),
        }

        m_naive = _quick_metrics(pred_df[COL_PRICE].to_numpy(), pred_df["pred_naive"].to_numpy())
        m_lgbm = _quick_metrics(pred_df[COL_PRICE].to_numpy(), pred_df["pred_lgbm"].to_numpy())
        m_xgb = _quick_metrics(pred_df[COL_PRICE].to_numpy(), pred_df["pred_xgb"].to_numpy())
        print(
            f"[{comm:13s}] Test 1-step MAE -> Naive: {m_naive['MAE']:7.1f} | "
            f"LGBM: {m_lgbm['MAE']:7.1f} ({m_lgbm['MAPE']:.3f}%) | "
            f"XGB: {m_xgb['MAE']:7.1f} ({m_xgb['MAPE']:.3f}%) | CV Best: {best_model_name}"
        )

    cv_df = pd.DataFrame(all_cv_rows)[
        [COL_COMMODITY, "Model", "ConfigID", "CV_MAE", "CV_RMSE", "CV_MAPE", "OptimalTrees", "Params"]
    ]
    cv_df.to_csv(tables_dir / "cv_tuning_results.csv", index=False)

    df_test_preds = pd.concat(test_pred_frames, ignore_index=True)
    df_test_preds.to_parquet(PROCESSED_DATA_DIR / "test_predictions_1step.parquet", index=False)

    registry = {
        "target_mode": "delta_from_lag1",
        "cv_scheme": f"Date-based Expanding TimeSeriesSplit ({cv_splits} folds)",
        "train_start": train_range[0],
        "train_end": train_range[1],
        "test_start": test_range[0],
        "test_end": test_range[1],
        "feature_cols": FEATURE_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "categories": categories_map,
        "commodities": registry_commodities,
    }
    registry_path = metadata_dir / "model_registry.json"
    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2, ensure_ascii=False)

    return df_test_preds, cv_df, registry


if __name__ == "__main__":
    print("=== MENJALANKAN PIPELINE TRAINING (10 GLOBAL MODELS x 2 ALGORITMA) ===")
    preds_1step, cv_results, reg = train_commodity_models()
    print(f"\nTotal model tersimpan : {len(reg['commodities']) * 2} file (.joblib) di {MODELS_DIR}")
    print(f"Prediksi Test Set     : {preds_1step.shape} disimpan ke data/processed/test_predictions_1step.parquet")
    print(f"Hasil CV Tuning       : {len(cv_results)} baris disimpan ke reports/tables/cv_tuning_results.csv")
    print(f"Model Registry        : {METADATA_DIR / 'model_registry.json'}")
