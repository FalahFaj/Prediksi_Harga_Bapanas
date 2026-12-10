"""Modul Evaluasi Lengkap: MAE, RMSE, MAPE (agregat, per komoditas, per jenis pasar,
multi-step H+7 & H+30), Feature Importance, SHAP Summary Plot, dan Plot Aktual vs Prediksi.
"""

import json
from pathlib import Path
from typing import Any
import warnings

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
import shap

from src.config import (
    CLEANED_PARQUET,
    COL_COMMODITY,
    COL_DATE,
    COL_MARKET,
    COL_PRICE,
    COL_PROVINCE,
    FEATURE_COLS,
    FEATURES_PARQUET,
    FIGURE_DPI,
    FIGURES_DIR,
    METADATA_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    TABLES_DIR,
)
from src.features import compute_single_step_features
from src.train import predict_from_bundle

warnings.filterwarnings("ignore")

MODEL_PRED_COLS = {
    "Naive (Lag-1)": "pred_naive",
    "Seasonal Naive (Lag-7)": "pred_seasonal_naive",
    "LightGBM": "pred_lgbm",
    "XGBoost": "pred_xgb",
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Menghitung MAE (Rp), RMSE (Rp), dan MAPE (%)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err / np.maximum(yt, 1e-8))) * 100.0)
    return {"MAE_Rp": round(mae, 2), "RMSE_Rp": round(rmse, 2), "MAPE_Pct": round(mape, 4)}


def evaluate_predictions(
    df_eval: pd.DataFrame,
    tables_dir: Path = TABLES_DIR,
) -> dict[str, pd.DataFrame]:
    """Menghasilkan breakdown evaluasi 1-step wajib:
    1. Agregat Baseline vs LightGBM vs XGBoost.
    2. Per Komoditas (10 komoditas).
    3. Per Jenis Pasar (Produsen, Pasar Tradisional, Pasar Modern).
    """
    tables_dir.mkdir(parents=True, exist_ok=True)
    y_true_all = df_eval[COL_PRICE].to_numpy(dtype=np.float64)

    # 1. Agregat
    agg_rows = []
    for model_name, col in MODEL_PRED_COLS.items():
        m = compute_metrics(y_true_all, df_eval[col].to_numpy())
        agg_rows.append({"Model": model_name, "N_Samples": int(len(df_eval)), **m})
    df_agg = pd.DataFrame(agg_rows)

    naive_mape = df_agg.loc[df_agg["Model"] == "Naive (Lag-1)", "MAPE_Pct"].values[0]
    snaive_mape = df_agg.loc[df_agg["Model"] == "Seasonal Naive (Lag-7)", "MAPE_Pct"].values[0]
    df_agg["Gain_vs_Naive_MAPE_Pct"] = ((naive_mape - df_agg["MAPE_Pct"]) / naive_mape * 100).round(2)
    df_agg["Gain_vs_SeasNaive_MAPE_Pct"] = ((snaive_mape - df_agg["MAPE_Pct"]) / snaive_mape * 100).round(2)
    df_agg.to_csv(tables_dir / "eval_aggregate_comparison.csv", index=False)

    # 2. Per Komoditas
    comm_rows = []
    for comm, grp in df_eval.groupby(COL_COMMODITY):
        yt = grp[COL_PRICE].to_numpy()
        for model_name, col in MODEL_PRED_COLS.items():
            m = compute_metrics(yt, grp[col].to_numpy())
            comm_rows.append({COL_COMMODITY: comm, "Model": model_name, "N_Samples": int(len(grp)), **m})
    df_comm = pd.DataFrame(comm_rows).sort_values([COL_COMMODITY, "MAPE_Pct"]).reset_index(drop=True)
    df_comm.to_csv(tables_dir / "eval_by_commodity.csv", index=False)

    # 3. Per Jenis Pasar
    market_order = ["Produsen", "Pasar Tradisional", "Pasar Modern"]
    mkt_rows = []
    for mkt in market_order:
        grp = df_eval[df_eval[COL_MARKET] == mkt]
        yt = grp[COL_PRICE].to_numpy()
        for model_name, col in MODEL_PRED_COLS.items():
            m = compute_metrics(yt, grp[col].to_numpy())
            mkt_rows.append({COL_MARKET: mkt, "Model": model_name, "N_Samples": int(len(grp)), **m})
    df_mkt = pd.DataFrame(mkt_rows)
    df_mkt.to_csv(tables_dir / "eval_by_market.csv", index=False)

    return {
        "aggregate": df_agg,
        "by_commodity": df_comm,
        "by_market": df_mkt,
    }


def evaluate_multistep_forecasting(
    df_cleaned: pd.DataFrame | None = None,
    registry: dict[str, Any] | None = None,
    horizon: int = 30,
    origins: list[str] | None = None,
    tables_dir: Path = TABLES_DIR,
) -> dict[str, pd.DataFrame]:
    """Evaluasi true recursive multi-step forecasting (H+1 s/d H+30) pada beberapa
    rolling origin di dalam Test Set untuk seluruh 925 seri valid.

    Setiap langkah h=1..30 hanya memakai prediksi sebelumnya (zero future leakage).
    """
    if df_cleaned is None:
        df_cleaned = pd.read_parquet(CLEANED_PARQUET)
    if registry is None:
        with open(METADATA_DIR / "model_registry.json", "r", encoding="utf-8") as f:
            registry = json.load(f)

    df_cleaned = df_cleaned.copy()
    df_cleaned[COL_DATE] = pd.to_datetime(df_cleaned[COL_DATE])
    test_start = pd.Timestamp(registry["test_start"])
    test_end = pd.Timestamp(registry["test_end"])

    if origins is None:
        # 3 origin berjarak 30 hari di dalam periode Test Set sehingga seluruh target H+1..H+30 ada di Test Set
        o1 = test_start - pd.Timedelta(days=1)
        o2 = o1 + pd.Timedelta(days=30)
        o3 = o2 + pd.Timedelta(days=30)
        origins = [d.strftime("%Y-%m-%d") for d in [o1, o2, o3] if d + pd.Timedelta(days=horizon) <= test_end]

    print(f"Evaluasi Multi-Step Rekursif (horizon={horizon} hari) pada origins: {origins}")
    tables_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[pd.DataFrame] = []

    for comm, comm_meta in sorted(registry["commodities"].items()):
        lgbm_bundle = joblib.load(PROJECT_ROOT / comm_meta["lgbm_model_path"])
        xgb_bundle = joblib.load(PROJECT_ROOT / comm_meta["xgb_model_path"])

        sub_c = (
            df_cleaned[df_cleaned[COL_COMMODITY] == comm]
            .sort_values([COL_PROVINCE, COL_MARKET, COL_DATE])
        )
        # Pre-index per seri agar akses cepat
        series_map: dict[tuple[str, str], pd.DataFrame] = {
            (p, m): g.set_index(COL_DATE)[COL_PRICE]
            for (p, m), g in sub_c.groupby([COL_PROVINCE, COL_MARKET], sort=False)
        }

        for origin_str in origins:
            origin_dt = pd.Timestamp(origin_str)
            hist_start = origin_dt - pd.Timedelta(days=35)
            fut_dates = pd.date_range(origin_dt + pd.Timedelta(days=1), periods=horizon, freq="D")

            keys: list[tuple[str, str]] = []
            hists_lgbm: list[list[float]] = []
            hists_xgb: list[list[float]] = []
            naive_mat: list[np.ndarray] = []
            snaive_mat: list[np.ndarray] = []
            actual_mat: list[np.ndarray] = []

            for (prov, mkt), s_price in series_map.items():
                past = s_price.loc[hist_start:origin_dt].to_numpy(dtype=np.float64)
                fut = s_price.reindex(fut_dates).to_numpy(dtype=np.float64)
                if len(past) >= 30 and not np.isnan(fut).any():
                    keys.append((prov, mkt))
                    hists_lgbm.append(list(past[-35:]))
                    hists_xgb.append(list(past[-35:]))
                    # Naive multi-step: nilai observasi terakhir pada origin
                    naive_mat.append(np.full(horizon, past[-1], dtype=np.float64))
                    # Seasonal Naive multi-step: siklus 7 hari terakhir sebelum origin
                    last_week = past[-7:]
                    snaive_mat.append(np.array([last_week[h % 7] for h in range(horizon)], dtype=np.float64))
                    actual_mat.append(fut)

            n_series = len(keys)
            if n_series == 0:
                continue

            actuals = np.vstack(actual_mat)
            preds_naive = np.vstack(naive_mat)
            preds_snaive = np.vstack(snaive_mat)
            preds_lgbm = np.zeros((n_series, horizon), dtype=np.float64)
            preds_xgb = np.zeros((n_series, horizon), dtype=np.float64)

            # Recursive loop h = 1..horizon (vektorisasi seluruh seri per langkah h)
            for h_idx, target_dt in enumerate(fut_dates):
                rows_l = [
                    compute_single_step_features(hists_lgbm[i], target_dt, keys[i][0], keys[i][1])
                    for i in range(n_series)
                ]
                X_l = pd.DataFrame(rows_l)
                step_l = predict_from_bundle(lgbm_bundle, X_l)
                preds_lgbm[:, h_idx] = step_l
                for i in range(n_series):
                    hists_lgbm[i].append(float(step_l[i]))

                rows_x = [
                    compute_single_step_features(hists_xgb[i], target_dt, keys[i][0], keys[i][1])
                    for i in range(n_series)
                ]
                X_x = pd.DataFrame(rows_x)
                step_x = predict_from_bundle(xgb_bundle, X_x)
                preds_xgb[:, h_idx] = step_x
                for i in range(n_series):
                    hists_xgb[i].append(float(step_x[i]))

            # Susun ke DataFrame panjang
            rec_df = pd.DataFrame(
                {
                    "OriginDate": origin_dt,
                    COL_DATE: np.tile(fut_dates.to_numpy(), n_series),
                    "HorizonDay": np.tile(np.arange(1, horizon + 1, dtype=np.int16), n_series),
                    COL_PROVINCE: np.repeat([k[0] for k in keys], horizon),
                    COL_COMMODITY: comm,
                    COL_MARKET: np.repeat([k[1] for k in keys], horizon),
                    COL_PRICE: actuals.ravel(),
                    "pred_naive": preds_naive.ravel(),
                    "pred_seasonal_naive": preds_snaive.ravel(),
                    "pred_lgbm": preds_lgbm.ravel(),
                    "pred_xgb": preds_xgb.ravel(),
                }
            )
            all_records.append(rec_df)

    df_ms = pd.concat(all_records, ignore_index=True)
    df_ms.to_parquet(PROCESSED_DATA_DIR / "test_predictions_multistep.parquet", index=False)

    # Ringkasan per jendela horizon: H1-H7, Exact H+7, H1-H30, Exact H+30
    horizon_slices = {
        "Horizon 1–7 Hari (Avg)": df_ms[df_ms["HorizonDay"] <= 7],
        "Exact H+7": df_ms[df_ms["HorizonDay"] == 7],
        "Horizon 1–30 Hari (Avg)": df_ms[df_ms["HorizonDay"] <= 30],
        "Exact H+30": df_ms[df_ms["HorizonDay"] == 30],
    }
    hz_rows = []
    for hz_label, sub in horizon_slices.items():
        yt = sub[COL_PRICE].to_numpy()
        for model_name, col in MODEL_PRED_COLS.items():
            m = compute_metrics(yt, sub[col].to_numpy())
            hz_rows.append({"Horizon": hz_label, "Model": model_name, "N_Samples": int(len(sub)), **m})
    df_hz = pd.DataFrame(hz_rows)
    df_hz.to_csv(tables_dir / "eval_multistep_horizons.csv", index=False)

    # Ringkasan per komoditas pada Horizon 1–7 Hari dan Horizon 1–30 Hari
    ms_comm_rows = []
    for hz_label, max_h in [("H1_H7", 7), ("H1_H30", 30)]:
        sub_h = df_ms[df_ms["HorizonDay"] <= max_h]
        for comm, grp in sub_h.groupby(COL_COMMODITY):
            yt = grp[COL_PRICE].to_numpy()
            for model_name, col in MODEL_PRED_COLS.items():
                m = compute_metrics(yt, grp[col].to_numpy())
                ms_comm_rows.append({"Horizon": hz_label, COL_COMMODITY: comm, "Model": model_name, **m})
    df_ms_comm = pd.DataFrame(ms_comm_rows)
    df_ms_comm.to_csv(tables_dir / "eval_multistep_by_commodity.csv", index=False)

    # Kurva error per hari (h = 1..30)
    step_rows = []
    for h_day, grp in df_ms.groupby("HorizonDay"):
        yt = grp[COL_PRICE].to_numpy()
        for model_name, col in MODEL_PRED_COLS.items():
            m = compute_metrics(yt, grp[col].to_numpy())
            step_rows.append({"HorizonDay": int(h_day), "Model": model_name, **m})
    df_step = pd.DataFrame(step_rows)
    df_step.to_csv(tables_dir / "eval_multistep_by_step.csv", index=False)

    return {
        "raw": df_ms,
        "horizons": df_hz,
        "by_commodity": df_ms_comm,
        "by_step": df_step,
    }


def plot_feature_importance_and_forecasts(
    df_eval_1step: pd.DataFrame | None = None,
    df_ms: pd.DataFrame | None = None,
    registry: dict[str, Any] | None = None,
    figures_dir: Path = FIGURES_DIR,
    tables_dir: Path = TABLES_DIR,
    dpi: int = FIGURE_DPI,
) -> None:
    """Menghasilkan seluruh grafik evaluasi & interpretabilitas 300 DPI:
    - 10_model_evaluation_comparison.png (MAPE per komoditas & jenis pasar)
    - 11_feature_importance_comparison.png (Gain Importance LightGBM vs XGBoost)
    - 12_shap_summary_plot.png (SHAP Summary Plot pada sampel Test Set)
    - 13_multistep_horizon_error.png (Kurva error H+1..H+30 & perbandingan H+7 vs H+30)
    - 14_actual_vs_predicted_testset.png (Aktual vs Prediksi pada Test Set)
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    if df_eval_1step is None:
        df_eval_1step = pd.read_parquet(PROCESSED_DATA_DIR / "test_predictions_1step.parquet")
    if df_ms is None:
        df_ms = pd.read_parquet(PROCESSED_DATA_DIR / "test_predictions_multistep.parquet")
    if registry is None:
        with open(METADATA_DIR / "model_registry.json", "r", encoding="utf-8") as f:
            registry = json.load(f)

    # -------------------------------------------------------------------------
    # Figure 10: Perbandingan MAPE per Komoditas & per Jenis Pasar (1-Step)
    # -------------------------------------------------------------------------
    df_comm = pd.read_csv(tables_dir / "eval_by_commodity.csv")
    df_mkt = pd.read_csv(tables_dir / "eval_by_market.csv")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.6, 1.0]})
    model_order = list(MODEL_PRED_COLS.keys())
    palette = {
        "Naive (Lag-1)": "#7f7f7f",
        "Seasonal Naive (Lag-7)": "#c7c7c7",
        "LightGBM": "#1f77b4",
        "XGBoost": "#ff7f0e",
    }

    comm_order = (
        df_comm[df_comm["Model"] == "LightGBM"]
        .sort_values("MAPE_Pct", ascending=False)[COL_COMMODITY]
        .tolist()
    )
    sns.barplot(
        data=df_comm,
        y=COL_COMMODITY,
        x="MAPE_Pct",
        hue="Model",
        hue_order=model_order,
        order=comm_order,
        palette=palette,
        ax=axes[0],
    )
    axes[0].set_title("Perbandingan MAPE (%) 1-Step per Komoditas (Test Set)", fontweight="bold")
    axes[0].set_xlabel("MAPE (%) — Semakin Rendah Semakin Baik")
    axes[0].set_ylabel("Komoditas")
    axes[0].legend(title="Model", loc="lower right", fontsize=8)

    sns.barplot(
        data=df_mkt,
        x=COL_MARKET,
        y="MAPE_Pct",
        hue="Model",
        hue_order=model_order,
        palette=palette,
        ax=axes[1],
    )
    axes[1].set_title("Perbandingan MAPE (%) 1-Step per Jenis Pasar", fontweight="bold")
    axes[1].set_xlabel("Jenis Pasar")
    axes[1].set_ylabel("MAPE (%)")
    axes[1].legend(title="Model", loc="upper right", fontsize=8)

    fig.suptitle("Evaluasi 1-Step Ahead: Baseline vs LightGBM vs XGBoost (Nov 2025 – Feb 2026)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(figures_dir / "10_model_evaluation_comparison.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 11: Feature Importance (Agregat 10 Komoditas, LightGBM vs XGBoost)
    # -------------------------------------------------------------------------
    lgbm_imps = []
    xgb_imps = []
    for comm, meta in registry["commodities"].items():
        lb = joblib.load(PROJECT_ROOT / meta["lgbm_model_path"])
        xb = joblib.load(PROJECT_ROOT / meta["xgb_model_path"])

        l_gain = lb["model"].booster_.feature_importance(importance_type="gain").astype(float)
        if l_gain.sum() > 0:
            l_gain = l_gain / l_gain.sum() * 100.0
        lgbm_imps.append(pd.Series(l_gain, index=lb["feature_cols"], name=comm))

        x_gain_dict = xb["model"].get_booster().get_score(importance_type="gain")
        x_gain = np.array([x_gain_dict.get(f, 0.0) for f in xb["feature_cols"]], dtype=float)
        if x_gain.sum() > 0:
            x_gain = x_gain / x_gain.sum() * 100.0
        xgb_imps.append(pd.Series(x_gain, index=xb["feature_cols"], name=comm))

    fi_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLS,
            "LightGBM_Gain_Pct": pd.concat(lgbm_imps, axis=1).mean(axis=1).values,
            "XGBoost_Gain_Pct": pd.concat(xgb_imps, axis=1).mean(axis=1).values,
        }
    )
    fi_df["Mean_Gain_Pct"] = (fi_df["LightGBM_Gain_Pct"] + fi_df["XGBoost_Gain_Pct"]) / 2.0
    fi_df = fi_df.sort_values("Mean_Gain_Pct", ascending=False).reset_index(drop=True)
    fi_df.to_csv(tables_dir / "eval_feature_importance.csv", index=False)

    top_fi = fi_df.head(15)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    sns.barplot(data=top_fi, y="Feature", x="LightGBM_Gain_Pct", color="#1f77b4", ax=axes[0])
    axes[0].set_title("Top 15 Feature Importance — LightGBM (Rata-rata Gain %)", fontweight="bold")
    axes[0].set_xlabel("Kontribusi Gain (%)")
    axes[0].set_ylabel("Fitur")

    sns.barplot(data=top_fi, y="Feature", x="XGBoost_Gain_Pct", color="#ff7f0e", ax=axes[1])
    axes[1].set_title("Top 15 Feature Importance — XGBoost (Rata-rata Gain %)", fontweight="bold")
    axes[1].set_xlabel("Kontribusi Gain (%)")
    axes[1].set_ylabel("")

    fig.suptitle("Interpretabilitas Model: Fitur Paling Dominan Penggerak Perubahan Harga (10 Komoditas)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(figures_dir / "11_feature_importance_comparison.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 12: SHAP Summary Plot (Sampel Test Set: Cabai Rawit & Bawang Merah)
    # -------------------------------------------------------------------------
    df_feat = pd.read_parquet(FEATURES_PARQUET)
    df_feat[COL_DATE] = pd.to_datetime(df_feat[COL_DATE])
    test_feat = df_feat[df_feat[COL_DATE] >= pd.Timestamp(registry["test_start"])]

    fig = plt.figure(figsize=(16, 7))
    for idx, comm in enumerate(["Cabai Rawit", "Bawang Merah"], start=1):
        ax = fig.add_subplot(1, 2, idx)
        plt.sca(ax)
        lb = joblib.load(PROJECT_ROOT / registry["commodities"][comm]["lgbm_model_path"])
        sub_te = test_feat[test_feat[COL_COMMODITY] == comm]
        sample_te = sub_te.sample(n=min(1500, len(sub_te)), random_state=42)[FEATURE_COLS].copy()
        for col, cats in lb["categories"].items():
            sample_te[col] = pd.Categorical(sample_te[col].astype(str), categories=cats)

        explainer = shap.TreeExplainer(lb["model"])
        shap_vals = explainer.shap_values(sample_te)
        shap.summary_plot(
            shap_vals,
            sample_te,
            max_display=12,
            show=False,
            plot_size=None,
            color_bar=(idx == 2),
        )
        ax.set_title(f"SHAP Summary — {comm} (LightGBM Delta Rp)", fontweight="bold", fontsize=11)
        ax.set_xlabel("SHAP value (dampak terhadap perubahan harga Rp)")

    fig.suptitle("Interpretabilitas SHAP: Arah & Besaran Dampak Fitur pada Prediksi Test Set", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(figures_dir / "12_shap_summary_plot.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 13: Multi-Step Horizon Error (H+1 .. H+30 & H+7 vs H+30)
    # -------------------------------------------------------------------------
    df_step = pd.read_csv(tables_dir / "eval_multistep_by_step.csv")
    df_hz = pd.read_csv(tables_dir / "eval_multistep_horizons.csv")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for model_name in model_order:
        sub = df_step[df_step["Model"] == model_name]
        ls = "--" if "Naive" in model_name else "-"
        lw = 1.8 if "Naive" in model_name else 2.4
        axes[0].plot(sub["HorizonDay"], sub["MAPE_Pct"], label=model_name, color=palette[model_name], linestyle=ls, linewidth=lw)
    axes[0].axvline(7, color="#333333", linestyle=":", linewidth=1.1, label="Horizon H+7")
    axes[0].axvline(30, color="#666666", linestyle=":", linewidth=1.1, label="Horizon H+30")
    axes[0].set_title("Kurva Degradasi Error Multi-Step Rekursif (H+1 s/d H+30)", fontweight="bold")
    axes[0].set_xlabel("Horizon Prediksi (Hari ke-h)")
    axes[0].set_ylabel("MAPE (%)")
    axes[0].legend(fontsize=8)

    hz_focus = df_hz[df_hz["Horizon"].isin(["Horizon 1–7 Hari (Avg)", "Exact H+7", "Horizon 1–30 Hari (Avg)", "Exact H+30"])]
    sns.barplot(
        data=hz_focus,
        x="Horizon",
        y="MAPE_Pct",
        hue="Model",
        hue_order=model_order,
        palette=palette,
        ax=axes[1],
    )
    axes[1].set_title("Perbandingan MAPE (%) pada Horizon H+7 dan H+30", fontweight="bold")
    axes[1].set_xlabel("Jendela Horizon")
    axes[1].set_ylabel("MAPE (%)")
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].legend(title="Model", fontsize=8)

    fig.suptitle("Evaluasi Multi-Step Forecasting Rekursif (3 Rolling Origins × 925 Seri Valid)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(figures_dir / "13_multistep_horizon_error.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 14: Plot Aktual vs Prediksi pada Test Set (4 Seri Representatif)
    # -------------------------------------------------------------------------
    rep_series = [
        ("DKI Jakarta", "Cabai Rawit", "Pasar Tradisional"),
        ("Jawa Timur", "Bawang Merah", "Pasar Tradisional"),
        ("Papua", "Beras", "Pasar Tradisional"),
        ("Jawa Barat", "Daging Ayam", "Produsen"),
    ]
    df_eval_1step[COL_DATE] = pd.to_datetime(df_eval_1step[COL_DATE])
    df_ms[COL_DATE] = pd.to_datetime(df_ms[COL_DATE])
    first_origin = df_ms["OriginDate"].min()

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for ax, (prov, comm, mkt) in zip(axes.flat, rep_series):
        s1 = df_eval_1step[
            (df_eval_1step[COL_PROVINCE] == prov)
            & (df_eval_1step[COL_COMMODITY] == comm)
            & (df_eval_1step[COL_MARKET] == mkt)
        ].sort_values(COL_DATE)

        sms = df_ms[
            (df_ms["OriginDate"] == first_origin)
            & (df_ms[COL_PROVINCE] == prov)
            & (df_ms[COL_COMMODITY] == comm)
            & (df_ms[COL_MARKET] == mkt)
        ].sort_values(COL_DATE)

        ax.plot(s1[COL_DATE], s1[COL_PRICE], label="Aktual (Test Set)", color="black", linewidth=2.0)
        ax.plot(s1[COL_DATE], s1["pred_lgbm"], label="LightGBM (1-Step)", color="#1f77b4", linestyle="--", linewidth=1.4, alpha=0.9)
        ax.plot(s1[COL_DATE], s1["pred_xgb"], label="XGBoost (1-Step)", color="#ff7f0e", linestyle=":", linewidth=1.5, alpha=0.9)
        if len(sms) > 0:
            ax.plot(sms[COL_DATE], sms["pred_lgbm"], label="LightGBM (Rekursif 30 Hari)", color="#2ca02c", linewidth=2.0, alpha=0.85)

        m_l = compute_metrics(s1[COL_PRICE].to_numpy(), s1["pred_lgbm"].to_numpy())
        ax.set_title(f"{prov} — {comm} ({mkt})\n1-Step LGBM: MAE Rp{m_l['MAE_Rp']:,.0f} | MAPE {m_l['MAPE_Pct']:.2f}%", fontweight="bold", fontsize=10)
        ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("Rp{x:,.0f}"))
        ax.tick_params(axis="x", rotation=20)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle("Perbandingan Harga Aktual vs Prediksi pada Test Set (Nov 2025 – Feb 2026)", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(figures_dir / "14_actual_vs_predicted_testset.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def run_evaluation_pipeline() -> dict[str, Any]:
    """Menjalankan evaluasi 1-step, multi-step H+7/H+30, dan menyimpan seluruh grafik 300 DPI."""
    df_preds_1step = pd.read_parquet(PROCESSED_DATA_DIR / "test_predictions_1step.parquet")
    with open(METADATA_DIR / "model_registry.json", "r", encoding="utf-8") as f:
        registry = json.load(f)

    res_1step = evaluate_predictions(df_preds_1step)
    res_ms = evaluate_multistep_forecasting(registry=registry)
    plot_feature_importance_and_forecasts(df_eval_1step=df_preds_1step, df_ms=res_ms["raw"], registry=registry)
    return {"one_step": res_1step, "multi_step": res_ms}


if __name__ == "__main__":
    print("=== MENJALANKAN PIPELINE EVALUASI LENGKAP (1-STEP + MULTI-STEP H+7/H+30 + SHAP) ===")
    results = run_evaluation_pipeline()
    print("\n--- 1. PERBANDINGAN AGREGAT (1-STEP TEST SET) ---")
    print(results["one_step"]["aggregate"].to_string(index=False))
    print("\n--- 2. PERBANDINGAN PER JENIS PASAR (1-STEP TEST SET) ---")
    print(results["one_step"]["by_market"].to_string(index=False))
    print("\n--- 3. EVALUASI MULTI-STEP REKURSIF (H+7 & H+30) ---")
    print(results["multi_step"]["horizons"].to_string(index=False))
    print(f"\nSeluruh tabel disimpan di : {TABLES_DIR}")
    print(f"Seluruh grafik 300 DPI di : {FIGURES_DIR}")
