"""Modul Evaluasi Bapanas (Skala Rupiah Asli pasca np.expm1()):
- Breakdown 1-step: Agregat, per level_harga (3), per Komoditas (seluruh komoditas aktif).
- Multi-Step Recursive Forecasting (H+1 s/d H+30) pada 3 rolling origin di Test Set.
- Interpretabilitas: Feature Importance per level_harga & SHAP Summary Plot (Konsumen).
- Grafik resolusi tinggi 300 DPI (Bahasa Indonesia, format Rupiah) di reports/figures/.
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
    FIGURE_DPI,
    FIGURES_DIR,
    GROUP_COLS,
    LEVEL_ORDER,
    MODEL_REGISTRY_PATH,
    PROJECT_ROOT,
    TABLES_DIR,
    TEST_PREDS_1STEP_PARQUET,
    TEST_PREDS_MULTISTEP_PARQUET,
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
    """Menghitung MAE (Rp), RMSE (Rp), dan MAPE (%) pada skala Rupiah asli."""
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
    """Menghasilkan 3 tabel breakdown 1-step wajib:
    1. eval_aggregate_comparison.csv
    2. eval_by_level.csv
    3. eval_by_commodity.csv
    """
    tables_dir.mkdir(parents=True, exist_ok=True)
    y_true_all = df_eval[COL_HARGA].to_numpy(dtype=np.float64)

    # 1. Agregat
    agg_rows = []
    for model_name, col in MODEL_PRED_COLS.items():
        m = compute_metrics(y_true_all, df_eval[col].to_numpy())
        agg_rows.append({"Model": model_name, "N_Samples": int(len(df_eval)), **m})
    df_agg = pd.DataFrame(agg_rows)
    naive_mape = df_agg.loc[df_agg["Model"] == "Naive (Lag-1)", "MAPE_Pct"].values[0]
    snaive_mape = df_agg.loc[df_agg["Model"] == "Seasonal Naive (Lag-7)", "MAPE_Pct"].values[0]
    df_agg["Gain_vs_Naive_MAPE_Pct"] = ((naive_mape - df_agg["MAPE_Pct"]) / naive_mape * 100.0).round(2)
    df_agg["Gain_vs_SeasNaive_MAPE_Pct"] = ((snaive_mape - df_agg["MAPE_Pct"]) / snaive_mape * 100.0).round(2)
    df_agg.to_csv(tables_dir / "eval_aggregate_comparison.csv", index=False)

    # 2. Per Level Harga
    lvl_rows = []
    for lvl in LEVEL_ORDER:
        grp = df_eval[df_eval[COL_LEVEL].astype(str) == lvl]
        if grp.empty:
            continue
        yt = grp[COL_HARGA].to_numpy()
        for model_name, col in MODEL_PRED_COLS.items():
            m = compute_metrics(yt, grp[col].to_numpy())
            lvl_rows.append({COL_LEVEL: lvl, "Model": model_name, "N_Samples": int(len(grp)), **m})
    df_lvl = pd.DataFrame(lvl_rows)
    df_lvl.to_csv(tables_dir / "eval_by_level.csv", index=False)

    # 3. Per Komoditas (dikelompokkan per level_harga + komoditas agar tidak mencampur level)
    comm_rows = []
    for (lvl, comm), grp in df_eval.groupby([COL_LEVEL, COL_KOMODITAS], observed=True):
        yt = grp[COL_HARGA].to_numpy()
        for model_name, col in MODEL_PRED_COLS.items():
            m = compute_metrics(yt, grp[col].to_numpy())
            comm_rows.append({COL_LEVEL: str(lvl), COL_KOMODITAS: str(comm), "Model": model_name, "N_Samples": int(len(grp)), **m})
    df_comm = pd.DataFrame(comm_rows).sort_values([COL_LEVEL, COL_KOMODITAS, "MAPE_Pct"]).reset_index(drop=True)
    df_comm.to_csv(tables_dir / "eval_by_commodity.csv", index=False)

    return {"aggregate": df_agg, "by_level": df_lvl, "by_commodity": df_comm}


def evaluate_multistep_forecasting(
    df_cleaned: pd.DataFrame | None = None,
    registry: dict[str, Any] | None = None,
    horizon: int = 30,
    origins: list[str] | None = None,
    tables_dir: Path = TABLES_DIR,
) -> dict[str, pd.DataFrame]:
    """Simulasi true recursive multi-step forecasting (H+1 s/d H+30) pada Test Set
    lintas 3 rolling origin untuk seluruh seri aktif tanpa data leakage.
    """
    if df_cleaned is None:
        df_cleaned = pd.read_parquet(CLEANED_PARQUET)
    if registry is None:
        with open(MODEL_REGISTRY_PATH, "r", encoding="utf-8") as f:
            registry = json.load(f)

    df_cleaned = df_cleaned.copy()
    df_cleaned[COL_DATE] = pd.to_datetime(df_cleaned[COL_DATE])
    test_start = pd.Timestamp(registry["test_start"])
    test_end = pd.Timestamp(registry["test_end"])

    if origins is None:
        o1 = test_start - pd.Timedelta(days=1)
        o2 = o1 + pd.Timedelta(days=30)
        o3 = o2 + pd.Timedelta(days=30)
        origins = [d.strftime("%Y-%m-%d") for d in [o1, o2, o3] if d + pd.Timedelta(days=horizon) <= test_end]

    print(f"Evaluasi Multi-Step Rekursif (horizon={horizon} hari) pada origins: {origins}")
    tables_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[pd.DataFrame] = []

    for lvl in LEVEL_ORDER:
        if lvl not in registry["levels"]:
            continue
        lvl_meta = registry["levels"][lvl]
        lgbm_bundle = joblib.load(PROJECT_ROOT / lvl_meta["lgbm_model_path"])
        xgb_bundle = joblib.load(PROJECT_ROOT / lvl_meta["xgb_model_path"])

        sub_l = df_cleaned[df_cleaned[COL_LEVEL].astype(str) == lvl].sort_values(GROUP_COLS + [COL_DATE])
        # Pre-index per seri untuk lookup cepat
        series_map: dict[tuple[str, int], tuple[str, pd.Series]] = {}
        for (prov, kid), g in sub_l.groupby(GROUP_COLS, sort=False, observed=True):
            kom_name = str(g[COL_KOMODITAS].iloc[0])
            series_map[(str(prov), int(kid))] = (kom_name, g.set_index(COL_DATE)[COL_HARGA])

        for origin_str in origins:
            origin_dt = pd.Timestamp(origin_str)
            hist_start = origin_dt - pd.Timedelta(days=35)
            fut_dates = pd.date_range(origin_dt + pd.Timedelta(days=1), periods=horizon, freq="D")

            keys: list[tuple[str, int, str]] = []
            hists_lgbm: list[list[float]] = []
            hists_xgb: list[list[float]] = []
            naive_mat: list[np.ndarray] = []
            snaive_mat: list[np.ndarray] = []
            actual_mat: list[np.ndarray] = []

            for (prov, kid), (kom_name, s_price) in series_map.items():
                past = s_price.loc[hist_start:origin_dt].to_numpy(dtype=np.float64)
                fut = s_price.reindex(fut_dates).to_numpy(dtype=np.float64)
                if len(past) >= 30 and not np.isnan(past[-30:]).any() and not np.isnan(fut).any():
                    keys.append((prov, kid, kom_name))
                    hists_lgbm.append(list(past[-35:]))
                    hists_xgb.append(list(past[-35:]))
                    naive_mat.append(np.full(horizon, past[-1], dtype=np.float64))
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

            for h_idx, target_dt in enumerate(fut_dates):
                X_l = pd.DataFrame(
                    [compute_single_step_features(hists_lgbm[i], target_dt, keys[i][0], keys[i][1]) for i in range(n_series)]
                )
                step_l = predict_from_bundle(lgbm_bundle, X_l)
                preds_lgbm[:, h_idx] = step_l
                for i in range(n_series):
                    hists_lgbm[i].append(float(step_l[i]))

                X_x = pd.DataFrame(
                    [compute_single_step_features(hists_xgb[i], target_dt, keys[i][0], keys[i][1]) for i in range(n_series)]
                )
                step_x = predict_from_bundle(xgb_bundle, X_x)
                preds_xgb[:, h_idx] = step_x
                for i in range(n_series):
                    hists_xgb[i].append(float(step_x[i]))

            all_records.append(
                pd.DataFrame(
                    {
                        "OriginDate": origin_dt,
                        COL_DATE: np.tile(fut_dates.to_numpy(), n_series),
                        "HorizonDay": np.tile(np.arange(1, horizon + 1, dtype=np.int16), n_series),
                        COL_LEVEL: lvl,
                        COL_PROVINSI: np.repeat([k[0] for k in keys], horizon),
                        COL_KOMODITAS_ID: np.repeat([k[1] for k in keys], horizon),
                        COL_KOMODITAS: np.repeat([k[2] for k in keys], horizon),
                        COL_HARGA: actuals.ravel(),
                        "pred_naive": preds_naive.ravel(),
                        "pred_seasonal_naive": preds_snaive.ravel(),
                        "pred_lgbm": preds_lgbm.ravel(),
                        "pred_xgb": preds_xgb.ravel(),
                    }
                )
            )

    df_ms = pd.concat(all_records, ignore_index=True)
    df_ms.to_parquet(TEST_PREDS_MULTISTEP_PARQUET, index=False, compression="snappy")

    # Ringkasan horizon H+7 & H+30
    slices = {
        "Rata-rata H+1 s/d H+7": df_ms[df_ms["HorizonDay"] <= 7],
        "Tepat H+7": df_ms[df_ms["HorizonDay"] == 7],
        "Rata-rata H+1 s/d H+30": df_ms[df_ms["HorizonDay"] <= 30],
        "Tepat H+30": df_ms[df_ms["HorizonDay"] == 30],
    }
    hz_rows = []
    for hz_label, sub in slices.items():
        yt = sub[COL_HARGA].to_numpy()
        for model_name, col in MODEL_PRED_COLS.items():
            hz_rows.append({"Horizon": hz_label, "Model": model_name, "N_Samples": int(len(sub)), **compute_metrics(yt, sub[col].to_numpy())})
    df_hz = pd.DataFrame(hz_rows)
    df_hz.to_csv(tables_dir / "eval_multistep_horizons.csv", index=False)

    # Multi-step per level_harga
    lvl_ms_rows = []
    for hz_label, max_h in [("H1_H7", 7), ("H1_H30", 30)]:
        sub_h = df_ms[df_ms["HorizonDay"] <= max_h]
        for lvl in LEVEL_ORDER:
            grp = sub_h[sub_h[COL_LEVEL] == lvl]
            if grp.empty:
                continue
            yt = grp[COL_HARGA].to_numpy()
            for model_name, col in MODEL_PRED_COLS.items():
                lvl_ms_rows.append({"Horizon": hz_label, COL_LEVEL: lvl, "Model": model_name, **compute_metrics(yt, grp[col].to_numpy())})
    df_ms_lvl = pd.DataFrame(lvl_ms_rows)
    df_ms_lvl.to_csv(tables_dir / "eval_multistep_by_level.csv", index=False)

    # Multi-step per komoditas (Konsumen)
    comm_ms_rows = []
    for hz_label, max_h in [("H1_H7", 7), ("H1_H30", 30)]:
        sub_h = df_ms[(df_ms["HorizonDay"] <= max_h) & (df_ms[COL_LEVEL] == "Konsumen")]
        for comm, grp in sub_h.groupby(COL_KOMODITAS):
            yt = grp[COL_HARGA].to_numpy()
            for model_name, col in MODEL_PRED_COLS.items():
                comm_ms_rows.append({"Horizon": hz_label, COL_KOMODITAS: comm, "Model": model_name, **compute_metrics(yt, grp[col].to_numpy())})
    df_ms_comm = pd.DataFrame(comm_ms_rows)
    df_ms_comm.to_csv(tables_dir / "eval_multistep_by_commodity.csv", index=False)

    # Degradasi error harian h=1..30
    step_rows = []
    for h_day, grp in df_ms.groupby("HorizonDay"):
        yt = grp[COL_HARGA].to_numpy()
        for model_name, col in MODEL_PRED_COLS.items():
            step_rows.append({"HorizonDay": int(h_day), "Model": model_name, **compute_metrics(yt, grp[col].to_numpy())})
    df_step = pd.DataFrame(step_rows)
    df_step.to_csv(tables_dir / "eval_multistep_by_step.csv", index=False)

    return {"raw": df_ms, "horizons": df_hz, "by_level": df_ms_lvl, "by_commodity": df_ms_comm, "by_step": df_step}


def plot_evaluation_figures(
    df_eval_1step: pd.DataFrame | None = None,
    df_ms: pd.DataFrame | None = None,
    registry: dict[str, Any] | None = None,
    figures_dir: Path = FIGURES_DIR,
    tables_dir: Path = TABLES_DIR,
    dpi: int = FIGURE_DPI,
) -> None:
    """Menyimpan seluruh grafik evaluasi & interpretabilitas 300 DPI (Bahasa Indonesia)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    if df_eval_1step is None:
        df_eval_1step = pd.read_parquet(TEST_PREDS_1STEP_PARQUET)
    if df_ms is None:
        df_ms = pd.read_parquet(TEST_PREDS_MULTISTEP_PARQUET)
    if registry is None:
        with open(MODEL_REGISTRY_PATH, "r", encoding="utf-8") as f:
            registry = json.load(f)

    model_order = list(MODEL_PRED_COLS.keys())
    palette = {
        "Naive (Lag-1)": "#7f7f7f",
        "Seasonal Naive (Lag-7)": "#c7c7c7",
        "LightGBM": "#1f77b4",
        "XGBoost": "#ff7f0e",
    }

    # 1. Perbandingan MAPE 1-Step per Level Harga & Top 12 Komoditas Konsumen
    df_lvl = pd.read_csv(tables_dir / "eval_by_level.csv")
    df_comm = pd.read_csv(tables_dir / "eval_by_commodity.csv")
    comm_kons = df_comm[df_comm[COL_LEVEL] == "Konsumen"]
    top12_comms = (
        comm_kons[comm_kons["Model"] == "LightGBM"]
        .sort_values("MAPE_Pct", ascending=False)[COL_KOMODITAS]
        .head(12)
        .tolist()
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.0, 1.5]})
    sns.barplot(data=df_lvl, x=COL_LEVEL, y="MAPE_Pct", hue="Model", hue_order=model_order, palette=palette, ax=axes[0])
    axes[0].set_title("Perbandingan MAPE (%) 1-Step per Level Harga", fontweight="bold")
    axes[0].set_xlabel("Level Harga")
    axes[0].set_ylabel("MAPE (%)")
    axes[0].legend(title="Model", fontsize=8)

    sns.barplot(
        data=comm_kons[comm_kons[COL_KOMODITAS].isin(top12_comms)],
        y=COL_KOMODITAS,
        x="MAPE_Pct",
        hue="Model",
        hue_order=model_order,
        order=top12_comms,
        palette=palette,
        ax=axes[1],
    )
    axes[1].set_title("MAPE (%) 1-Step pada 12 Komoditas Konsumen Paling Dinamis", fontweight="bold")
    axes[1].set_xlabel("MAPE (%)")
    axes[1].set_ylabel("Komoditas")
    axes[1].legend(title="Model", loc="lower right", fontsize=8)

    fig.suptitle("Evaluasi 1-Step Ahead Bapanas: Baseline vs LightGBM vs XGBoost", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(figures_dir / "10_model_evaluation_by_level_commodity.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # 2. Feature Importance per Level Harga (dinamis mengikuti level aktif di registry)
    active_levels = [lvl for lvl in LEVEL_ORDER if lvl in registry["levels"]]
    fi_records = []
    fig, axes = plt.subplots(1, len(active_levels), figsize=(6 * len(active_levels), 6))
    if len(active_levels) == 1:
        axes = [axes]
    for ax, lvl in zip(axes, active_levels):
        meta = registry["levels"][lvl]
        lb = joblib.load(PROJECT_ROOT / meta["lgbm_model_path"])
        xb = joblib.load(PROJECT_ROOT / meta["xgb_model_path"])

        l_gain = lb["model"].booster_.feature_importance(importance_type="gain").astype(float)
        if l_gain.sum() > 0:
            l_gain = l_gain / l_gain.sum() * 100.0
        x_dict = xb["model"].get_booster().get_score(importance_type="gain")
        x_gain = np.array([x_dict.get(f, 0.0) for f in lb["feature_cols"]], dtype=float)
        if x_gain.sum() > 0:
            x_gain = x_gain / x_gain.sum() * 100.0

        lvl_fi = pd.DataFrame(
            {
                COL_LEVEL: lvl,
                "Feature": lb["feature_cols"],
                "LightGBM_Gain_Pct": l_gain,
                "XGBoost_Gain_Pct": x_gain,
                "Mean_Gain_Pct": (l_gain + x_gain) / 2.0,
            }
        ).sort_values("Mean_Gain_Pct", ascending=False)
        fi_records.append(lvl_fi)

        top12 = lvl_fi.head(12)
        sns.barplot(data=top12, y="Feature", x="Mean_Gain_Pct", color="#1f77b4", ax=ax)
        ax.set_title(f"Top 12 Fitur — {lvl}", fontweight="bold")
        ax.set_xlabel("Rata-rata Gain Importance (%)")
        ax.set_ylabel("Fitur" if lvl == active_levels[0] else "")

    pd.concat(fi_records, ignore_index=True).to_csv(tables_dir / "eval_feature_importance.csv", index=False)
    fig.suptitle("Interpretabilitas Model: Fitur Paling Berpengaruh per Level Harga", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(figures_dir / "11_feature_importance_per_level.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # 3. SHAP Summary Plot (Sampel Test Set Konsumen — LightGBM)
    df_feat = pd.read_parquet(FEATURES_PARQUET)
    df_feat[COL_DATE] = pd.to_datetime(df_feat[COL_DATE])
    te_kons = df_feat[(df_feat[COL_DATE] >= pd.Timestamp(registry["test_start"])) & (df_feat[COL_LEVEL].astype(str) == "Konsumen")]
    if len(te_kons) > 0:
        lb_k = joblib.load(PROJECT_ROOT / registry["levels"]["Konsumen"]["lgbm_model_path"])
        sample_te = te_kons.sample(n=min(2000, len(te_kons)), random_state=42)[FEATURE_COLS].copy()
        for col, cats in lb_k["categories"].items():
            sample_te[col] = pd.Categorical(sample_te[col].astype(str), categories=cats)

        explainer = shap.TreeExplainer(lb_k["model"])
        shap_vals = explainer.shap_values(sample_te)
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_vals, sample_te, max_display=14, show=False)
        plt.title("SHAP Summary Plot — Model Global Konsumen (Perubahan Log-Harga Harian)", fontweight="bold")
        plt.tight_layout()
        plt.savefig(figures_dir / "12_shap_summary_konsumen.png", dpi=dpi, bbox_inches="tight")
        plt.close()

    # 4. Degradasi Multi-Step Error H+1 s/d H+30
    df_step = pd.read_csv(tables_dir / "eval_multistep_by_step.csv")
    df_hz = pd.read_csv(tables_dir / "eval_multistep_horizons.csv")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for model_name in model_order:
        sub = df_step[df_step["Model"] == model_name]
        ls = "--" if "Naive" in model_name else "-"
        lw = 1.8 if "Naive" in model_name else 2.4
        axes[0].plot(sub["HorizonDay"], sub["MAPE_Pct"], label=model_name, color=palette[model_name], linestyle=ls, linewidth=lw)
    axes[0].axvline(7, color="#333333", linestyle=":", linewidth=1.1, label="H+7")
    axes[0].axvline(30, color="#666666", linestyle=":", linewidth=1.1, label="H+30")
    axes[0].set_title("Degradasi MAPE (%) Rekursif dari Hari ke-1 hingga Hari ke-30", fontweight="bold")
    axes[0].set_xlabel("Horizon Prediksi (Hari ke-h)")
    axes[0].set_ylabel("MAPE (%)")
    axes[0].legend(fontsize=8)

    sns.barplot(data=df_hz, x="Horizon", y="MAPE_Pct", hue="Model", hue_order=model_order, palette=palette, ax=axes[1])
    axes[1].set_title("Perbandingan MAPE (%) pada Horizon H+7 dan H+30", fontweight="bold")
    axes[1].set_xlabel("Jendela Horizon")
    axes[1].set_ylabel("MAPE (%)")
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].legend(title="Model", fontsize=8)

    fig.suptitle("Evaluasi Multi-Step Recursive Forecasting Bapanas (Test Set)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(figures_dir / "13_multistep_horizon_error.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # 5. Aktual vs Prediksi pada Test Set (4 sampel representatif)
    rep_cases = [
        ("DKI Jakarta", "Konsumen", "Cabai Rawit Merah"),
        ("Jawa Timur", "Konsumen", "Bawang Merah"),
        ("Jawa Barat", "Konsumen", "Beras Medium"),
        ("Jawa Tengah", "Produsen", "Telur Ayam Ras"),
    ]
    df_eval_1step[COL_DATE] = pd.to_datetime(df_eval_1step[COL_DATE])
    df_ms[COL_DATE] = pd.to_datetime(df_ms[COL_DATE])
    first_origin = df_ms["OriginDate"].min()

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for ax, (prov, lvl, comm) in zip(axes.flat, rep_cases):
        s1 = df_eval_1step[
            (df_eval_1step[COL_PROVINSI].astype(str) == prov)
            & (df_eval_1step[COL_LEVEL].astype(str) == lvl)
            & (df_eval_1step[COL_KOMODITAS].astype(str) == comm)
        ].sort_values(COL_DATE)
        sms = df_ms[
            (df_ms["OriginDate"] == first_origin)
            & (df_ms[COL_PROVINSI].astype(str) == prov)
            & (df_ms[COL_LEVEL].astype(str) == lvl)
            & (df_ms[COL_KOMODITAS].astype(str) == comm)
        ].sort_values(COL_DATE)

        if s1.empty:
            ax.set_title(f"{prov} — {comm} ({lvl}) [Tidak tersedia]")
            continue

        ax.plot(s1[COL_DATE], s1[COL_HARGA], label="Aktual (Test Set)", color="black", linewidth=2.0)
        ax.plot(s1[COL_DATE], s1["pred_lgbm"], label="LightGBM (1-Step)", color="#1f77b4", linestyle="--", linewidth=1.4)
        ax.plot(s1[COL_DATE], s1["pred_xgb"], label="XGBoost (1-Step)", color="#ff7f0e", linestyle=":", linewidth=1.5)
        if not sms.empty:
            ax.plot(sms[COL_DATE], sms["pred_lgbm"], label="LightGBM (Rekursif 30 Hari)", color="#2ca02c", linewidth=2.0)

        m_l = compute_metrics(s1[COL_HARGA].to_numpy(), s1["pred_lgbm"].to_numpy())
        ax.set_title(f"{prov} — {comm} ({lvl})\n1-Step LGBM: MAE Rp{m_l['MAE_Rp']:,.0f} | MAPE {m_l['MAPE_Pct']:.2f}%", fontweight="bold", fontsize=10)
        ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("Rp{x:,.0f}"))
        ax.tick_params(axis="x", rotation=20)
        ax.legend(fontsize=8)

    fig.suptitle("Perbandingan Harga Aktual vs Prediksi pada Test Set Bapanas", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(figures_dir / "14_actual_vs_predicted_testset.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def run_evaluation_pipeline() -> dict[str, Any]:
    """Menjalankan evaluasi 1-step, multi-step H+7/H+30, dan menyimpan seluruh grafik 300 DPI."""
    df_1step = pd.read_parquet(TEST_PREDS_1STEP_PARQUET)
    with open(MODEL_REGISTRY_PATH, "r", encoding="utf-8") as f:
        registry = json.load(f)

    res_1step = evaluate_predictions(df_1step)
    res_ms = evaluate_multistep_forecasting(registry=registry)
    plot_evaluation_figures(df_eval_1step=df_1step, df_ms=res_ms["raw"], registry=registry)
    return {"one_step": res_1step, "multi_step": res_ms}


if __name__ == "__main__":
    print("=== MENJALANKAN PIPELINE EVALUASI BAPANAS (1-STEP + MULTI-STEP H+7/H+30 + SHAP) ===")
    res = run_evaluation_pipeline()
    print("\n--- 1. PERBANDINGAN AGREGAT (1-STEP TEST SET) ---")
    print(res["one_step"]["aggregate"].to_string(index=False))
    print("\n--- 2. PERBANDINGAN PER LEVEL HARGA (1-STEP TEST SET) ---")
    print(res["one_step"]["by_level"].to_string(index=False))
    print("\n--- 3. EVALUASI MULTI-STEP REKURSIF (H+7 & H+30) ---")
    print(res["multi_step"]["horizons"].to_string(index=False))
    print(f"\nTabel tersimpan di  : {TABLES_DIR}")
    print(f"Grafik 300 DPI di   : {FIGURES_DIR}")
