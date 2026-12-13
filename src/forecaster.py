"""Modul Tahap 5: Inferensi Rekursif (7–30 Hari) & Early Warning System (EWS) Bapanas.

Siap dipanggil dari CLI maupun Notebook setelah model terlatih di artifacts/models/
dan katalog metadata di artifacts/metadata/ tersedia.

Contoh uji CLI:
  python -m src.forecaster --provinsi "Jawa Timur" --level "Konsumen" --komoditas "Cabai Rawit Merah" --horizon 14
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CLEANED_PARQUET,
    COL_DATE,
    COL_HARGA,
    COL_KOMODITAS,
    COL_KOMODITAS_ID,
    COL_LEVEL,
    COL_PROVINSI,
    COL_SATUAN,
    DEFAULT_HORIZON_DAYS,
    EWS_BASELINE_WINDOW_DAYS,
    EWS_THRESHOLD_SIAGA,
    EWS_THRESHOLD_WASPADA,
    MAX_HORIZON_DAYS,
    METADATA_DIR,
    MODEL_REGISTRY_PATH,
    PROJECT_ROOT,
    VALID_SERIES_CATALOG,
)
from src.features import compute_single_step_features
from src.train import predict_from_bundle


@lru_cache(maxsize=1)
def _load_catalog() -> dict[str, Any]:
    with open(VALID_SERIES_CATALOG, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _load_registry() -> dict[str, Any]:
    with open(MODEL_REGISTRY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=6)
def _load_model_bundle(model_rel_path: str) -> dict[str, Any]:
    return joblib.load(PROJECT_ROOT / model_rel_path)


@lru_cache(maxsize=1)
def _load_history_table() -> pd.DataFrame:
    """Memuat riwayat harga terbaru (utamakan cache 60 hari di artifacts/metadata/ agar ringan)."""
    cache_path = METADATA_DIR / "recent_history_60d.parquet"
    src_path = cache_path if cache_path.exists() else CLEANED_PARQUET
    df = pd.read_parquet(src_path)
    df[COL_DATE] = pd.to_datetime(df[COL_DATE])
    return df


def list_valid_series(
    provinsi: str | None = None,
    level_harga: str | None = None,
) -> pd.DataFrame:
    """Mengembalikan tabel seri valid untuk keperluan validasi/pencarian kombinasi."""
    df = pd.DataFrame(_load_catalog()["valid_series"])
    if provinsi:
        df = df[df[COL_PROVINSI].str.lower() == provinsi.strip().lower()]
    if level_harga:
        df = df[df[COL_LEVEL].str.lower() == level_harga.strip().lower()]
    return df.reset_index(drop=True)


def _classify_ews(diff_pct: float) -> tuple[str, list[str]]:
    """Logika klasifikasi peringatan dini berbasis ambang batas kenaikan (%)."""
    if diff_pct > EWS_THRESHOLD_SIAGA:
        return (
            "SIAGA LONJAKAN",
            [
                "Segera koordinasikan operasi pasar dan intervensi pasokan di wilayah terdampak.",
                "Lakukan realokasi stok dari provinsi sentra surplus terdekat.",
                "Tingkatkan frekuensi pengawasan distribusi hulu hingga ritel untuk mencegah penimbunan.",
            ],
        )
    if diff_pct >= EWS_THRESHOLD_WASPADA:
        return (
            "WASPADA",
            [
                "Pantau pergerakan stok gudang daerah dan pasokan dari pedagang grosir secara ketat.",
                "Siapkan skenario distribusi cadangan apabila tren kenaikan berlanjut 3–5 hari ke depan.",
            ],
        )
    return (
        "NORMAL",
        [
            "Lanjutkan pemantauan harga harian rutin; belum diperlukan intervensi pasar khusus.",
        ],
    )


def predict_price(
    provinsi: str,
    level_harga: str,
    komoditas: str,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    target_date: str | None = None,
    model_choice: str = "best",
) -> dict[str, Any]:
    """Melakukan recursive multi-step forecasting (maksimal 30 hari) + evaluasi Early Warning System.

    Parameters
    ----------
    provinsi : str
        Nama provinsi (contoh: 'Jawa Timur', 'DKI Jakarta', 'D.I Yogyakarta').
    level_harga : str
        Salah satu dari: 'Produsen', 'Pedagang Grosir', 'Konsumen'.
    komoditas : str
        Nama komoditas sesuai katalog Bapanas (contoh: 'Cabai Rawit Merah').
    horizon_days : int
        Jumlah hari prediksi ke depan (default 7, maksimal 30).
    target_date : str | None
        Opsional tanggal target 'YYYY-MM-DD' (menghitung horizon otomatis dari tanggal akhir data).
    model_choice : str
        'best' (pemenang CV di registry), 'LightGBM', atau 'XGBoost'.

    Returns
    -------
    dict
        Berisi tabel prediksi harian (`forecast_df`), `baseline_30d`, `max_pred_price`,
        `peak_date`, `diff_rp`, `diff_pct`, `status`, `satuan`, dan `rekomendasi`.
    """
    catalog = _load_catalog()
    registry = _load_registry()

    # 1. Validasi kombinasi (provinsi, level_harga, komoditas) terhadap katalog seri valid
    matches = [
        item
        for item in catalog["valid_series"]
        if item[COL_PROVINSI].lower() == provinsi.strip().lower()
        and item[COL_LEVEL].lower() == level_harga.strip().lower()
        and item[COL_KOMODITAS].lower() == komoditas.strip().lower()
    ]
    if not matches:
        raise ValueError(
            f"Kombinasi ({provinsi!r}, {level_harga!r}, {komoditas!r}) tidak tersedia pada katalog seri valid. "
            "Gunakan `list_valid_series()` untuk memeriksa kombinasi yang lolos audit."
        )

    series_meta = matches[0]
    prov_std = series_meta[COL_PROVINSI]
    level_std = series_meta[COL_LEVEL]
    kom_std = series_meta[COL_KOMODITAS]
    kid = int(series_meta[COL_KOMODITAS_ID])
    satuan = series_meta[COL_SATUAN]

    # 2. Ambil riwayat terbaru seri terkait
    df_hist = _load_history_table()
    sub = (
        df_hist[
            (df_hist[COL_PROVINSI].astype(str) == prov_std)
            & (df_hist[COL_KOMODITAS_ID].astype(int) == kid)
        ]
        .dropna(subset=[COL_HARGA])
        .sort_values(COL_DATE)
    )
    if len(sub) < EWS_BASELINE_WINDOW_DAYS:
        raise ValueError(
            f"Riwayat valid seri ({prov_std}, ID={kid}) hanya {len(sub)} hari; minimal {EWS_BASELINE_WINDOW_DAYS} hari."
        )

    last_obs_date = pd.Timestamp(sub[COL_DATE].max())

    # 3. Validasi horizon (maksimal 30 hari dari tanggal terakhir data)
    if target_date is not None:
        tgt_dt = pd.Timestamp(target_date)
        horizon = int((tgt_dt - last_obs_date).days)
        if horizon <= 0:
            raise ValueError(
                f"target_date ({tgt_dt.date()}) harus setelah tanggal data terakhir ({last_obs_date.date()})."
            )
    else:
        horizon = int(horizon_days)

    if horizon < 1 or horizon > MAX_HORIZON_DAYS:
        raise ValueError(
            f"Horizon prediksi harus antara 1 s/d {MAX_HORIZON_DAYS} hari (diminta: {horizon} hari)."
        )

    # 4. Muat model bundle untuk level_harga
    lvl_reg = registry["levels"][level_std]
    if model_choice.lower() == "lightgbm":
        model_path = lvl_reg["lgbm_model_path"]
    elif model_choice.lower() == "xgboost":
        model_path = lvl_reg["xgb_model_path"]
    else:
        model_path = lvl_reg["selected_model_path"]
    bundle = _load_model_bundle(model_path)

    # 5. Recursive multi-step forecasting
    history_prices = sub[COL_HARGA].tail(35).to_numpy(dtype=np.float64).tolist()
    baseline_30d = float(np.mean(sub[COL_HARGA].tail(EWS_BASELINE_WINDOW_DAYS).to_numpy(dtype=np.float64)))
    last_actual_price = float(history_prices[-1])

    pred_rows = []
    for step in range(1, horizon + 1):
        pred_dt = last_obs_date + pd.Timedelta(days=step)
        feat_row = compute_single_step_features(history_prices, pred_dt, prov_std, kid)
        X_step = pd.DataFrame([feat_row])
        y_hat = float(predict_from_bundle(bundle, X_step)[0])
        history_prices.append(y_hat)

        pred_rows.append(
            {
                "tanggal": pred_dt.strftime("%Y-%m-%d"),
                "horizon_hari": step,
                "prediksi_harga": round(y_hat, 2),
                "perubahan_vs_baseline_rp": round(y_hat - baseline_30d, 2),
                "perubahan_vs_baseline_pct": round(((y_hat - baseline_30d) / baseline_30d) * 100.0, 2),
            }
        )

    forecast_df = pd.DataFrame(pred_rows)

    # 6. Evaluasi Early Warning System (berbasis puncak prediksi vs baseline_30d)
    peak_idx = int(forecast_df["prediksi_harga"].idxmax())
    max_pred_price = float(forecast_df.loc[peak_idx, "prediksi_harga"])
    peak_date = str(forecast_df.loc[peak_idx, "tanggal"])
    avg_pred_price = float(forecast_df["prediksi_harga"].mean())

    diff_rp = max_pred_price - baseline_30d
    diff_pct = (diff_rp / baseline_30d) * 100.0
    status, rekomendasi = _classify_ews(diff_pct)

    return {
        "provinsi": prov_std,
        "level_harga": level_std,
        "komoditas_id": kid,
        "komoditas": kom_std,
        "satuan": satuan,
        "model_used": bundle["model_type"],
        "last_actual_date": last_obs_date.strftime("%Y-%m-%d"),
        "last_actual_price": round(last_actual_price, 2),
        "horizon_days": horizon,
        "baseline_30d": round(baseline_30d, 2),
        "avg_pred_price": round(avg_pred_price, 2),
        "max_pred_price": round(max_pred_price, 2),
        "peak_date": peak_date,
        "diff_rp": round(diff_rp, 2),
        "diff_pct": round(diff_pct, 2),
        "status": status,
        "rekomendasi": rekomendasi,
        "forecast_df": forecast_df,
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="CLI Uji Inferensi Rekursif & Early Warning Bapanas.")
    parser.add_argument("--provinsi", required=True, help="Nama provinsi (contoh: 'Jawa Timur')")
    parser.add_argument("--level", required=True, choices=["Produsen", "Pedagang Grosir", "Konsumen"])
    parser.add_argument("--komoditas", required=True, help="Nama komoditas (contoh: 'Cabai Rawit Merah')")
    parser.add_argument("--horizon", type=int, default=7, help="Horizon hari 1-30 (default: 7)")
    parser.add_argument("--target-date", type=str, default=None, help="Opsional target tanggal YYYY-MM-DD")
    parser.add_argument("--model", type=str, default="best", choices=["best", "LightGBM", "XGBoost"])
    args = parser.parse_args()

    res = predict_price(
        provinsi=args.provinsi,
        level_harga=args.level,
        komoditas=args.komoditas,
        horizon_days=args.horizon,
        target_date=args.target_date,
        model_choice=args.model,
    )
    print(f"=== PREDIKSI & EARLY WARNING SYSTEM ({res['model_used']}) ===")
    print(f"Seri            : {res['provinsi']} | {res['level_harga']} | {res['komoditas']} (ID {res['komoditas_id']})")
    print(f"Data terakhir   : {res['last_actual_date']} = Rp{res['last_actual_price']:,.0f} ({res['satuan']})")
    print(f"Baseline 30 hr  : Rp{res['baseline_30d']:,.0f}")
    print(f"Puncak prediksi : Rp{res['max_pred_price']:,.0f} pada {res['peak_date']} ({res['diff_rp']:+,.0f} Rp / {res['diff_pct']:+.2f}%)")
    print(f"Status EWS      : {res['status']}")
    print("Rekomendasi     :")
    for r in res["rekomendasi"]:
        print(f"  - {r}")
    print("\nTabel Prediksi Harian:")
    print(res["forecast_df"].to_string(index=False))


if __name__ == "__main__":
    _cli()
