"""Modul Inferensi Rekursif (7–30 hari) & Logika Peringatan Dini (Early Warning System)."""

from typing import Any
import pandas as pd

from src.config import (
    DEFAULT_HORIZON_DAYS,
    EWS_BASELINE_WINDOW_DAYS,
    EWS_THRESHOLD_SIAGA,
    EWS_THRESHOLD_WASPADA,
    MAX_HORIZON_DAYS,
)


def predict_price(
    province: str,
    commodity: str,
    market_type: str,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    target_date: str | None = None,
) -> pd.DataFrame:
    """Melakukan recursive multi-step forecasting (7–30 hari atau hingga target_date).

    Langkah utama:
    1. Validasi kombinasi (province, commodity, market_type) terhadap metadata valid.
    2. Muat model terlatih untuk komoditas terkait dan riwayat harga terbaru.
    3. Prediksi hari ke-(t+1) secara rekursif, lalu masukkan ke riwayat untuk
       menghitung fitur lag, rolling, dan momentum hari ke-(t+2), dst.
    """
    raise NotImplementedError("Akan diimplementasikan pada tahap Inferensi & EWS.")


def evaluate_early_warning(
    forecast_df: pd.DataFrame,
    history_df: pd.DataFrame,
    baseline_window: int = EWS_BASELINE_WINDOW_DAYS,
) -> dict[str, Any]:
    """Menghitung status Early Warning System terhadap rata-rata 30 hari terakhir:
    - NORMAL: Kenaikan < 5%
    - WASPADA: Kenaikan 5% – 10%
    - SIAGA LONJAKAN: Kenaikan > 10%

    Mengembalikan status, perubahan (Rp & %), tanggal puncak prediksi,
    dan daftar rekomendasi singkat berbasis aturan.
    """
    raise NotImplementedError("Akan diimplementasikan pada tahap Inferensi & EWS.")
