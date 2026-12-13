"""Konfigurasi global proyek Bapanas Time Series Forecasting (3 Global Model per level_harga)."""

from pathlib import Path

# =============================================================================
# 1. PATH DIREKTORI
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METADATA_DIR = ARTIFACTS_DIR / "metadata"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

# =============================================================================
# 2. SKEMA KOLOM BAPANAS (8 KOLOM — LONG FORMAT)
# =============================================================================
COL_DATE = "tanggal"
COL_LEVEL_ID = "level_harga_id"
COL_LEVEL = "level_harga"
COL_KOMODITAS_ID = "komoditas_id"
COL_KOMODITAS = "komoditas"
COL_SATUAN = "satuan"
COL_PROVINSI = "provinsi"
COL_HARGA = "harga"

RAW_REQUIRED_COLS = [
    COL_DATE,
    COL_LEVEL_ID,
    COL_LEVEL,
    COL_KOMODITAS_ID,
    COL_KOMODITAS,
    COL_SATUAN,
    COL_PROVINSI,
    COL_HARGA,
]

# Kunci unik seri waktu (terverifikasi 1-ke-1: komoditas_id unik per level_harga_id)
GROUP_COLS = [COL_PROVINSI, COL_KOMODITAS_ID]
DEDUP_COLS = [COL_DATE, COL_LEVEL_ID, COL_KOMODITAS_ID, COL_PROVINSI]

LEVEL_ID_TO_NAME: dict[int, str] = {
    1: "Produsen",
    2: "Pedagang Grosir",
    3: "Konsumen",
}

LEVEL_ORDER = ["Produsen", "Pedagang Grosir", "Konsumen"]

LEVEL_NAME_TO_SLUG: dict[str, str] = {
    "Produsen": "produsen",
    "Pedagang Grosir": "pedagang_grosir",
    "Konsumen": "konsumen",
}

# 4 Komoditas lengkap di ketiga level harga (Hulu - Tengah - Hilir)
SUPPLY_CHAIN_COMMODITIES = [
    "Bawang Merah",
    "Cabai Merah Keriting",
    "Cabai Rawit Merah",
    "Telur Ayam Ras",
]

# 4 Provinsi Daerah Otonomi Baru (DOB) Papua
DOB_PAPUA_PROVINCES = [
    "Papua Barat Daya",
    "Papua Pegunungan",
    "Papua Selatan",
    "Papua Tengah",
]

# Pemetaan 38 Provinsi ke 3 Zona Wilayah Indonesia (ejaan sesuai API Bapanas)
REGION_MAP_38: dict[str, str] = {
    # Indonesia Barat (WIB) - 18 Provinsi
    "Aceh": "Indonesia Barat",
    "Sumatera Utara": "Indonesia Barat",
    "Sumatera Barat": "Indonesia Barat",
    "Riau": "Indonesia Barat",
    "Kepulauan Riau": "Indonesia Barat",
    "Jambi": "Indonesia Barat",
    "Sumatera Selatan": "Indonesia Barat",
    "Kepulauan Bangka Belitung": "Indonesia Barat",
    "Bengkulu": "Indonesia Barat",
    "Lampung": "Indonesia Barat",
    "DKI Jakarta": "Indonesia Barat",
    "Banten": "Indonesia Barat",
    "Jawa Barat": "Indonesia Barat",
    "Jawa Tengah": "Indonesia Barat",
    "D.I Yogyakarta": "Indonesia Barat",
    "Jawa Timur": "Indonesia Barat",
    "Kalimantan Barat": "Indonesia Barat",
    "Kalimantan Tengah": "Indonesia Barat",
    # Indonesia Tengah (WITA) - 12 Provinsi
    "Bali": "Indonesia Tengah",
    "Nusa Tenggara Barat": "Indonesia Tengah",
    "Nusa Tenggara Timur": "Indonesia Tengah",
    "Kalimantan Selatan": "Indonesia Tengah",
    "Kalimantan Timur": "Indonesia Tengah",
    "Kalimantan Utara": "Indonesia Tengah",
    "Sulawesi Utara": "Indonesia Tengah",
    "Gorontalo": "Indonesia Tengah",
    "Sulawesi Tengah": "Indonesia Tengah",
    "Sulawesi Barat": "Indonesia Tengah",
    "Sulawesi Selatan": "Indonesia Tengah",
    "Sulawesi Tenggara": "Indonesia Tengah",
    # Indonesia Timur (WIT) - 8 Provinsi (termasuk 4 DOB Papua)
    "Maluku": "Indonesia Timur",
    "Maluku Utara": "Indonesia Timur",
    "Papua": "Indonesia Timur",
    "Papua Barat": "Indonesia Timur",
    "Papua Barat Daya": "Indonesia Timur",
    "Papua Pegunungan": "Indonesia Timur",
    "Papua Selatan": "Indonesia Timur",
    "Papua Tengah": "Indonesia Timur",
}

# =============================================================================
# 3. PARAMETER PREPROCESSING & ANTI-LEAKAGE (KHUSUS BAPANAS)
# =============================================================================
MIN_ACTIVE_DAYS = 180            # Panjang riwayat aktif minimum (hari) sejak first_valid_date
MAX_MISSING_RATE = 0.40          # Maksimum proporsi missing pada rentang aktif (<= 40%)
RECENT_ACTIVE_DAYS = 30          # Seri wajib aktif dalam 30 hari terakhir
INTERPOLATE_LIMIT_DAYS = 7       # Batas interpolasi linear berbasis waktu
FFILL_LIMIT_DAYS = 7             # Batas forward fill lanjutan setelah interpolasi
MIN_VALID_PRICE = 500.0          # Harga <= 500 Rp dianggap salah ketik / tidak valid -> NaN

# Parameter deteksi outlier ekstrem per seri (dihitung HANYA pada Train Set -> anti-leakage)
OUTLIER_IQR_MULTIPLIER = 4.5     # Jauh lebih longgar dari 1.5 agar lonjakan cabai asli tidak terbuang
OUTLIER_MIN_RATIO_MEDIAN = 0.20  # Harga < 20% median seri dianggap salah ketik (hilang nol)
OUTLIER_MAX_RATIO_MEDIAN = 4.50  # Harga > 450% median seri dianggap salah ketik (tambah nol / karung)

# =============================================================================
# 4. PARAMETER FEATURE ENGINEERING (100% REKURSIF & SCALE-INVARIANT)
# =============================================================================
LAG_DAYS = [1, 2, 3, 7, 14, 21, 30]
ROLLING_MEAN_WINDOWS = [7, 14, 30]
ROLLING_STD_WINDOWS = [7, 30]
ROLLING_MINMAX_WINDOWS = [7]

CATEGORICAL_COLS = [COL_PROVINSI, COL_KOMODITAS_ID]

NUMERIC_FEATURE_COLS = [
    # Lag features (pada skala log1p(harga) agar proporsional lintas 54 komoditas)
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "lag_21", "lag_30",
    # Rolling window statistics (dihitung setelah shift(1) pada skala log1p(harga))
    "rolling_mean_7", "rolling_mean_14", "rolling_mean_30",
    "rolling_std_7", "rolling_std_30",
    "rolling_min_7", "rolling_max_7",
    # Momentum & rasio (bebas skala Rupiah)
    "pct_change_1", "pct_change_7", "ratio_lag1_mean30",
    # Fitur kalender & siklikal
    "day_of_week", "day_of_month", "month", "quarter", "week_of_year", "is_weekend",
    "sin_month", "cos_month", "sin_dow", "cos_dow",
]

FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_FEATURE_COLS  # Total 29 fitur

# =============================================================================
# 5. PARAMETER SPLITTING & MODELING
# =============================================================================
TEST_HORIZON_DAYS = 90           # 90 hari terakhir (~3 bulan) sebagai Test Set kronologis
N_TIME_SERIES_SPLITS = 3         # Expanding-window TimeSeriesSplit berbasis tanggal unik
RANDOM_STATE = 42

# =============================================================================
# 6. PARAMETER INFERENSI & EARLY WARNING SYSTEM (EWS)
# =============================================================================
DEFAULT_HORIZON_DAYS = 7
MAX_HORIZON_DAYS = 30
EWS_BASELINE_WINDOW_DAYS = 30

# Threshold kenaikan (%) harga puncak prediksi terhadap rata-rata aktual 30 hari terakhir
EWS_THRESHOLD_WASPADA = 5.0      # 5% <= kenaikan <= 10%
EWS_THRESHOLD_SIAGA = 10.0       # kenaikan > 10%

# =============================================================================
# 7. OUTPUT FILE PATHS
# =============================================================================
MERGED_PARQUET = PROCESSED_DATA_DIR / "bapanas_merged.parquet"
CLEANED_PARQUET = PROCESSED_DATA_DIR / "bapanas_cleaned.parquet"
FEATURES_PARQUET = PROCESSED_DATA_DIR / "bapanas_features.parquet"
TEST_PREDS_1STEP_PARQUET = PROCESSED_DATA_DIR / "bapanas_test_predictions_1step.parquet"
TEST_PREDS_MULTISTEP_PARQUET = PROCESSED_DATA_DIR / "bapanas_test_predictions_multistep.parquet"

VALID_SERIES_CATALOG = METADATA_DIR / "valid_series_catalog.json"
MODEL_REGISTRY_PATH = METADATA_DIR / "model_registry.json"

FIGURE_DPI = 300
