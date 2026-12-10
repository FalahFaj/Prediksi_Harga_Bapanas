"""Konfigurasi global proyek PIHPS Time Series Forecasting."""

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
# 2. PEMETAAN DATASET MENTAH (HASIL INSPEKSI STEP 0)
# =============================================================================
# Struktur aktual di data/raw/:
#   <market_folder>/Cleaned_After_Imputation/final_komoditas_<market>_<commodity>_2022_2026.csv
# Format file: Wide (kolom Date_Param + kolom nama provinsi)
RAW_DATE_COLUMN = "Date_Param"

MARKET_FOLDER_MAP: dict[str, str] = {
    "produsen": "Produsen",
    "pasar_tradisional": "Pasar Tradisional",
    "pasar_modern": "Pasar Modern",
}

COMMODITY_SLUG_MAP: dict[str, str] = {
    "bawang_merah": "Bawang Merah",
    "bawang_putih": "Bawang Putih",
    "beras": "Beras",
    "cabai_merah": "Cabai Merah",
    "cabai_rawit": "Cabai Rawit",
    "daging_ayam": "Daging Ayam",
    "daging_sapi": "Daging Sapi",
    "gula_pasir": "Gula Pasir",
    "minyak_goreng": "Minyak Goreng",
    "telur_ayam": "Telur Ayam",
}

# Nama kolom standar (long format)
COL_DATE = "Date"
COL_PROVINCE = "ProvinceName"
COL_COMMODITY = "CommodityName"
COL_MARKET = "MarketType"
COL_PRICE = "Price"

GROUP_COLS = [COL_PROVINCE, COL_COMMODITY, COL_MARKET]

# =============================================================================
# 3. PARAMETER PREPROCESSING & ANTI-LEAKAGE
# =============================================================================
MAX_MISSING_RATE = 0.40          # Seri dengan missing rate > 40% dikeluarkan
RECENT_ACTIVE_DAYS = 30          # Seri wajib punya observasi aktif di 30 hari terakhir
INTERPOLATE_LIMIT_DAYS = 7       # Batas interpolasi linear berbasis waktu
MIN_VALID_PRICE = 1.0            # Harga <= 0 dianggap anomali -> NaN

# Batas kewajaran domain harga per komoditas (Rp/kg atau Rp/liter)
# Digunakan untuk mendeteksi salah ketik digit (misal hilang nol / harga karung 5kg)
# tanpa mengintip statistik Test Set (bebas data leakage).
COMMODITY_PRICE_BOUNDS: dict[str, tuple[float, float]] = {
    "Bawang Merah": (4_000.0, 180_000.0),
    "Bawang Putih": (5_000.0, 150_000.0),
    "Beras": (4_000.0, 45_000.0),
    "Cabai Merah": (3_000.0, 250_000.0),
    "Cabai Rawit": (3_000.0, 300_000.0),
    "Daging Ayam": (10_000.0, 120_000.0),
    "Daging Sapi": (40_000.0, 300_000.0),
    "Gula Pasir": (6_000.0, 60_000.0),
    "Minyak Goreng": (7_000.0, 60_000.0),
    "Telur Ayam": (10_000.0, 80_000.0),
}

# =============================================================================
# 4. PARAMETER FEATURE ENGINEERING (100% REKURSIF)
# =============================================================================
LAG_DAYS = [1, 2, 3, 7, 14, 21, 30]
ROLLING_MEAN_WINDOWS = [7, 14, 30]
ROLLING_STD_WINDOWS = [7, 30]
ROLLING_MINMAX_WINDOWS = [7]

CATEGORICAL_COLS = [COL_PROVINCE, COL_MARKET]

NUMERIC_FEATURE_COLS = [
    # Lag features
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "lag_21", "lag_30",
    # Rolling window statistics (dihitung setelah shift(1))
    "rolling_mean_7", "rolling_mean_14", "rolling_mean_30",
    "rolling_std_7", "rolling_std_30",
    "rolling_min_7", "rolling_max_7",
    # Momentum / perubahan harga
    "pct_change_1", "pct_change_7",
    # Fitur kalender & siklikal
    "day_of_week", "day_of_month", "month", "quarter", "week_of_year", "is_weekend",
    "sin_month", "cos_month", "sin_dow", "cos_dow",
]

FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_FEATURE_COLS

# =============================================================================
# 5. PARAMETER SPLITTING & MODELING
# =============================================================================
TEST_HORIZON_MONTHS = 3          # ~3 bulan terakhir sebagai Test Set kronologis
N_TIME_SERIES_SPLITS = 5         # Jumlah fold TimeSeriesSplit untuk validasi
RANDOM_STATE = 42

# =============================================================================
# 6. PARAMETER INFERENSI & EARLY WARNING SYSTEM (EWS)
# =============================================================================
DEFAULT_HORIZON_DAYS = 7
MAX_HORIZON_DAYS = 30
EWS_BASELINE_WINDOW_DAYS = 30

# Threshold kenaikan (%) terhadap rata-rata historis 30 hari terakhir
EWS_THRESHOLD_WASPADA = 5.0      # 5% <= kenaikan <= 10%
EWS_THRESHOLD_SIAGA = 10.0       # kenaikan > 10%

# =============================================================================
# 7. OUTPUT FILE PATHS
# =============================================================================
MERGED_RAW_PARQUET = PROCESSED_DATA_DIR / "pihps_merged_long.parquet"
CLEANED_PARQUET = PROCESSED_DATA_DIR / "pihps_cleaned.parquet"
FEATURES_PARQUET = PROCESSED_DATA_DIR / "pihps_features.parquet"
VALID_SERIES_METADATA = METADATA_DIR / "valid_series_metadata.json"

FIGURE_DPI = 300
