"""Backend FastAPI untuk Sistem Prediksi Harga Pangan & Early Warning System (Bapanas).

Fitur utama:
1. Pemisahan 3 tabel database (PostgreSQL di Railway/Supabase, atau fallback SQLite lokal):
   - `actual_prices`  : 100% harga real harian dari API Bapanas (disimpan maks. 65 hari).
   - `forecast_daily` : output prediksi rekursif H+1..H+7 (untuk grafik & monitoring akurasi).
   - `ews_summary`    : ringkasan status peringatan dini terbaru per seri (untuk dashboard cepat).
2. Job harian otomatis (APScheduler, default pukul 21:00 WIB):
   tarik data 1 hari dari Bapanas -> simpan ke `actual_prices` -> hitung H+1..H+7 seluruh seri aktif
   -> simpan ke `forecast_daily` & `ews_summary`.
3. Endpoint REST API siap pakai untuk web dashboard, filter EWS, detail grafik, dan prediksi kustom.

Jalankan lokal untuk uji coba:
  uvicorn app:app --reload --port 8000
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta
import json
import logging
import os
from threading import Lock
from typing import Any
from zoneinfo import ZoneInfo

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sqlalchemy import (
    Column,
    Date,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    func,
    select,
)
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from scripts.scrape_bapanas_monthly import COMMODITY_CATALOG_54, fetch_single_commodity_day
from src.config import (
    COL_KOMODITAS,
    COL_KOMODITAS_ID,
    COL_LEVEL,
    COL_PROVINSI,
    COL_SATUAN,
    EWS_BASELINE_WINDOW_DAYS,
    MAX_HORIZON_DAYS,
    METADATA_DIR,
    MODEL_REGISTRY_PATH,
    PROJECT_ROOT,
    VALID_SERIES_CATALOG,
)
from src.features import compute_single_step_features
from src.forecaster import _classify_ews
from src.train import predict_from_bundle

# ---------------------------------------------------------------------------
# Konfigurasi Logging & Environment
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("bapanas-api")

WIB = ZoneInfo("Asia/Jakarta")
RETENTION_DAYS = int(os.getenv("ACTUAL_RETENTION_DAYS", "65"))
DEFAULT_FORECAST_HORIZON = int(os.getenv("DAILY_FORECAST_HORIZON", "7"))
DAILY_CRON_HOUR = int(os.getenv("DAILY_CRON_HOUR", "21"))
DAILY_CRON_MINUTE = int(os.getenv("DAILY_CRON_MINUTE", "0"))
ENABLE_SCHEDULER = os.getenv("ENABLE_SCHEDULER", "true").lower() == "true"
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")
DEFAULT_MODEL_CHOICE = os.getenv("DEFAULT_MODEL_CHOICE", "LightGBM")  # hemat RAM di Railway


def _resolve_database_url() -> str:
    raw = os.getenv("DATABASE_URL", "").strip()
    if not raw:
        return "sqlite:///./local_bapanas.db"
    # Railway / Heroku terkadang memakai prefix postgres://
    if raw.startswith("postgres://"):
        return raw.replace("postgres://", "postgresql+psycopg2://", 1)
    if raw.startswith("postgresql://") and "+psycopg2" not in raw:
        return raw.replace("postgresql://", "postgresql+psycopg2://", 1)
    return raw


DATABASE_URL = _resolve_database_url()
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, pool_pre_ping=True, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


# ---------------------------------------------------------------------------
# Definisi 3 Tabel Database (Data Aktual vs Prediksi Harian vs Ringkasan EWS)
# ---------------------------------------------------------------------------
class ActualPrice(Base):
    """Tabel 1: Harga ASLI harian dari API Bapanas (100% data real, tidak boleh dicampur prediksi)."""

    __tablename__ = "actual_prices"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tanggal = Column(Date, nullable=False, index=True)
    provinsi = Column(String(80), nullable=False)
    level_harga = Column(String(32), nullable=False)
    komoditas_id = Column(Integer, nullable=False)
    komoditas = Column(String(120), nullable=False)
    satuan = Column(String(24), nullable=False)
    harga = Column(Float, nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(WIB).replace(tzinfo=None))

    __table_args__ = (
        UniqueConstraint("tanggal", "provinsi", "komoditas_id", name="uq_actual_date_prov_kid"),
        Index("ix_actual_prov_kid_date", "provinsi", "komoditas_id", "tanggal"),
    )


class ForecastDaily(Base):
    """Tabel 2: Prediksi harian H+1..H+7 hasil model (untuk grafik & evaluasi akurasi di masa depan)."""

    __tablename__ = "forecast_daily"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_date = Column(Date, nullable=False, index=True)
    target_date = Column(Date, nullable=False, index=True)
    horizon_hari = Column(Integer, nullable=False)
    provinsi = Column(String(80), nullable=False)
    level_harga = Column(String(32), nullable=False)
    komoditas_id = Column(Integer, nullable=False)
    komoditas = Column(String(120), nullable=False)
    satuan = Column(String(24), nullable=False)
    model_used = Column(String(32), nullable=False)
    prediksi_harga = Column(Float, nullable=False)
    perubahan_vs_baseline_rp = Column(Float, nullable=False)
    perubahan_vs_baseline_pct = Column(Float, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(WIB).replace(tzinfo=None))

    __table_args__ = (
        UniqueConstraint(
            "run_date", "target_date", "provinsi", "komoditas_id", name="uq_forecast_run_tgt_prov_kid"
        ),
        Index("ix_forecast_prov_kid_run", "provinsi", "komoditas_id", "run_date"),
    )


class EwsSummary(Base):
    """Tabel 3: Ringkasan status Early Warning System terbaru per seri (membuat dashboard sangat cepat)."""

    __tablename__ = "ews_summary"

    id = Column(Integer, primary_key=True, autoincrement=True)
    provinsi = Column(String(80), nullable=False)
    level_harga = Column(String(32), nullable=False)
    komoditas_id = Column(Integer, nullable=False)
    komoditas = Column(String(120), nullable=False)
    satuan = Column(String(24), nullable=False)
    model_used = Column(String(32), nullable=False)
    run_date = Column(Date, nullable=False, index=True)
    last_actual_date = Column(Date, nullable=False)
    last_actual_price = Column(Float, nullable=False)
    baseline_30d = Column(Float, nullable=False)
    avg_pred_price = Column(Float, nullable=False)
    max_pred_price = Column(Float, nullable=False)
    peak_date = Column(Date, nullable=False)
    diff_rp = Column(Float, nullable=False)
    diff_pct = Column(Float, nullable=False, index=True)
    status = Column(String(32), nullable=False, index=True)
    rekomendasi_json = Column(Text, nullable=False)
    updated_at = Column(DateTime, default=lambda: datetime.now(WIB).replace(tzinfo=None))

    __table_args__ = (
        UniqueConstraint("provinsi", "komoditas_id", name="uq_ews_prov_kid"),
    )


# ---------------------------------------------------------------------------
# Loader Katalog, Registry, dan Model Bundle (di-cache di memori)
# ---------------------------------------------------------------------------
_CATALOG: dict[str, Any] = {}
_REGISTRY: dict[str, Any] = {}
_MODEL_BUNDLES: dict[tuple[str, str], dict[str, Any]] = {}
_PIPELINE_LOCK = Lock()


def _init_artifacts() -> None:
    global _CATALOG, _REGISTRY
    with open(VALID_SERIES_CATALOG, "r", encoding="utf-8") as f:
        _CATALOG = json.load(f)
    with open(MODEL_REGISTRY_PATH, "r", encoding="utf-8") as f:
        _REGISTRY = json.load(f)


def _get_bundle(level_harga: str, model_choice: str = "best") -> dict[str, Any]:
    lvl_reg = _REGISTRY["levels"].get(level_harga)
    if not lvl_reg:
        raise HTTPException(status_code=400, detail=f"Level harga '{level_harga}' tidak aktif dimodelkan.")

    choice = model_choice.lower()
    if choice == "lightgbm":
        rel_path, key_algo = lvl_reg["lgbm_model_path"], "LightGBM"
    elif choice == "xgboost":
        rel_path, key_algo = lvl_reg["xgb_model_path"], "XGBoost"
    else:
        rel_path = lvl_reg["selected_model_path"]
        key_algo = lvl_reg.get("selected_model", "LightGBM")

    cache_key = (level_harga, key_algo)
    if cache_key not in _MODEL_BUNDLES:
        full_path = PROJECT_ROOT / rel_path
        if not full_path.exists():
            raise HTTPException(status_code=500, detail=f"File model tidak ditemukan: {rel_path}")
        _MODEL_BUNDLES[cache_key] = joblib.load(full_path)
    return _MODEL_BUNDLES[cache_key]


def _seed_actual_prices_if_empty(db: Session) -> int:
    """Mengisi awal tabel `actual_prices` dari `recent_history_60d.parquet` bila DB masih kosong."""
    existing = db.scalar(select(func.count(ActualPrice.id))) or 0
    if existing > 0:
        return 0

    seed_path = METADATA_DIR / "recent_history_60d.parquet"
    if not seed_path.exists():
        logger.warning("File seed %s tidak ditemukan; tabel actual_prices dimulai kosong.", seed_path)
        return 0

    df = pd.read_parquet(seed_path)
    df = df.dropna(subset=["harga"]).copy()
    df = df[df["harga"] > 0]
    df["tanggal"] = pd.to_datetime(df["tanggal"]).dt.date

    now_dt = datetime.now(WIB).replace(tzinfo=None)
    records = [
        {
            "tanggal": r.tanggal,
            "provinsi": str(r.provinsi),
            "level_harga": str(r.level_harga),
            "komoditas_id": int(r.komoditas_id),
            "komoditas": str(r.komoditas),
            "satuan": str(r.satuan),
            "harga": float(r.harga),
            "updated_at": now_dt,
        }
        for r in df.itertuples(index=False)
    ]

    # Insert per batch agar hemat memori di Railway
    chunk_size = 5000
    for i in range(0, len(records), chunk_size):
        db.bulk_insert_mappings(ActualPrice, records[i : i + chunk_size])
    db.commit()
    logger.info("Seed awal selesai: %d baris dimasukkan ke actual_prices.", len(records))
    return len(records)


# ---------------------------------------------------------------------------
# Fungsi Inti: Fetch Data Harian Bapanas & Inferensi Rekursif dari DB
# ---------------------------------------------------------------------------
def fetch_bapanas_for_date(target_dt: date, workers: int = 4) -> list[dict[str, Any]]:
    """Menarik 1 hari data harga asli Bapanas untuk 41 komoditas aktif (Produsen & Konsumen)."""
    active_catalog = [c for c in COMMODITY_CATALOG_54 if c["level_harga_id"] in (1, 3)]
    valid_rows: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(fetch_single_commodity_day, target_dt, meta): meta
            for meta in active_catalog
        }
        for fut in as_completed(futures):
            meta = futures[fut]
            try:
                rows, _ = fut.result()
                for row in rows:
                    harga_val = row.get("harga")
                    if harga_val not in (None, ""):
                        valid_rows.append(
                            {
                                "tanggal": target_dt,
                                "provinsi": str(row["provinsi"]),
                                "level_harga": str(row["level_harga"]),
                                "komoditas_id": int(row["komoditas_id"]),
                                "komoditas": str(row["komoditas"]),
                                "satuan": str(row["satuan"]),
                                "harga": float(harga_val),
                            }
                        )
            except Exception as exc:
                logger.warning(
                    "Gagal menarik komoditas_id=%s (%s) untuk %s: %s",
                    meta["komoditas_id"],
                    meta["komoditas"],
                    target_dt,
                    exc,
                )

    return valid_rows


def _upsert_actual_rows(db: Session, target_dt: date, rows: list[dict[str, Any]]) -> int:
    """Menyimpan data real 1 tanggal ke `actual_prices` dan memangkas data di atas RETENTION_DAYS."""
    if not rows:
        return 0

    now_dt = datetime.now(WIB).replace(tzinfo=None)
    # Hapus data tanggal yang sama terlebih dahulu (aman untuk idempotent re-run)
    db.execute(delete(ActualPrice).where(ActualPrice.tanggal == target_dt))

    payload = [{**r, "updated_at": now_dt} for r in rows]
    db.bulk_insert_mappings(ActualPrice, payload)

    # Jaga ukuran DB tetap ramping (maks. RETENTION_DAYS hari terakhir)
    cutoff_date = target_dt - timedelta(days=RETENTION_DAYS)
    db.execute(delete(ActualPrice).where(ActualPrice.tanggal < cutoff_date))
    db.commit()
    return len(payload)


def _forecast_single_series_from_history(
    series_meta: dict[str, Any],
    sub_df: pd.DataFrame,
    horizon_days: int,
    model_choice: str,
) -> dict[str, Any]:
    """Menjalankan prediksi rekursif 1..30 hari di RAM (tidak menyentuh tabel actual_prices)."""
    sub_clean = sub_df.dropna(subset=["harga"]).sort_values("tanggal")
    if len(sub_clean) < EWS_BASELINE_WINDOW_DAYS:
        raise ValueError(
            f"Riwayat valid ({series_meta[COL_PROVINSI]}, ID={series_meta[COL_KOMODITAS_ID]}) "
            f"hanya {len(sub_clean)} hari (< {EWS_BASELINE_WINDOW_DAYS})."
        )

    prov = series_meta[COL_PROVINSI]
    lvl = series_meta[COL_LEVEL]
    kom = series_meta[COL_KOMODITAS]
    kid = int(series_meta[COL_KOMODITAS_ID])
    satuan = series_meta[COL_SATUAN]

    bundle = _get_bundle(lvl, model_choice)
    last_obs_date = pd.Timestamp(sub_clean["tanggal"].max())

    # List sementara di RAM (35 hari data asli terbaru)
    history_prices = sub_clean["harga"].tail(35).to_numpy(dtype=np.float64).tolist()
    baseline_30d = float(np.mean(sub_clean["harga"].tail(EWS_BASELINE_WINDOW_DAYS).to_numpy(dtype=np.float64)))
    last_actual_price = float(history_prices[-1])

    daily_preds: list[dict[str, Any]] = []
    for step in range(1, horizon_days + 1):
        pred_dt = last_obs_date + pd.Timedelta(days=step)
        feat_row = compute_single_step_features(history_prices, pred_dt, prov, kid)
        y_hat = float(predict_from_bundle(bundle, pd.DataFrame([feat_row]))[0])
        history_prices.append(y_hat)  # hanya di RAM!

        diff_step_rp = y_hat - baseline_30d
        diff_step_pct = (diff_step_rp / baseline_30d) * 100.0
        daily_preds.append(
            {
                "target_date": pred_dt.date(),
                "horizon_hari": step,
                "prediksi_harga": round(y_hat, 2),
                "perubahan_vs_baseline_rp": round(diff_step_rp, 2),
                "perubahan_vs_baseline_pct": round(diff_step_pct, 2),
            }
        )

    peak_item = max(daily_preds, key=lambda x: x["prediksi_harga"])
    avg_pred = float(np.mean([x["prediksi_harga"] for x in daily_preds]))
    diff_rp = float(peak_item["prediksi_harga"]) - baseline_30d
    diff_pct = (diff_rp / baseline_30d) * 100.0
    status, rekomendasi = _classify_ews(diff_pct)

    return {
        "provinsi": prov,
        "level_harga": lvl,
        "komoditas_id": kid,
        "komoditas": kom,
        "satuan": satuan,
        "model_used": bundle["model_type"],
        "last_actual_date": last_obs_date.date(),
        "last_actual_price": round(last_actual_price, 2),
        "baseline_30d": round(baseline_30d, 2),
        "avg_pred_price": round(avg_pred, 2),
        "max_pred_price": round(float(peak_item["prediksi_harga"]), 2),
        "peak_date": peak_item["target_date"],
        "diff_rp": round(diff_rp, 2),
        "diff_pct": round(diff_pct, 2),
        "status": status,
        "rekomendasi": rekomendasi,
        "daily_preds": daily_preds,
    }


def run_daily_pipeline(
    target_dt: date | None = None,
    skip_fetch: bool = False,
    horizon_days: int = DEFAULT_FORECAST_HORIZON,
    model_choice: str = DEFAULT_MODEL_CHOICE,
) -> dict[str, Any]:
    """Pipeline harian penuh: Fetch Bapanas -> Update `actual_prices` -> Hitung H+1..H+7 -> Simpan ke DB."""
    if not _PIPELINE_LOCK.acquire(blocking=False):
        return {"status": "busy", "message": "Pipeline harian sedang berjalan."}

    try:
        run_dt = target_dt or datetime.now(WIB).date()
        started_at = datetime.now(WIB)
        fetched_count = 0

        with SessionLocal() as db:
            if not skip_fetch:
                logger.info("Menarik data Bapanas untuk tanggal %s ...", run_dt)
                new_rows = fetch_bapanas_for_date(run_dt)
                fetched_count = _upsert_actual_rows(db, run_dt, new_rows)
                logger.info("Data aktual tersimpan untuk %s: %d baris valid.", run_dt, fetched_count)

            # Baca seluruh data aktual (maks 65 hari) sekali saja ke memori agar super cepat
            stmt = select(
                ActualPrice.tanggal,
                ActualPrice.provinsi,
                ActualPrice.komoditas_id,
                ActualPrice.harga,
            )
            all_actual = db.execute(stmt).all()
            if not all_actual:
                return {"status": "empty", "message": "Tabel actual_prices masih kosong."}

            df_all = pd.DataFrame(all_actual, columns=["tanggal", "provinsi", "komoditas_id", "harga"])
            grouped = {
                (str(prov), int(kid)): grp
                for (prov, kid), grp in df_all.groupby(["provinsi", "komoditas_id"], sort=False)
            }

            now_dt = datetime.now(WIB).replace(tzinfo=None)
            forecast_mappings: list[dict[str, Any]] = []
            ews_mappings: list[dict[str, Any]] = []
            skipped = 0

            for s_meta in _CATALOG.get("valid_series", []):
                key = (s_meta[COL_PROVINSI], int(s_meta[COL_KOMODITAS_ID]))
                sub_df = grouped.get(key)
                if sub_df is None or len(sub_df) < EWS_BASELINE_WINDOW_DAYS:
                    skipped += 1
                    continue

                res = _forecast_single_series_from_history(
                    series_meta=s_meta,
                    sub_df=sub_df,
                    horizon_days=horizon_days,
                    model_choice=model_choice,
                )

                for dp in res["daily_preds"]:
                    forecast_mappings.append(
                        {
                            "run_date": run_dt,
                            "target_date": dp["target_date"],
                            "horizon_hari": dp["horizon_hari"],
                            "provinsi": res["provinsi"],
                            "level_harga": res["level_harga"],
                            "komoditas_id": res["komoditas_id"],
                            "komoditas": res["komoditas"],
                            "satuan": res["satuan"],
                            "model_used": res["model_used"],
                            "prediksi_harga": dp["prediksi_harga"],
                            "perubahan_vs_baseline_rp": dp["perubahan_vs_baseline_rp"],
                            "perubahan_vs_baseline_pct": dp["perubahan_vs_baseline_pct"],
                            "created_at": now_dt,
                        }
                    )

                ews_mappings.append(
                    {
                        "provinsi": res["provinsi"],
                        "level_harga": res["level_harga"],
                        "komoditas_id": res["komoditas_id"],
                        "komoditas": res["komoditas"],
                        "satuan": res["satuan"],
                        "model_used": res["model_used"],
                        "run_date": run_dt,
                        "last_actual_date": res["last_actual_date"],
                        "last_actual_price": res["last_actual_price"],
                        "baseline_30d": res["baseline_30d"],
                        "avg_pred_price": res["avg_pred_price"],
                        "max_pred_price": res["max_pred_price"],
                        "peak_date": res["peak_date"],
                        "diff_rp": res["diff_rp"],
                        "diff_pct": res["diff_pct"],
                        "status": res["status"],
                        "rekomendasi_json": json.dumps(res["rekomendasi"], ensure_ascii=False),
                        "updated_at": now_dt,
                    }
                )

            # Simpan hasil prediksi harian untuk run_dt ini (idempotent) & perbarui ringkasan EWS
            db.execute(delete(ForecastDaily).where(ForecastDaily.run_date == run_dt))
            db.execute(delete(EwsSummary))

            for i in range(0, len(forecast_mappings), 5000):
                db.bulk_insert_mappings(ForecastDaily, forecast_mappings[i : i + 5000])
            db.bulk_insert_mappings(EwsSummary, ews_mappings)
            db.commit()

        elapsed = (datetime.now(WIB) - started_at).total_seconds()
        summary = {
            "status": "success",
            "run_date": run_dt.isoformat(),
            "fetched_actual_rows": fetched_count,
            "modeled_series": len(ews_mappings),
            "skipped_series": skipped,
            "forecast_rows_saved": len(forecast_mappings),
            "horizon_days": horizon_days,
            "model_choice": model_choice,
            "elapsed_seconds": round(elapsed, 2),
        }
        logger.info("Daily pipeline selesai: %s", summary)
        return summary
    finally:
        _PIPELINE_LOCK.release()


# ---------------------------------------------------------------------------
# Lifespan FastAPI (Init DB, Seed Awal, dan Scheduler Harian)
# ---------------------------------------------------------------------------
scheduler = BackgroundScheduler(timezone=WIB)


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    _init_artifacts()
    with SessionLocal() as db:
        _seed_actual_prices_if_empty(db)

    if ENABLE_SCHEDULER:
        scheduler.add_job(
            run_daily_pipeline,
            trigger="cron",
            hour=DAILY_CRON_HOUR,
            minute=DAILY_CRON_MINUTE,
            id="daily_bapanas_job",
            replace_existing=True,
        )
        scheduler.start()
        logger.info(
            "Scheduler harian aktif pada pukul %02d:%02d WIB.",
            DAILY_CRON_HOUR,
            DAILY_CRON_MINUTE,
        )
    yield
    if scheduler.running:
        scheduler.shutdown(wait=False)


app = FastAPI(
    title="Bapanas Food Price Forecasting & EWS API",
    description="API prediksi harga pangan harian (H+1..H+30) dan sistem peringatan dini berbasis data Bapanas.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _verify_admin_key(x_api_key: str | None = Header(default=None)) -> None:
    if ADMIN_API_KEY and x_api_key != ADMIN_API_KEY:
        raise HTTPException(status_code=401, detail="API Key tidak valid.")


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class CustomPredictRequest(BaseModel):
    provinsi: str = Field(..., examples=["Jawa Timur"])
    level_harga: str = Field(..., examples=["Konsumen"])
    komoditas: str = Field(..., examples=["Cabai Rawit Merah"])
    horizon_days: int = Field(default=7, ge=1, le=MAX_HORIZON_DAYS)
    model_choice: str = Field(default="LightGBM", pattern="^(best|LightGBM|XGBoost)$")


class RunDailyRequest(BaseModel):
    target_date: date | None = Field(default=None, description="Opsional tanggal YYYY-MM-DD (default: hari ini WIB)")
    skip_fetch: bool = Field(default=False, description="Set true jika hanya ingin hitung ulang prediksi dari DB")
    horizon_days: int = Field(default=DEFAULT_FORECAST_HORIZON, ge=1, le=MAX_HORIZON_DAYS)


# ---------------------------------------------------------------------------
# Endpoints API
# ---------------------------------------------------------------------------
@app.get("/")
def health_check(db: Session = Depends(get_db)) -> dict[str, Any]:
    actual_rows = db.scalar(select(func.count(ActualPrice.id))) or 0
    latest_actual = db.scalar(select(func.max(ActualPrice.tanggal)))
    latest_run = db.scalar(select(func.max(EwsSummary.run_date)))

    status_counts = dict(
        db.execute(select(EwsSummary.status, func.count(EwsSummary.id)).group_by(EwsSummary.status)).all()
    )
    return {
        "service": "Bapanas Forecasting & EWS API",
        "database": "postgresql" if "postgresql" in DATABASE_URL else "sqlite",
        "actual_prices_rows": actual_rows,
        "latest_actual_date": latest_actual.isoformat() if latest_actual else None,
        "latest_ews_run_date": latest_run.isoformat() if latest_run else None,
        "ews_counts": status_counts,
        "scheduler_enabled": ENABLE_SCHEDULER,
    }


@app.get("/api/series")
def get_valid_series(
    provinsi: str | None = Query(default=None),
    level_harga: str | None = Query(default=None),
) -> dict[str, Any]:
    items = _CATALOG.get("valid_series", [])
    if provinsi:
        p_low = provinsi.strip().lower()
        items = [x for x in items if x[COL_PROVINSI].lower() == p_low]
    if level_harga:
        l_low = level_harga.strip().lower()
        items = [x for x in items if x[COL_LEVEL].lower() == l_low]
    return {"count": len(items), "items": items}


@app.get("/api/ews")
def list_ews_summary(
    status: str | None = Query(default=None, description="NORMAL, WASPADA, atau SIAGA LONJAKAN"),
    provinsi: str | None = Query(default=None),
    level_harga: str | None = Query(default=None),
    komoditas: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1200),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    stmt = select(EwsSummary)
    if status:
        stmt = stmt.where(func.upper(EwsSummary.status) == status.strip().upper())
    if provinsi:
        stmt = stmt.where(func.lower(EwsSummary.provinsi) == provinsi.strip().lower())
    if level_harga:
        stmt = stmt.where(func.lower(EwsSummary.level_harga) == level_harga.strip().lower())
    if komoditas:
        stmt = stmt.where(func.lower(EwsSummary.komoditas).contains(komoditas.strip().lower()))

    stmt = stmt.order_by(EwsSummary.diff_pct.desc()).limit(limit)
    rows = db.scalars(stmt).all()

    return {
        "count": len(rows),
        "items": [
            {
                "provinsi": r.provinsi,
                "level_harga": r.level_harga,
                "komoditas_id": r.komoditas_id,
                "komoditas": r.komoditas,
                "satuan": r.satuan,
                "model_used": r.model_used,
                "run_date": r.run_date.isoformat(),
                "last_actual_date": r.last_actual_date.isoformat(),
                "last_actual_price": r.last_actual_price,
                "baseline_30d": r.baseline_30d,
                "max_pred_price": r.max_pred_price,
                "peak_date": r.peak_date.isoformat(),
                "diff_rp": r.diff_rp,
                "diff_pct": r.diff_pct,
                "status": r.status,
                "rekomendasi": json.loads(r.rekomendasi_json),
            }
            for r in rows
        ],
    }


@app.get("/api/forecast")
def get_series_forecast(
    provinsi: str = Query(...),
    level_harga: str = Query(...),
    komoditas: str = Query(...),
    history_days: int = Query(default=30, ge=7, le=65),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Mengambil histori aktual + prediksi tersimpan + status EWS untuk 1 seri (untuk grafik web)."""
    matches = [
        x
        for x in _CATALOG.get("valid_series", [])
        if x[COL_PROVINSI].lower() == provinsi.strip().lower()
        and x[COL_LEVEL].lower() == level_harga.strip().lower()
        and x[COL_KOMODITAS].lower() == komoditas.strip().lower()
    ]
    if not matches:
        raise HTTPException(status_code=404, detail="Kombinasi seri tidak ditemukan pada katalog aktif.")

    meta = matches[0]
    prov_std, kid = meta[COL_PROVINSI], int(meta[COL_KOMODITAS_ID])

    # 1. Riwayat harga aktual
    act_rows = db.scalars(
        select(ActualPrice)
        .where(ActualPrice.provinsi == prov_std, ActualPrice.komoditas_id == kid)
        .order_by(ActualPrice.tanggal.desc())
        .limit(history_days)
    ).all()
    act_rows.reverse()

    # 2. Ringkasan EWS terbaru
    ews = db.scalar(
        select(EwsSummary).where(EwsSummary.provinsi == prov_std, EwsSummary.komoditas_id == kid)
    )

    # 3. Prediksi harian terbaru
    fc_rows = []
    if ews:
        fc_rows = db.scalars(
            select(ForecastDaily)
            .where(
                ForecastDaily.provinsi == prov_std,
                ForecastDaily.komoditas_id == kid,
                ForecastDaily.run_date == ews.run_date,
            )
            .order_by(ForecastDaily.horizon_hari.asc())
        ).all()

    return {
        "series": meta,
        "ews": (
            {
                "run_date": ews.run_date.isoformat(),
                "last_actual_date": ews.last_actual_date.isoformat(),
                "last_actual_price": ews.last_actual_price,
                "baseline_30d": ews.baseline_30d,
                "max_pred_price": ews.max_pred_price,
                "peak_date": ews.peak_date.isoformat(),
                "diff_rp": ews.diff_rp,
                "diff_pct": ews.diff_pct,
                "status": ews.status,
                "model_used": ews.model_used,
                "rekomendasi": json.loads(ews.rekomendasi_json),
            }
            if ews
            else None
        ),
        "actual_history": [
            {"tanggal": r.tanggal.isoformat(), "harga": r.harga} for r in act_rows
        ],
        "forecast_daily": [
            {
                "tanggal": r.target_date.isoformat(),
                "horizon_hari": r.horizon_hari,
                "prediksi_harga": r.prediksi_harga,
                "perubahan_vs_baseline_rp": r.perubahan_vs_baseline_rp,
                "perubahan_vs_baseline_pct": r.perubahan_vs_baseline_pct,
            }
            for r in fc_rows
        ],
    }


@app.post("/api/predict/custom")
def predict_custom(req: CustomPredictRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Inferensi on-demand (1-30 hari) langsung dari data aktual terbaru di DB tanpa menyimpan ke tabel."""
    matches = [
        x
        for x in _CATALOG.get("valid_series", [])
        if x[COL_PROVINSI].lower() == req.provinsi.strip().lower()
        and x[COL_LEVEL].lower() == req.level_harga.strip().lower()
        and x[COL_KOMODITAS].lower() == req.komoditas.strip().lower()
    ]
    if not matches:
        raise HTTPException(status_code=404, detail="Kombinasi seri tidak tersedia pada katalog aktif.")

    meta = matches[0]
    rows = db.execute(
        select(ActualPrice.tanggal, ActualPrice.harga)
        .where(
            ActualPrice.provinsi == meta[COL_PROVINSI],
            ActualPrice.komoditas_id == int(meta[COL_KOMODITAS_ID]),
        )
        .order_by(ActualPrice.tanggal.asc())
    ).all()

    if len(rows) < EWS_BASELINE_WINDOW_DAYS:
        raise HTTPException(status_code=422, detail="Riwayat harga aktual belum mencapai 30 hari.")

    sub_df = pd.DataFrame(rows, columns=["tanggal", "harga"])
    res = _forecast_single_series_from_history(
        series_meta=meta,
        sub_df=sub_df,
        horizon_days=req.horizon_days,
        model_choice=req.model_choice,
    )
    res["last_actual_date"] = res["last_actual_date"].isoformat()
    res["peak_date"] = res["peak_date"].isoformat()
    for dp in res["daily_preds"]:
        dp["target_date"] = dp["target_date"].isoformat()
    return res


@app.post("/api/jobs/run-daily", dependencies=[Depends(_verify_admin_key)])
def trigger_daily_job(body: RunDailyRequest = RunDailyRequest()) -> dict[str, Any]:
    """Memicu job harian secara manual (atau dipanggil dari Railway Cron / GitHub Actions)."""
    return run_daily_pipeline(
        target_dt=body.target_date,
        skip_fetch=body.skip_fetch,
        horizon_days=body.horizon_days,
    )
