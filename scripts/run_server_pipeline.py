"""Runner 1-perintah untuk menjalankan Tahap 2, 3, 4, & uji Tahap 5 di Server Jupyter (i9 + RTX 2060).

Cara pakai di terminal Server Jupyter (sesudah upload src/, notebooks/, & data/processed/bapanas_merged.parquet):
  python scripts/run_server_pipeline.py
  python scripts/run_server_pipeline.py --with-notebooks   # sekalian eksekusi 3 notebook .ipynb
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.evaluate import run_evaluation_pipeline
from src.features import build_feature_dataset
from src.forecaster import predict_price
from src.preprocessing import run_preprocessing_pipeline
from src.train import detect_xgb_device, train_level_models


def main() -> int:
    parser = argparse.ArgumentParser(description="Jalankan pipeline Bapanas end-to-end di Server Jupyter.")
    parser.add_argument("--with-notebooks", action="store_true", help="Eksekusi juga 01, 02, 03 notebook .ipynb")
    parser.add_argument("--skip-prep", action="store_true", help="Lewati preprocessing & FE jika bapanas_features.parquet sudah ada")
    args = parser.parse_args()

    t0 = time.time()
    print("=== SERVER PIPELINE BAPANAS (TAHAP 2 -> 3 -> 4 -> UJI TAHAP 5) ===")
    print(f"CPU Threads : {os.cpu_count()}")
    print(f"XGB Device  : {detect_xgb_device().upper()}")

    if not config.MERGED_PARQUET.exists():
        print(f"[ERROR] File {config.MERGED_PARQUET} tidak ditemukan! Pastikan sudah di-upload ke data/processed/.")
        return 1

    if not args.skip_prep or not config.FEATURES_PARQUET.exists():
        print("\n[1/4] Menjalankan Preprocessing (src/preprocessing.py)...")
        df_cleaned, anom_df, audit_df = run_preprocessing_pipeline()
        print(f"  Selesai preprocessing -> {len(df_cleaned):,} baris | {int((audit_df['Status']=='KEPT').sum())} seri lolos | {len(anom_df)} anomali")

        print("\n[2/4] Menjalankan Feature Engineering (src/features.py)...")
        df_features = build_feature_dataset(df_cleaned, save_path=config.FEATURES_PARQUET, run_verification=True)
        print(f"  Selesai FE -> {df_features.shape}")
    else:
        print("\n[1-2/4] Melewati Preprocessing & FE (memakai bapanas_features.parquet yang sudah ada).")
        df_features = None

    print("\n[3/4] Menjalankan Training 3 Global Models x 2 Algoritma (src/train.py)...")
    train_level_models(df_features=df_features)

    print("\n[4/4] Menjalankan Evaluasi 1-Step, Multi-Step H+7/H+30, & SHAP (src/evaluate.py)...")
    run_evaluation_pipeline()

    print("\n[Smoke Test Tahap 5] Menguji predict_price() pada 1 contoh seri...")
    demo = predict_price("DKI Jakarta", "Konsumen", "Cabai Rawit Merah", horizon_days=14)
    print(
        f"  Demo OK -> {demo['provinsi']} | {demo['komoditas']} | Status: {demo['status']} | "
        f"Puncak 14hr: Rp{demo['max_pred_price']:,.0f} ({demo['diff_pct']:+.2f}%)"
    )

    if args.with_notebooks:
        print("\n[Bonus] Mengeksekusi 3 notebook .ipynb in-place...")
        for nb in [
            "notebooks/01_data_understanding_eda.ipynb",
            "notebooks/02_data_preparation_fe.ipynb",
            "notebooks/03_modeling_evaluation.ipynb",
        ]:
            print(f"  Menjalankan {nb}...")
            subprocess.run(
                [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=600", nb],
                cwd=PROJECT_ROOT,
                check=True,
            )

    print(f"\n=== SELURUH PIPELINE SERVER SELESAI dalam {(time.time() - t0)/60:.1f} menit ===")
    print("Folder siap di-download kembali ke laptop: artifacts/ dan reports/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
