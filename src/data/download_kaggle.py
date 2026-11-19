"""Download the raw Kaggle flight price files into data/raw/.

Run from the repo root:
    python -m src.data.download_kaggle

Uses kagglehub, which downloads public datasets without a Kaggle account.
"""

import shutil
from pathlib import Path

import kagglehub

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DATASET = "shubhambathwal/flight-price-prediction"


def main() -> None:
    src = Path(kagglehub.dataset_download(DATASET))
    RAW.mkdir(parents=True, exist_ok=True)
    for f in ["economy.csv", "business.csv", "Clean_Dataset.csv"]:
        shutil.copy2(src / f, RAW / f)
        print(f"copied {f} -> {RAW / f}")


if __name__ == "__main__":
    main()
