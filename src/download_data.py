from pathlib import Path
import shutil

import kagglehub


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DATA_PATH = RAW_DIR / "students_performance.csv"
KAGGLE_DATASET = "spscientist/students-performance-in-exams"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    dataset_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    csv_files = list(dataset_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV file found in downloaded dataset: {dataset_dir}")

    source_csv = csv_files[0]
    shutil.copy2(source_csv, RAW_DATA_PATH)

    print(f"Downloaded dataset: {KAGGLE_DATASET}")
    print(f"Saved to: {RAW_DATA_PATH}")


if __name__ == "__main__":
    main()
