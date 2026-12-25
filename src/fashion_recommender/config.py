from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
# Output of the batch job, read by the API: the SQLite file and the demo photos.
SERVING_DIR = PROJECT_ROOT / "data" / "serving"

KAGGLE_COMPETITION = "h-and-m-personalized-fashion-recommendations"
RAW_FILES = ("transactions_train.csv", "articles.csv", "customers.csv")

# The competition asks for 12 recommendations per customer for the 7 days after the data ends.
K = 12
VALIDATION_DAYS = 7
