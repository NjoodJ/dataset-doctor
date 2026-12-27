import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(override=True)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "Qwen/Qwen2.5-7B-Instruct")
MOCK_MODE = os.getenv("MOCK_MODE", "false").lower() == "true"

RANDOM_STATE = 42
CV_FOLDS = 5

LABEL_TYPO_MAX_DISTANCE = 2
LABEL_TYPO_MAX_SHARE = 0.05
MISLABEL_MIN_OTHER_PROB = 0.7
MISLABEL_MAX_GIVEN_PROB = 0.15
OUTLIER_MAD_THRESHOLD = 8.0
OUTLIER_IQR_FENCE = 5.0
MIN_MODEL_ACCURACY = 0.8
TARGET_LEAK_MIN_SCORE = 0.98
ID_LIKE_MIN_UNIQUE_RATIO = 0.98
HIGH_MISSING_RATIO = 0.3
IMBALANCE_RATIO = 10.0
