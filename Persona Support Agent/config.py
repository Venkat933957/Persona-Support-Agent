import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

DATA_DIR = "data"
CHROMA_DB_DIR = "chroma_db"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

TOP_K = 3

CONFIDENCE_THRESHOLD = 0.45

SENSITIVE_KEYWORDS = [
    "billing",
    "refund",
    "charge",
    "duplicate charge",
    "legal",
    "lawsuit",
    "account deletion",
    "close account"
]

MAX_DISSATISFACTION_COUNT = 2