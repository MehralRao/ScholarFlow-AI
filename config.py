import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY", "")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
VECTOR_DIR = DATA_DIR / "vectors"
REPORTS_DIR = BASE_DIR / "reports"

for folder in [DATA_DIR, PDF_DIR, VECTOR_DIR, REPORTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

REQUEST_TIMEOUT = 30
MAX_SEARCH_RESULTS = 10