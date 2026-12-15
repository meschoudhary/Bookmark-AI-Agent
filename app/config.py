import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
SQLITE_PATH = DATA_DIR / "bookmarks.db"

# LLM: "ollama" (local, free) or "anthropic" (needs ANTHROPIC_API_KEY)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")

# Embeddings: "ollama" (no PyTorch needed) or "local" (sentence-transformers)
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "ollama").lower()
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

DUPLICATE_THRESHOLD = float(os.getenv("DUPLICATE_THRESHOLD", "0.95"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.45"))
RESURFACE_MIN_SIMILARITY = float(os.getenv("RESURFACE_MIN_SIMILARITY", "0.60"))
LINK_CHECK_INTERVAL_HOURS = float(os.getenv("LINK_CHECK_INTERVAL_HOURS", "24"))

MAX_CONTENT_CHARS = 12_000 if LLM_PROVIDER == "anthropic" else 6_000  # page text sent to the LLM
MAX_BODY_CHARS = 50_000     # stored for keyword search
