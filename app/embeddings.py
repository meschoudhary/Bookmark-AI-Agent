"""Embeddings, swappable:
- ollama (default): nomic-embed-text served by Ollama -> no PyTorch / native DLLs in this app.
- local: sentence-transformers (pip install -r requirements-local-embeddings.txt).
Switching provider changes the vector space: delete the data/ folder and re-save (or re-embed) bookmarks."""
from functools import lru_cache

import httpx

from .config import EMBED_MODEL, EMBED_PROVIDER, OLLAMA_EMBED_MODEL, OLLAMA_URL

if EMBED_PROVIDER == "ollama":
    # nomic-embed-text is trained with task prefixes
    DOC_PREFIX, QUERY_PREFIX = "search_document: ", "search_query: "
else:
    DOC_PREFIX = ""
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: " if "bge" in EMBED_MODEL.lower() else ""


@lru_cache(maxsize=1)
def _st_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


def _embed(text: str) -> list[float]:
    if EMBED_PROVIDER == "ollama":
        from .llm import LLMUnavailable
        try:
            r = httpx.post(f"{OLLAMA_URL}/api/embed", json={"model": OLLAMA_EMBED_MODEL, "input": text[:6000]}, timeout=120)
        except httpx.ConnectError as e:
            raise LLMUnavailable(f"Ollama is not running at {OLLAMA_URL}. Start the Ollama app and try again.") from e
        if r.status_code == 404:
            raise LLMUnavailable(f"Embedding model '{OLLAMA_EMBED_MODEL}' not found. Run: ollama pull {OLLAMA_EMBED_MODEL}")
        r.raise_for_status()
        from .vectorstore import normalize
        return normalize([float(x) for x in r.json()["embeddings"][0]])
    return _st_model().encode(text, normalize_embeddings=True).tolist()


def embed_document(text: str) -> list[float]:
    return _embed(DOC_PREFIX + text)


def embed_query(text: str) -> list[float]:
    return _embed(QUERY_PREFIX + text)
