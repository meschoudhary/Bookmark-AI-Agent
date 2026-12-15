"""Vector store in SQLite (no ChromaDB, no compiled extensions beyond Python's own sqlite3).

Vectors are stored as float32 blobs next to a few filter columns and kept in an in-memory cache.
Search is exact (brute-force cosine), which is fast enough for a personal library
(~10k bookmarks ≈ tens of ms with numpy, a few hundred ms in pure Python).
numpy is used automatically if it can be imported, otherwise pure Python.
"""
import sqlite3
import threading
from array import array

from .config import SQLITE_PATH

try:  # optional speed-up; may be blocked by Windows Application Control
    import numpy as np
except Exception:  # noqa: BLE001
    np = None

_SCHEMA = """CREATE TABLE IF NOT EXISTS vectors (
    id TEXT PRIMARY KEY, vec BLOB NOT NULL, created_ts INTEGER NOT NULL,
    folder TEXT, content_type TEXT, unread INTEGER NOT NULL DEFAULT 1, broken INTEGER NOT NULL DEFAULT 0)"""
_META = ("created_ts", "folder", "content_type", "unread", "broken")
_lock = threading.Lock()
_cache: dict[str, dict] | None = None  # id -> {"vec": list[float], **meta}


def _conn():
    c = sqlite3.connect(SQLITE_PATH)
    c.execute(_SCHEMA)
    return c


def _load() -> dict[str, dict]:
    global _cache
    if _cache is None:
        with _lock:
            if _cache is None:
                c = _conn()
                rows = c.execute(f"SELECT id, vec, {', '.join(_META)} FROM vectors").fetchall()
                c.close()
                _cache = {r[0]: {"vec": array("f", r[1]).tolist(), **dict(zip(_META, r[2:]))} for r in rows}
    return _cache


def upsert(bid: str, vector: list[float], meta: dict, document: str = "") -> None:
    m = {k: meta.get(k) for k in _META}
    m["unread"] = int(m["unread"] if m["unread"] is not None else 1)
    m["broken"] = int(m["broken"] or 0)
    c = _conn()
    with c:
        c.execute(f"INSERT OR REPLACE INTO vectors (id, vec, {', '.join(_META)}) VALUES (?, ?, ?, ?, ?, ?, ?)",
                  (bid, array("f", vector).tobytes(), *(m[k] for k in _META)))
    c.close()
    _load()[bid] = {"vec": list(vector), **m}


def delete(bid: str) -> None:
    c = _conn()
    with c:
        c.execute("DELETE FROM vectors WHERE id=?", (bid,))
    c.close()
    _load().pop(bid, None)


def update_meta(bid: str, **changes) -> None:
    changes = {k: v for k, v in changes.items() if k in _META}
    if not changes or bid not in _load():
        return
    c = _conn()
    with c:
        c.execute(f"UPDATE vectors SET {', '.join(f'{k}=?' for k in changes)} WHERE id=?", (*changes.values(), bid))
    c.close()
    _load()[bid].update(changes)


def build_where(date_from_ts: int | None = None, date_to_ts: int | None = None,
                unread_only: bool = False, include_broken: bool = False) -> dict:
    return {"from": date_from_ts, "to": date_to_ts, "unread_only": unread_only, "include_broken": include_broken}


def _passes(m: dict, w: dict) -> bool:
    if not w.get("include_broken") and m["broken"]:
        return False
    if w.get("unread_only") and not m["unread"]:
        return False
    if w.get("from") and m["created_ts"] < w["from"]:
        return False
    if w.get("to") and m["created_ts"] >= w["to"]:
        return False
    return True


def query(vector: list[float], n: int, where: dict | None = None) -> list[tuple[str, float]]:
    """Return [(id, cosine_similarity)] best first. Vectors are stored L2-normalised."""
    where = where or build_where()
    items = [(i, m["vec"]) for i, m in _load().items() if _passes(m, where)]
    if not items:
        return []
    if np is not None:
        sims = np.asarray([v for _, v in items], dtype=np.float32) @ np.asarray(vector, dtype=np.float32)
        scored = list(zip((i for i, _ in items), sims.tolist()))
    else:
        scored = [(i, sum(a * b for a, b in zip(v, vector))) for i, v in items]
    scored.sort(key=lambda t: t[1], reverse=True)
    return scored[:n]


def get_embeddings(ids: list[str]) -> list[list[float]]:
    cache = _load()
    return [cache[i]["vec"] for i in ids if i in cache]


def normalize(v: list[float]) -> list[float]:
    norm = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / norm for x in v]


def centroid(vectors: list[list[float]]) -> list[float]:
    return normalize([sum(col) / len(vectors) for col in zip(*vectors)])
