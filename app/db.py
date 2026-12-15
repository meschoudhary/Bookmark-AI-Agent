"""SQLite = source of truth for bookmark metadata + FTS5 keyword index."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from .config import SQLITE_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS bookmarks (
    id              TEXT PRIMARY KEY,
    url             TEXT NOT NULL,
    canonical_url   TEXT NOT NULL UNIQUE,
    title           TEXT,
    summary         TEXT,
    tags            TEXT NOT NULL DEFAULT '[]',
    folder          TEXT NOT NULL DEFAULT 'Inbox',
    content_type    TEXT,
    highlights      TEXT NOT NULL DEFAULT '[]',
    content_hash    TEXT,
    created_at      TEXT NOT NULL,
    read_at         TEXT,
    http_status     INTEGER,
    is_broken       INTEGER NOT NULL DEFAULT 0,
    last_checked_at TEXT,
    duplicate_of    TEXT
);
CREATE INDEX IF NOT EXISTS idx_bm_created ON bookmarks(created_at);
CREATE INDEX IF NOT EXISTS idx_bm_folder  ON bookmarks(folder);
CREATE INDEX IF NOT EXISTS idx_bm_hash    ON bookmarks(content_hash);
CREATE VIRTUAL TABLE IF NOT EXISTS bookmarks_fts
    USING fts5(id UNINDEXED, title, summary, tags, body);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def conn():
    c = sqlite3.connect(SQLITE_PATH)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init() -> None:
    with conn() as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)


def _row(r: sqlite3.Row | None) -> dict | None:
    if r is None:
        return None
    d = dict(r)
    d["tags"] = json.loads(d["tags"] or "[]")
    d["highlights"] = json.loads(d["highlights"] or "[]")
    d["unread"] = d["read_at"] is None
    d["is_broken"] = bool(d["is_broken"])
    return d


# ---------- writes ----------
def insert(b: dict, body: str) -> None:
    with conn() as c:
        c.execute(
            """INSERT INTO bookmarks (id, url, canonical_url, title, summary, tags, folder,
                   content_type, highlights, content_hash, created_at, http_status, duplicate_of)
               VALUES (:id, :url, :canonical_url, :title, :summary, :tags, :folder,
                   :content_type, :highlights, :content_hash, :created_at, :http_status, :duplicate_of)""",
            {**b, "tags": json.dumps(b["tags"]), "highlights": json.dumps(b.get("highlights", []))},
        )
        c.execute(
            "INSERT INTO bookmarks_fts (id, title, summary, tags, body) VALUES (?, ?, ?, ?, ?)",
            (b["id"], b["title"] or "", b["summary"] or "", " ".join(b["tags"]), body),
        )


def add_highlight(bid: str, text: str) -> None:
    b = get(bid)
    if b and text not in b["highlights"]:
        with conn() as c:
            c.execute("UPDATE bookmarks SET highlights=? WHERE id=?",
                      (json.dumps(b["highlights"] + [text]), bid))


def set_read(bid: str, read: bool = True) -> None:
    with conn() as c:
        c.execute("UPDATE bookmarks SET read_at=? WHERE id=?", (now_iso() if read else None, bid))


def set_link_status(bid: str, status: int | None, broken: bool) -> None:
    with conn() as c:
        c.execute("UPDATE bookmarks SET http_status=?, is_broken=?, last_checked_at=? WHERE id=?",
                  (status, int(broken), now_iso(), bid))


def update_fields(bid: str, **fields) -> None:
    allowed = {"title", "folder", "tags", "duplicate_of"}
    fields = {k: (json.dumps(v) if k == "tags" else v) for k, v in fields.items() if k in allowed}
    if not fields:
        return
    sets = ", ".join(f"{k}=?" for k in fields)
    with conn() as c:
        c.execute(f"UPDATE bookmarks SET {sets} WHERE id=?", (*fields.values(), bid))


def delete(bid: str) -> None:
    with conn() as c:
        c.execute("DELETE FROM bookmarks WHERE id=?", (bid,))
        c.execute("DELETE FROM bookmarks_fts WHERE id=?", (bid,))


# ---------- reads ----------
def get(bid: str) -> dict | None:
    with conn() as c:
        return _row(c.execute("SELECT * FROM bookmarks WHERE id=?", (bid,)).fetchone())


def get_by_canonical(cu: str) -> dict | None:
    with conn() as c:
        return _row(c.execute("SELECT * FROM bookmarks WHERE canonical_url=?", (cu,)).fetchone())


def get_by_hash(h: str) -> dict | None:
    with conn() as c:
        return _row(c.execute("SELECT * FROM bookmarks WHERE content_hash=? LIMIT 1", (h,)).fetchone())


def _where(f: dict) -> tuple[list[str], list]:
    """Filters: date_from / date_to (YYYY-MM-DD, inclusive), folder (prefix), unread_only, include_broken."""
    clauses, params = [], []
    if f.get("date_from"):
        clauses.append("created_at >= ?"); params.append(f["date_from"])
    if f.get("date_to"):
        nxt = (datetime.fromisoformat(f["date_to"][:10]) + timedelta(days=1)).date().isoformat()
        clauses.append("created_at < ?"); params.append(nxt)
    if f.get("folder"):
        clauses.append("(folder = ? COLLATE NOCASE OR folder LIKE ?)")
        params += [f["folder"], f["folder"] + "/%"]
    if f.get("unread_only"):
        clauses.append("read_at IS NULL")
    if not f.get("include_broken"):
        clauses.append("is_broken = 0")
    return clauses, params


def fetch(ids: list[str], filters: dict | None = None) -> dict[str, dict]:
    """Rows for the given ids that pass the filters, keyed by id."""
    if not ids:
        return {}
    clauses, params = _where(filters or {})
    clauses.insert(0, f"id IN ({','.join('?' * len(ids))})")
    with conn() as c:
        rows = c.execute(f"SELECT * FROM bookmarks WHERE {' AND '.join(clauses)}", [*ids, *params]).fetchall()
    return {r["id"]: _row(r) for r in rows}


def list_rows(filters: dict | None = None, limit: int = 50) -> list[dict]:
    clauses, params = _where(filters or {})
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with conn() as c:
        rows = c.execute(f"SELECT * FROM bookmarks {where} ORDER BY created_at DESC LIMIT ?",
                         [*params, limit]).fetchall()
    return [_row(r) for r in rows]


def recent_ids(days: int = 3, limit: int = 5) -> list[str]:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with conn() as c:
        rows = c.execute("SELECT id FROM bookmarks WHERE created_at >= ? ORDER BY created_at DESC LIMIT ?",
                         (since, limit)).fetchall()
    return [r["id"] for r in rows]


def folders() -> list[tuple[str, int]]:
    with conn() as c:
        rows = c.execute("SELECT folder, COUNT(*) n FROM bookmarks GROUP BY folder ORDER BY folder").fetchall()
    return [(r["folder"], r["n"]) for r in rows]


def top_tags(n: int = 40) -> list[str]:
    with conn() as c:
        rows = c.execute("""SELECT value, COUNT(*) n FROM bookmarks, json_each(bookmarks.tags)
                            GROUP BY value ORDER BY n DESC LIMIT ?""", (n,)).fetchall()
    return [r["value"] for r in rows]


def fts_search(query: str, limit: int = 60) -> list[str]:
    terms = [t for t in "".join(ch if ch.isalnum() else " " for ch in query).split() if len(t) > 1]
    if not terms:
        return []
    match = " OR ".join(f'"{t}"*' for t in terms)
    with conn() as c:
        rows = c.execute("SELECT id FROM bookmarks_fts WHERE bookmarks_fts MATCH ? ORDER BY bm25(bookmarks_fts) LIMIT ?",
                         (match, limit)).fetchall()
    return [r["id"] for r in rows]


def due_for_check(hours: float, limit: int = 500) -> list[dict]:
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    with conn() as c:
        rows = c.execute("""SELECT * FROM bookmarks WHERE url NOT LIKE 'note:%'
                            AND (last_checked_at IS NULL OR last_checked_at < ?) LIMIT ?""",
                         (cutoff, limit)).fetchall()
    return [_row(r) for r in rows]


def broken() -> list[dict]:
    with conn() as c:
        return [_row(r) for r in c.execute("SELECT * FROM bookmarks WHERE is_broken=1").fetchall()]


def all_ids() -> list[str]:
    with conn() as c:
        return [r["id"] for r in c.execute("SELECT id FROM bookmarks").fetchall()]
