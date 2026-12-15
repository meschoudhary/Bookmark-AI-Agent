"""Ingestion: URL/highlight -> fetch -> summarise/tag/file -> embed -> dedupe -> store."""
import hashlib
import uuid
from datetime import datetime

from . import db, llm, vectorstore as vs
from .config import DUPLICATE_THRESHOLD, MAX_BODY_CHARS
from .embeddings import embed_document
from .fetcher import FetchedPage, canonicalize, fetch_page


def _embed_text(a: dict, highlights: list[str], content: str) -> str:
    parts = [a["title"], a["summary"], "Tags: " + ", ".join(a["tags"]), f"Folder: {a['folder']}"]
    parts += [f"Highlight: {h}" for h in highlights]
    parts.append(content[:1500])
    return "\n".join(p for p in parts if p)


def _meta(b: dict) -> dict:
    return {
        "created_ts": int(datetime.fromisoformat(b["created_at"]).timestamp()),
        "folder": b["folder"],
        "content_type": b["content_type"],
        "unread": 1,
        "broken": 0,
    }


def save(url: str | None = None, highlight: str | None = None) -> dict:
    """Returns {"status": "saved"|"exists"|"duplicate", "bookmark": {...}, "duplicate_of": {...}|None}"""
    highlight = (highlight or "").strip() or None
    if not url and not highlight:
        raise ValueError("Provide a url, a highlight, or both.")

    # 1. exact duplicate by canonical URL -> just attach the highlight
    if url:
        canonical = canonicalize(url)
    else:
        canonical = "note:" + hashlib.sha1(highlight.encode()).hexdigest()[:16]
    existing = db.get_by_canonical(canonical)
    if existing:
        if highlight:
            db.add_highlight(existing["id"], highlight)
        return {"status": "exists", "bookmark": db.get(existing["id"]), "duplicate_of": None}

    # 2. fetch & extract
    if url:
        page = fetch_page(url)
        redirected = canonicalize(page.final_url)
        if redirected != canonical and (hit := db.get_by_canonical(redirected)):
            if highlight:
                db.add_highlight(hit["id"], highlight)
            return {"status": "exists", "bookmark": db.get(hit["id"]), "duplicate_of": None}
    else:
        page = FetchedPage(canonical, canonical, None, None, highlight)
    content = page.text or highlight or ""

    # 3. summarise, tag, choose folder
    analysis = llm.analyze(
        url=page.final_url, title=page.title, text=content, highlight=highlight,
        folders=db.folders(), tags=db.top_tags(40),
    )

    # 4. embed + near-duplicate detection (same article on a different URL / mirror)
    highlights = [highlight] if highlight else []
    vector = embed_document(_embed_text(analysis, highlights, content))
    content_hash = hashlib.sha256(content.encode()).hexdigest() if content else None
    duplicate_of = None
    if content_hash and (same := db.get_by_hash(content_hash)):
        duplicate_of = same["id"]
    else:
        nearest = vs.query(vector, 1, vs.build_where(include_broken=True))
        if nearest and nearest[0][1] >= DUPLICATE_THRESHOLD:
            duplicate_of = nearest[0][0]

    # 5. persist (metadata + FTS + vector, all in SQLite)
    b = {
        "id": uuid.uuid4().hex[:12],
        "url": page.final_url if url else canonical,
        "canonical_url": canonical,
        "title": analysis["title"] or page.title or url,
        "summary": analysis["summary"],
        "tags": analysis["tags"],
        "folder": analysis["folder"],
        "content_type": analysis["content_type"],
        "highlights": highlights,
        "content_hash": content_hash,
        "created_at": db.now_iso(),
        "http_status": page.status,
        "duplicate_of": duplicate_of,
    }
    db.insert(b, body=content[:MAX_BODY_CHARS])
    vs.upsert(b["id"], vector, _meta(b), document=b["summary"])

    return {
        "status": "duplicate" if duplicate_of else "saved",
        "bookmark": db.get(b["id"]),
        "duplicate_of": db.get(duplicate_of) if duplicate_of else None,
        "fetch_error": page.error,
    }


def mark_read(bid: str, read: bool = True) -> None:
    db.set_read(bid, read)
    vs.update_meta(bid, unread=0 if read else 1)


def move(bid: str, folder: str) -> None:
    db.update_fields(bid, folder=folder)
    vs.update_meta(bid, folder=folder)


def delete(bid: str) -> None:
    db.delete(bid)
    vs.delete(bid)
