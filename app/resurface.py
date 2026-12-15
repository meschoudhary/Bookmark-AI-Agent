"""Smart resurfacing + library health (duplicates, broken links)."""
import asyncio

import httpx

from . import db, vectorstore as vs
from .config import DUPLICATE_THRESHOLD, LINK_CHECK_INTERVAL_HOURS, RESURFACE_MIN_SIMILARITY
from .embeddings import embed_document
from .fetcher import HEADERS, TIMEOUT, canonicalize, check_link, fetch_page


def related_unread(url: str | None = None, title: str | None = None, text: str | None = None,
                   k: int = 5) -> list[dict]:
    """Unread bookmarks related to what you're looking at now.
    Context = the given page/text, or (if none) the centroid of what you saved in the last 3 days."""
    exclude: set[str] = set()
    if url:
        if hit := db.get_by_canonical(canonicalize(url)):
            exclude.add(hit["id"])
        if not text:
            page = fetch_page(url)
            title, text = title or page.title, page.text
    if title or text:
        vector = embed_document(f"{title or ''}\n{(text or '')[:4000]}")
    else:
        recent = db.recent_ids(days=3, limit=5)
        embs = vs.get_embeddings(recent)
        if not embs:
            return []
        vector = vs.centroid(embs)
        exclude |= set(recent)

    hits = vs.query(vector, k + len(exclude) + 10, vs.build_where(unread_only=True))
    hits = [(i, s) for i, s in hits if s >= RESURFACE_MIN_SIMILARITY and i not in exclude][:k]
    rows = db.fetch([i for i, _ in hits])
    out = []
    for i, s in hits:
        if i in rows:
            rows[i]["similarity"] = round(s, 3)
            out.append(rows[i])
    return out


def find_duplicates() -> list[dict]:
    """Pairs of bookmarks whose content is near-identical."""
    seen, pairs = set(), []
    ids = db.all_ids()
    embs = vs.get_embeddings(ids)
    for bid, emb in zip(ids, embs):
        for other, sim in vs.query(emb, 3, vs.build_where(include_broken=True)):
            key = tuple(sorted((bid, other)))
            if other == bid or key in seen or sim < DUPLICATE_THRESHOLD:
                continue
            seen.add(key)
            rows = db.fetch(list(key), {"include_broken": True})
            if len(rows) == 2:
                pairs.append({"similarity": round(sim, 3), "bookmarks": list(rows.values())})
    return pairs


async def check_links(hours: float = LINK_CHECK_INTERVAL_HOURS, concurrency: int = 10) -> dict:
    due = db.due_for_check(hours)
    sem = asyncio.Semaphore(concurrency)
    broken_now = []

    async with httpx.AsyncClient(follow_redirects=True, timeout=TIMEOUT, headers=HEADERS) as client:
        async def one(b):
            async with sem:
                status, broken = await check_link(client, b["url"])
            db.set_link_status(b["id"], status, broken)
            vs.update_meta(b["id"], broken=int(broken))
            if broken:
                broken_now.append({"id": b["id"], "url": b["url"], "title": b["title"], "status": status})
        await asyncio.gather(*(one(b) for b in due))
    return {"checked": len(due), "broken": broken_now}
