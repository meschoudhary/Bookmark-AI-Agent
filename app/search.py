"""Hybrid retrieval: vector similarity (meaning) + FTS5/BM25 (exact terms), fused with RRF."""
from datetime import datetime, timedelta, timezone

from . import db, llm, vectorstore as vs
from .config import MIN_SIMILARITY
from .embeddings import embed_query

RRF_K = 60


def _ts(day: str | None, plus_days: int = 0) -> int | None:
    if not day:
        return None
    d = datetime.fromisoformat(day[:10]).replace(tzinfo=timezone.utc) + timedelta(days=plus_days)
    return int(d.timestamp())


def run(parsed: dict) -> list[dict]:
    limit = parsed.get("limit", 10)
    filters = {
        "date_from": parsed.get("date_from"),
        "date_to": parsed.get("date_to"),
        "folder": parsed.get("folder"),
        "unread_only": parsed.get("unread_only", False),
    }
    q = (parsed.get("semantic_query") or "").strip()
    if not q:  # pure listing ("what did I save last week")
        return db.list_rows(filters, limit)

    # vector leg (pre-filtered on date / unread / broken)
    where = vs.build_where(_ts(filters["date_from"]), _ts(filters["date_to"], 1), filters["unread_only"])
    vec_hits = vs.query(embed_query(q), 80, where)
    if vec_hits:
        floor = max(MIN_SIMILARITY, vec_hits[0][1] - 0.15)
        vec_hits = [(i, s) for i, s in vec_hits if s >= floor]

    # keyword leg
    kw_hits = db.fts_search(q, 80)

    # reciprocal rank fusion
    scores: dict[str, float] = {}
    sims = dict(vec_hits)
    for rank, (i, _) in enumerate(vec_hits):
        scores[i] = scores.get(i, 0) + 1 / (RRF_K + rank)
    for rank, i in enumerate(kw_hits):
        scores[i] = scores.get(i, 0) + 1 / (RRF_K + rank)

    rows = db.fetch(list(scores), filters)  # applies every filter consistently
    want_type = parsed.get("content_type")
    for i, r in rows.items():
        if want_type and r["content_type"] == want_type:
            scores[i] += 0.01  # soft boost, LLM classification isn't perfect
        r["score"] = round(scores[i], 4)
        r["similarity"] = round(sims.get(i, 0.0), 3)
    return sorted(rows.values(), key=lambda r: r["score"], reverse=True)[:limit]


def chat(message: str, history: list[dict] | None = None) -> dict:
    folders = [f for f, _ in db.folders()]
    parsed = llm.parse_query(message, folders, history)
    results = run(parsed)
    widened = False
    if not results and (parsed.get("date_from") or parsed.get("date_to")):
        relaxed = {**parsed, "date_from": None, "date_to": None}
        results, widened = run(relaxed), True
    return {
        "answer": llm.compose_answer(message, results, widened),
        "interpreted": parsed,
        "widened_dates": widened,
        "results": results,
    }
