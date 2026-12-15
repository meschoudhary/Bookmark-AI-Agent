"""All LLM calls, behind two helpers so the provider is swappable.
- Ollama (default): local model, JSON-schema constrained output via /api/chat "format".
- Anthropic: forced tool-use for structured JSON.
"""
import json
import re
from datetime import date
from functools import lru_cache

import httpx

from .config import (ANTHROPIC_MODEL, LLM_PROVIDER, MAX_CONTENT_CHARS, OLLAMA_MODEL,
                     OLLAMA_NUM_CTX, OLLAMA_URL)


class LLMUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def client():
    import anthropic
    return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY


def _ollama_chat(system: str, user: str, max_tokens: int, schema: dict | None = None) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": 0.2, "num_predict": max_tokens, "num_ctx": OLLAMA_NUM_CTX},
    }
    if schema:
        payload["format"] = schema
    try:
        r = httpx.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=300)
    except httpx.ConnectError as e:
        raise LLMUnavailable(f"Ollama is not running at {OLLAMA_URL}. Start the Ollama app and try again.") from e
    if r.status_code == 404:
        raise LLMUnavailable(f"Ollama model '{OLLAMA_MODEL}' not found. Run: ollama pull {OLLAMA_MODEL}")
    r.raise_for_status()
    return r.json()["message"]["content"]


def _tool_call(system: str, user: str, tool: dict, max_tokens: int = 800) -> dict:
    if LLM_PROVIDER == "ollama":
        schema = tool["input_schema"]
        system += ("\n\nRespond ONLY with a JSON object matching this schema "
                   f"({tool['description']}):\n{json.dumps(schema)}")
        return json.loads(_ollama_chat(system, user, max_tokens, schema))
    resp = client().messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        system=system,
        tools=[tool],
        tool_choice={"type": "tool", "name": tool["name"]},
        messages=[{"role": "user", "content": user}],
    )
    return next(b.input for b in resp.content if b.type == "tool_use")


def _text(system: str, user: str, max_tokens: int = 400) -> str:
    if LLM_PROVIDER == "ollama":
        return _ollama_chat(system, user, max_tokens).strip()
    resp = client().messages.create(model=ANTHROPIC_MODEL, max_tokens=max_tokens, system=system,
                                    messages=[{"role": "user", "content": user}])
    return "".join(b.text for b in resp.content if b.type == "text").strip()


# ---------------------------------------------------------------- analyse
CONTENT_TYPES = ["article", "tutorial", "documentation", "video", "tool", "paper",
                 "discussion", "product", "reference", "other"]

ANALYZE_TOOL = {
    "name": "record_bookmark",
    "description": "Record the summary, tags and folder for a saved web page.",
    "input_schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "Clean human-readable title (no site-name suffix)."},
            "summary": {"type": "string", "description": "Exactly two sentences: what it is, and the key takeaway / why it's useful."},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 5,
                     "description": "3-5 lowercase kebab-case topic tags, specific before generic."},
            "folder": {"type": "string", "description": "Folder path, 1-2 levels separated by '/', e.g. 'Programming/React'."},
            "content_type": {"type": "string", "enum": CONTENT_TYPES},
        },
        "required": ["title", "summary", "tags", "folder", "content_type"],
    },
}

ANALYZE_SYSTEM = """You file bookmarks for one person's personal knowledge library.
Rules for folders:
- Reuse an EXISTING folder whenever the page reasonably fits it. Consistency beats precision.
- Create a new folder only when the topic is clearly distinct from all existing ones.
- Max depth 2: 'Domain/Subtopic'. Top level is a broad domain (Programming, Design, Productivity, Business, Science, Health, Finance, Learning, Entertainment, ...).
- Title Case, short nouns, no dates, no 'Misc'.
Rules for tags: prefer existing tags when they fit (same spelling); lowercase kebab-case; 3-5 tags.
If a user highlight is given, weight the summary toward why that passage matters."""


def analyze(url: str, title: str | None, text: str, highlight: str | None,
            folders: list[tuple[str, int]], tags: list[str]) -> dict:
    folder_list = "\n".join(f"- {f} ({n})" for f, n in folders) or "(none yet)"
    user = (
        f"EXISTING FOLDERS:\n{folder_list}\n\nEXISTING TAGS: {', '.join(tags) or '(none yet)'}\n\n"
        f"URL: {url}\nPAGE TITLE: {title or '(unknown)'}\n"
        + (f"USER HIGHLIGHT:\n\"\"\"{highlight}\"\"\"\n" if highlight else "")
        + f"\nPAGE CONTENT:\n\"\"\"{text[:MAX_CONTENT_CHARS] or '(could not extract content)'}\"\"\""
    )
    out = _tool_call(ANALYZE_SYSTEM, user, ANALYZE_TOOL)
    # small local models sometimes omit fields: fill safe defaults
    fallback_title = title or (" ".join(text.split()[:10]) if url.startswith("note:") else url)
    out["title"] = str(out.get("title") or fallback_title).strip()
    out["summary"] = str(out.get("summary") or (text[:240] + ("…" if len(text) > 240 else ""))).strip()
    if not isinstance(out.get("tags"), list):
        out["tags"] = [t for t in str(out.get("tags") or "").split(",")]
    out["tags"] = normalize_tags(out.get("tags", []))
    out["folder"] = normalize_folder(out.get("folder", "Inbox"), [f for f, _ in folders])
    if out.get("content_type") not in CONTENT_TYPES:
        out["content_type"] = "other"
    return out


def normalize_tags(tags: list[str]) -> list[str]:
    seen: list[str] = []
    for t in tags:
        t = re.sub(r"[^a-z0-9+#.]+", "-", t.lower()).strip("-")
        if t and t not in seen:
            seen.append(t)
    return seen[:5]


def normalize_folder(folder: str, existing: list[str]) -> str:
    parts = [p.strip() for p in folder.replace("\\", "/").split("/") if p.strip()][:2] or ["Inbox"]
    parts = [p.title() if p.islower() else p for p in parts]  # "programming" -> "Programming", keep "iOS"/"AI"
    candidate = "/".join(parts)
    for e in existing:  # snap to existing folder ignoring case
        if e.lower() == candidate.lower():
            return e
    return candidate


# ---------------------------------------------------------------- query parsing
SEARCH_TOOL = {
    "name": "search_bookmarks",
    "description": "Turn the user's natural-language request into a bookmark search.",
    "input_schema": {
        "type": "object",
        "properties": {
            "semantic_query": {"type": "string",
                               "description": "The topic to match by meaning, with time/folder/read-state words removed. Empty string if the user just wants a listing (e.g. 'what did I save yesterday')."},
            "date_from": {"type": "string", "description": "YYYY-MM-DD inclusive. Omit if no time mentioned."},
            "date_to": {"type": "string", "description": "YYYY-MM-DD inclusive. Omit if no time mentioned."},
            "folder": {"type": "string", "description": "Only if the user clearly refers to one of the existing folders; copy it exactly."},
            "unread_only": {"type": "boolean", "description": "True if the user asks for unread / not yet read items."},
            "content_type": {"type": "string", "enum": CONTENT_TYPES, "description": "If the user asks for a kind of resource (tutorials, videos, papers...)."},
            "limit": {"type": "integer", "description": "How many results to show; default 10, up to 50 for 'all'."},
        },
        "required": ["semantic_query"],
    },
}


def parse_query(message: str, folders: list[str], history: list[dict] | None = None) -> dict:
    today = date.today()
    system = (
        f"Today is {today.isoformat()} ({today.strftime('%A')}). People remember dates loosely, so make "
        "relative time windows generous: 'last week' = 14 days ago..today, 'last month' = the previous calendar "
        "month plus ~10 days either side, 'recently' = last 30 days.\n"
        f"Existing folders: {', '.join(folders) or '(none)'}"
    )
    convo = ""
    if history:
        convo = "Earlier in this conversation:\n" + "\n".join(f"{h['role']}: {h['content']}" for h in history[-6:]) + "\n\n"
    out = _tool_call(system, f"{convo}Request: {message}", SEARCH_TOOL, max_tokens=300)
    out["limit"] = max(1, min(int(out.get("limit") or 10), 50))
    for k in ("date_from", "date_to", "folder", "content_type"):  # small models emit "" instead of omitting
        if not out.get(k) or (k.startswith("date") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(out[k])[:10])):
            out.pop(k, None)
    if out.get("content_type") and out["content_type"] not in CONTENT_TYPES:
        out.pop("content_type")
    return out


def compose_answer(message: str, results: list[dict], widened: bool) -> str:
    """Short conversational reply that points at the results."""
    if not results:
        return "I couldn't find anything matching that in your bookmarks."
    listing = "\n".join(
        f"[{i+1}] {r['title']} — saved {r['created_at'][:10]} in {r['folder']}; {r['summary']}"
        for i, r in enumerate(results[:10])
    )
    note = "(No exact match in the requested time window; these are from other dates.)\n" if widened else ""
    return _text(
        "You help a user navigate their saved bookmarks. Answer in 1-3 short sentences, referencing "
        "results by [number]. Point out the single best match first. Do not invent bookmarks.",
        f"{note}User asked: {message}\n\nResults:\n{listing}",
        max_tokens=350,
    )
