# Bookmark AI Agent — MVP

Save a URL or a highlight → it gets fetched, summarised in two sentences, tagged, filed into a
self-organising folder tree, and embedded for semantic search. Then ask for it back in plain
language ("that productivity article from last month"), get unread items resurfaced while you
research, and have duplicates and dead links flagged automatically.

## Architecture

```mermaid
flowchart LR
  subgraph Capture
    EXT[Chrome extension<br/>right-click · Alt+Shift+S · popup]
    UI[Chat UI at /<br/>paste URL or ask]
  end
  EXT & UI --> API[FastAPI]

  subgraph Ingest pipeline
    API --> CAN[Canonicalise URL<br/>exact-dup check]
    CAN --> FETCH[httpx + trafilatura<br/>readable text]
    FETCH --> LLM1[Local LLM via Ollama<br/>summary · 3-5 tags · folder · type]
    LLM1 --> EMB[nomic-embed-text<br/>via Ollama]
    EMB --> DUP[near-dup check<br/>cosine ≥ 0.95]
  end

  DUP --> SQL[(SQLite<br/>metadata + FTS5)]
  DUP --> VEC[(SQLite vectors table<br/>in-memory cosine search)]

  subgraph Retrieval
    API --> PARSE[LLM: NL query →<br/>topic · dates · folder · unread · type]
    PARSE --> HYB[Hybrid search<br/>vector + BM25 → RRF]
    HYB --> SQL & VEC
    HYB --> ANS[LLM: short answer citing results]
  end

  subgraph Background
    CRON[Link checker every 24h] --> SQL
    RES[Resurfacing: current page or<br/>recent-saves centroid → unread neighbours] --> VEC
  end
```

**Data flow on save** (`app/pipeline.py`)
1. Canonicalise the URL (lowercase host, drop `www.`, tracking params, trailing slash). Already saved → attach the new highlight and stop.
2. Fetch with `httpx`, extract the article body with `trafilatura`; re-check the post-redirect URL.
3. One LLM call with a JSON-schema-constrained response returns `{title, summary, tags, folder, content_type}`. The prompt includes **your existing folders and most-used tags**, so the tree stays consistent and grows only when a topic is genuinely new (max depth 2: `Domain/Subtopic`).
4. Embed title + summary + tags + highlights + lead text (locally, via Ollama).
5. Duplicate detection: identical content hash, or cosine similarity ≥ 0.95 to an existing bookmark (same article, different URL) → saved but flagged `duplicate_of`.
6. Write metadata, FTS5 keyword index and the vector to SQLite (one file: `data/bookmarks.db`).

**Search / chat** (`app/search.py`)
- The LLM turns the message into a structured query: `semantic_query`, generous `date_from/date_to` ("last month" ≈ previous month ±10 days, since people misremember), `folder`, `unread_only`, `content_type`.
- Vector search (exact cosine, pre-filtered on date / unread / broken) + keyword BM25 (FTS5) fused with Reciprocal Rank Fusion, so both "the one about focus and deep work" (meaning) and "useEffect" (exact term) work.
- If a date-filtered search returns nothing, it retries without the dates and says so.
- The LLM writes a 1–3 sentence reply citing results by number; follow-ups ("only the unread ones") use the chat history.

**Resurfacing & health** (`app/resurface.py`)
- `POST /resurface` with the page you're on → unread bookmarks with similarity ≥ 0.60. With no context it uses the centroid of what you saved in the last 3 days ("what am I researching right now").
- Link checker runs every 24 h: HEAD→GET, flags only **404/410 or DNS/connection failure** as broken (403/429/5xx are treated as "uncertain" so bot-blocking sites aren't falsely flagged).
- `GET /health/duplicates` scans the library for near-identical pairs.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| API | **FastAPI** + Uvicorn | Async, typed, trivial to run locally |
| Scraping | **httpx** + built-in HTML extractor; **trafilatura** if installed | trafilatura is better at removing page clutter but needs the compiled `lxml`; the app uses it automatically when it loads |
| LLM | **Ollama** + `llama3.2:3b` (default) — or Claude Haiku via `LLM_PROVIDER=anthropic` | Free and private on your machine; Ollama's JSON-schema `format` keeps output structured. Use `qwen2.5:7b` for better tags/summaries if you have 16 GB+ RAM |
| Embeddings | **nomic-embed-text** via Ollama (default) — or sentence-transformers via `EMBED_PROVIDER=local` | No PyTorch/native DLLs in the app (friendlier to Windows Application Control); good retrieval quality, 768-d |
| Vector store | **SQLite table + exact cosine search** (numpy if available, else pure Python) | No compiled dependencies (ChromaDB's gRPC/ONNX DLLs were blocked by Windows Application Control); exact search is fast enough for a personal library (~10k bookmarks) |
| Metadata + keyword | **SQLite + FTS5** | Source of truth, BM25 keyword search, JSON tags — no server |
| Capture | **Chrome MV3 extension** | Context menu for page / link / highlight, keyboard shortcut, popup with related unread |

**Scaling path:** swap the SQLite vector table → **Qdrant** (run as a separate server/Docker, so no DLLs in this app) (native hybrid search, payload indexes, multi-user) or **pgvector** if you move metadata to Postgres; swap local embeddings → Voyage `voyage-3.5` for higher quality; move ingestion to a queue (Celery/RQ/Arq) so saves return instantly; add Playwright for JS-heavy pages and a PDF/YouTube-transcript extractor.

## Run it

**1. Install Ollama and pull the two models** (one-time, ~2.3 GB total)
Install from https://ollama.com/download (Windows installer), start it, then:
```powershell
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

**2. Install and start the app**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
.\.venv\Scripts\python.exe -m app.doctor        # checks every package loads + Ollama/models
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```
Optional, for better extraction and faster search (skip if Application Control blocks them):
`.\.venv\Scripts\python.exe -m pip install -r requirements-optional.txt`
Everything runs through `python.exe -m ...`, so it also works where Windows Application Control blocks
launcher programs such as `pip.exe` / `uvicorn.exe`, or where PowerShell won't run `Activate.ps1`.

Open http://localhost:8000/status to confirm Ollama is reachable and both models are present, then http://localhost:8000 .

**Speed:** on a laptop CPU a save takes roughly 10–40 s (the summary is the slow part); searches take a few seconds.

**Switching providers:** set `LLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY` in `.env` to use Claude instead.
Changing `EMBED_PROVIDER` or the embedding model changes the vector space: delete `data/` (or re-save bookmarks) afterwards.

**Extension:** Chrome → `chrome://extensions` → enable Developer mode → *Load unpacked* → pick the `extension/` folder.
Right-click a page, link or selected text → *Save … to Bookmark Agent*, or press **Alt+Shift+S**. The popup shows unread bookmarks related to the current tab.

**Tests** (no API key or network needed): `.\.venv\Scripts\python.exe -m pytest -q`

## API

| Method | Path | Body / params | Purpose |
|---|---|---|---|
| POST | `/bookmarks` | `{url?, highlight?}` | Save (status `saved` / `exists` / `duplicate`) |
| GET | `/bookmarks` | `folder, unread, limit` | List |
| PATCH | `/bookmarks/{id}` | `{read?, folder?}` | Mark read / move |
| DELETE | `/bookmarks/{id}` | | Delete |
| GET | `/folders` | | Folder tree with counts |
| GET | `/status` | | Provider + Ollama/model check |
| POST | `/chat` | `{message, history?}` | Natural-language search + answer |
| POST | `/resurface` | `{url?, title?, text?, k}` | Related unread |
| GET | `/health/duplicates` | | Near-duplicate pairs |
| GET | `/health/broken` | | Broken links |
| POST | `/health/check-links` | | Re-check every link now |

## Project layout
```
app/
  config.py        settings from .env
  db.py            SQLite schema, filters, FTS5
  fetcher.py       canonicalise, fetch + extract, link check
  llm.py           LLM (Ollama or Claude): analyse page, parse query, compose answer
  embeddings.py    Ollama or sentence-transformers embeddings
  vectorstore.py   SQLite-backed vector store (cosine search)
  doctor.py        `python -m app.doctor`: checks packages, Ollama and models
  pipeline.py      save flow (dedupe → analyse → embed → store)
  search.py        hybrid retrieval + chat
  resurface.py     related-unread, duplicates, broken links
  main.py          FastAPI routes + background link checker
  static/index.html  chat UI
extension/         Chrome MV3 extension
tests/test_core.py
```

## Next steps (post-MVP)
- **Folder re-balancing job:** when a folder passes ~40 items, ask the LLM to propose sub-folders and move items (all bookmarks are re-filable via `PATCH`).
- **Chunk-level embeddings** for long pages so search can match a passage deep inside an article.
- **Reading-time & "read" signal** from the extension (time on page / scroll depth) instead of click-to-read.
- Import existing Chrome/Pocket/Raindrop bookmarks via a batch endpoint.
- Auth + per-user collections before hosting it anywhere other than localhost.
