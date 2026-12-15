"""FastAPI app: REST API for the extension + a chat UI at /."""
import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import httpx

from . import db, pipeline, resurface, search
from .config import (EMBED_PROVIDER, LINK_CHECK_INTERVAL_HOURS, LLM_PROVIDER, OLLAMA_EMBED_MODEL,
                     OLLAMA_MODEL, OLLAMA_URL)
from .llm import LLMUnavailable

log = logging.getLogger("bookmark-agent")
STATIC = Path(__file__).parent / "static"


async def _link_checker():
    await asyncio.sleep(60)
    while True:
        try:
            res = await resurface.check_links()
            log.info("link check: %s checked, %s broken", res["checked"], len(res["broken"]))
        except Exception:  # never kill the loop
            log.exception("link check failed")
        await asyncio.sleep(LINK_CHECK_INTERVAL_HOURS * 3600)


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init()
    task = asyncio.create_task(_link_checker())
    yield
    task.cancel()


app = FastAPI(title="Bookmark Agent", version="0.1.0", lifespan=lifespan)


@app.exception_handler(LLMUnavailable)
async def llm_unavailable(_, exc: LLMUnavailable):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/status")
def status():
    """Which models are configured and whether Ollama has them."""
    info = {"llm_provider": LLM_PROVIDER, "embed_provider": EMBED_PROVIDER}
    if "ollama" in (LLM_PROVIDER, EMBED_PROVIDER):
        try:
            have = [m["name"] for m in httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5).json().get("models", [])]
            need = [m for m, used in ((OLLAMA_MODEL, LLM_PROVIDER == "ollama"),
                                      (OLLAMA_EMBED_MODEL, EMBED_PROVIDER == "ollama")) if used]
            missing = [m for m in need if not any(h == m or h.split(":")[0] == m or h == m + ":latest" for h in have)]
            info.update(ollama="running", missing_models=missing,
                        fix=[f"ollama pull {m}" for m in missing])
        except httpx.HTTPError:
            info.update(ollama=f"not reachable at {OLLAMA_URL} - start the Ollama app")
    return info


app.add_middleware(  # the browser extension calls the API from chrome-extension://
    CORSMiddleware, allow_origin_regex=r"^(chrome-extension|moz-extension)://.*$|^http://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"], allow_headers=["*"],
)


class SaveIn(BaseModel):
    url: str | None = None
    highlight: str | None = None


class ChatIn(BaseModel):
    message: str
    history: list[dict] | None = None


class ResurfaceIn(BaseModel):
    url: str | None = None
    title: str | None = None
    text: str | None = None
    k: int = 5


class PatchIn(BaseModel):
    read: bool | None = None
    folder: str | None = None


@app.get("/")
def ui():
    return FileResponse(STATIC / "index.html")


@app.post("/bookmarks")
def save_bookmark(body: SaveIn):
    try:
        return pipeline.save(body.url, body.highlight)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/bookmarks")
def list_bookmarks(folder: str | None = None, unread: bool = False, limit: int = 50):
    return db.list_rows({"folder": folder, "unread_only": unread}, limit)


@app.get("/bookmarks/{bid}")
def get_bookmark(bid: str):
    if not (b := db.get(bid)):
        raise HTTPException(404)
    return b


@app.patch("/bookmarks/{bid}")
def patch_bookmark(bid: str, body: PatchIn):
    if not db.get(bid):
        raise HTTPException(404)
    if body.read is not None:
        pipeline.mark_read(bid, body.read)
    if body.folder:
        pipeline.move(bid, body.folder)
    return db.get(bid)


@app.delete("/bookmarks/{bid}")
def delete_bookmark(bid: str):
    pipeline.delete(bid)
    return {"deleted": bid}


@app.get("/folders")
def folders():
    tree: dict = {}
    for path, n in db.folders():
        node = tree
        for part in path.split("/"):
            node = node.setdefault(part, {"_count": 0, "children": {}})
            node["_count"] += n
            node = node["children"]
    return tree


@app.post("/chat")
def chat(body: ChatIn):
    return search.chat(body.message, body.history)


@app.post("/resurface")
def related(body: ResurfaceIn):
    return resurface.related_unread(body.url, body.title, body.text, body.k)


@app.get("/health/duplicates")
def duplicates():
    return resurface.find_duplicates()


@app.get("/health/broken")
def broken():
    return db.broken()


@app.post("/health/check-links")
async def check_links_now():
    return await resurface.check_links(hours=0)
