"""Ollama code paths, with Ollama's HTTP API faked (no Ollama install needed)."""
import json
import os
import tempfile

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["EMBED_PROVIDER"] = "ollama"

import httpx  # noqa: E402
import pytest  # noqa: E402

from app import embeddings, llm  # noqa: E402


class FakeResp:
    def __init__(self, data, status=200):
        self._d, self.status_code = data, status

    def json(self):
        return self._d

    def raise_for_status(self):
        pass


def test_analyze_uses_schema_and_normalises(monkeypatch):
    seen = {}

    def fake_post(url, json=None, timeout=None):
        seen.update(url=url, body=json)
        out = {"title": "Hooks guide", "summary": "A. B.", "tags": ["React", "react", "Hooks"],
               "folder": "programming/react", "content_type": "tutorial"}
        return FakeResp({"message": {"content": __import__("json").dumps(out)}})

    monkeypatch.setattr(httpx, "post", fake_post)
    a = llm.analyze("https://x.com", "t", "text", None, [("Programming/React", 3)], ["react"])
    assert seen["url"].endswith("/api/chat")
    assert seen["body"]["format"]["required"] == ["title", "summary", "tags", "folder", "content_type"]
    assert a["tags"] == ["react", "hooks"] and a["folder"] == "Programming/React"


def test_parse_query_drops_empty_and_bad_fields(monkeypatch):
    out = {"semantic_query": "productivity", "date_from": "2026-10-20", "date_to": "last month",
           "folder": "", "content_type": "blogpost", "limit": 500}
    monkeypatch.setattr(httpx, "post", lambda *a, **k: FakeResp({"message": {"content": json.dumps(out)}}))
    p = llm.parse_query("that productivity article from last month", [])
    assert p == {"semantic_query": "productivity", "date_from": "2026-10-20", "limit": 50}


def test_embeddings_prefix_and_normalise(monkeypatch):
    sent = []
    monkeypatch.setattr(httpx, "post", lambda url, json=None, timeout=None:
                        (sent.append(json["input"]), FakeResp({"embeddings": [[3.0, 4.0]]}))[1])
    assert embeddings.embed_query("react") == pytest.approx([0.6, 0.8])
    embeddings.embed_document("doc")
    assert sent == ["search_query: react", "search_document: doc"]


def test_friendly_error_when_ollama_down(monkeypatch):
    def boom(*a, **k):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(httpx, "post", boom)
    with pytest.raises(llm.LLMUnavailable, match="not running"):
        llm.parse_query("x", [])
    with pytest.raises(llm.LLMUnavailable, match="not running"):
        embeddings.embed_query("x")
