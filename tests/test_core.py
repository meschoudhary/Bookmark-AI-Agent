"""Fast tests that need no API key, no model download and no network."""
import os
import tempfile

os.environ["DATA_DIR"] = tempfile.mkdtemp()

from app import db  # noqa: E402
from app.fetcher import canonicalize  # noqa: E402
from app.llm import normalize_folder, normalize_tags  # noqa: E402


def test_canonicalize_strips_tracking_and_www():
    a = canonicalize("http://www.Example.com/post/?utm_source=x&b=2&a=1#section")
    b = canonicalize("https://example.com/post?a=1&b=2&fbclid=zzz")
    assert a == b == "https://example.com/post?a=1&b=2"


def test_canonicalize_keeps_spa_routes_and_adds_scheme():
    assert canonicalize("app.io/#/inbox") == "https://app.io/#/inbox"


def test_normalize_tags():
    assert normalize_tags(["React", "react", "State Management", " ", "Hooks!", "ui", "x", "y"]) == \
        ["react", "state-management", "hooks", "ui", "x"]


def test_normalize_folder_snaps_to_existing_and_limits_depth():
    assert normalize_folder("programming/react", ["Programming/React"]) == "Programming/React"
    assert normalize_folder("A/B/C", []) == "A/B"
    assert normalize_folder("", []) == "Inbox"


def _bm(i, folder, created, tags):
    return {"id": i, "url": f"https://x.com/{i}", "canonical_url": f"https://x.com/{i}", "title": f"T{i}",
            "summary": "s", "tags": tags, "folder": folder, "content_type": "article", "highlights": [],
            "content_hash": i, "created_at": created, "http_status": 200, "duplicate_of": None}


def test_db_filters_fts_and_tags():
    db.init()
    db.insert(_bm("a", "Programming/React", "2026-11-10T10:00:00+00:00", ["react", "hooks"]), "useEffect cleanup")
    db.insert(_bm("b", "Productivity", "2026-12-01T10:00:00+00:00", ["focus"]), "deep work time blocking")
    db.set_read("b")
    assert [r["id"] for r in db.list_rows({"folder": "programming"})] == ["a"]  # prefix + case-insensitive
    assert [r["id"] for r in db.list_rows({"date_from": "2026-11-01", "date_to": "2026-11-30"})] == ["a"]
    assert [r["id"] for r in db.list_rows({"unread_only": True})] == ["a"]
    assert db.fts_search("time blocking") == ["b"]
    assert set(db.top_tags()) == {"react", "hooks", "focus"}
    assert db.folders() == [("Productivity", 1), ("Programming/React", 1)]
