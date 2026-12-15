import os
import tempfile

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())

import pytest  # noqa: E402

from app import vectorstore as vs  # noqa: E402
from app.fetcher import _SimpleExtractor  # noqa: E402


@pytest.mark.parametrize("use_numpy", [True, False])
def test_query_filters_and_ranks(monkeypatch, use_numpy):
    if not use_numpy:
        monkeypatch.setattr(vs, "np", None)
    vs.upsert("v1", vs.normalize([1, 0, 0]), {"created_ts": 100, "unread": 1, "broken": 0})
    vs.upsert("v2", vs.normalize([1, 1, 0]), {"created_ts": 200, "unread": 0, "broken": 0})
    vs.upsert("v3", vs.normalize([1, 0, 0]), {"created_ts": 300, "unread": 1, "broken": 1})
    q = vs.normalize([1, 0.1, 0])
    assert [i for i, _ in vs.query(q, 5)][:2] == ["v1", "v2"]          # broken excluded
    assert [i for i, _ in vs.query(q, 5, vs.build_where(unread_only=True))] == ["v1"]
    assert [i for i, _ in vs.query(q, 5, vs.build_where(date_from_ts=150, include_broken=True))] == ["v3", "v2"]
    vs.update_meta("v1", unread=0)
    assert vs.query(q, 5, vs.build_where(unread_only=True)) == []
    vs._cache = None  # reload from SQLite: persisted correctly?
    assert vs.query(q, 1, vs.build_where(include_broken=True))[0][1] == pytest.approx(0.995, abs=1e-3)
    assert vs.get_embeddings(["v2"])[0] == pytest.approx(vs.normalize([1, 1, 0]), abs=1e-6)
    for i in ("v1", "v2", "v3"):
        vs.delete(i)
    assert vs.query(q, 5, vs.build_where(include_broken=True)) == []


def test_centroid():
    assert vs.centroid([[1, 0], [0, 1]]) == pytest.approx([0.7071, 0.7071], abs=1e-4)


def test_simple_extractor_skips_chrome():
    p = _SimpleExtractor()
    p.feed("""<html><head><meta name="description" content="Desc here"></head><body>
      <nav><p>Home About Contact and other navigation links here</p></nav>
      <h1>Deep Work</h1><p>Focus is a skill that you can train with deliberate &amp; daily practice.</p>
      <script>var x = "<p>nope</p>";</script><footer><p>Copyright notice that is long enough</p></footer></body></html>""")
    assert p.text() == "Deep Work\nFocus is a skill that you can train with deliberate & daily practice."
    assert p.description == "Desc here"
