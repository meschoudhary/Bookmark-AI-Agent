"""Check what can load on this machine:  python -m app.doctor"""
import importlib
import sqlite3
import sys


def check(name, required, note=""):
    try:
        importlib.import_module(name)
        print(f"  OK       {name}")
        return True
    except Exception as e:  # noqa: BLE001
        tag = "MISSING " if isinstance(e, ModuleNotFoundError) else "BLOCKED "
        print(f"  {tag if required else 'optional'} {name}: {str(e).splitlines()[0][:90]}{'  -> ' + note if note else ''}")
        return not required


print(f"Python {sys.version.split()[0]}")
ok = True
print("Required:")
for mod in ["pydantic_core", "pydantic", "fastapi", "uvicorn", "h11", "httpx", "dotenv"]:
    ok &= check(mod, True)
try:
    c = sqlite3.connect(":memory:")
    c.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
    c.execute("SELECT value FROM json_each('[1]')")
    print("  OK       sqlite3 (FTS5 + JSON)")
except Exception as e:  # noqa: BLE001
    ok = False
    print(f"  BLOCKED  sqlite3 FTS5/JSON: {e}")
print("Optional:")
check("trafilatura", False, "falls back to built-in HTML extractor")
check("numpy", False, "falls back to pure-Python vector search")

from .config import EMBED_PROVIDER, LLM_PROVIDER, OLLAMA_EMBED_MODEL, OLLAMA_MODEL, OLLAMA_URL  # noqa: E402

print(f"Models: LLM={LLM_PROVIDER}, embeddings={EMBED_PROVIDER}")
if "ollama" in (LLM_PROVIDER, EMBED_PROVIDER):
    import httpx
    try:
        have = [m["name"] for m in httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5).json().get("models", [])]
        print(f"  OK       Ollama running at {OLLAMA_URL}")
        for m in (OLLAMA_MODEL, OLLAMA_EMBED_MODEL):
            found = any(h in (m, m + ":latest") for h in have)
            print(f"  {'OK      ' if found else 'MISSING '} model {m}{'' if found else f'  -> run: ollama pull {m}'}")
            ok &= found
    except httpx.HTTPError:
        ok = False
        print(f"  MISSING  Ollama not reachable at {OLLAMA_URL} -> start the Ollama app")
print("\nAll good - start the app." if ok else "\nFix the items above, then start the app.")
