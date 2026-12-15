"""Fetch a URL, extract readable text, canonicalise URLs, check link health."""
import html as html_lib
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

try:  # best extractor, but depends on lxml (compiled) which Application Control may block
    import trafilatura
except Exception:  # noqa: BLE001
    trafilatura = None

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0 Safari/537.36 BookmarkAgent/0.1",
    "Accept-Language": "en;q=0.9,*;q=0.5",
}
TIMEOUT = httpx.Timeout(15.0, connect=8.0)
TRACKING_PARAM = re.compile(r"^(utm_.*|fbclid|gclid|dclid|msclkid|mc_cid|mc_eid|igshid|ref|ref_src|ref_url|si|s_cid)$", re.I)


def canonicalize(url: str) -> str:
    """Normalise a URL so trivially different links count as the same bookmark."""
    url = url.strip()
    if "://" not in url:
        url = "https://" + url
    p = urlsplit(url)
    scheme = "https" if p.scheme in ("http", "https") else p.scheme
    host = p.netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    host = host.removesuffix(":443").removesuffix(":80")
    path = re.sub(r"/{2,}", "/", p.path).rstrip("/") or "/"
    query = urlencode(sorted((k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
                             if not TRACKING_PARAM.match(k)))
    # keep fragments only for hash-routed SPAs ("#/route")
    frag = p.fragment if p.fragment.startswith("/") else ""
    return urlunsplit((scheme, host, path, query, frag))


@dataclass
class FetchedPage:
    url: str
    final_url: str
    status: int | None
    title: str | None
    text: str
    error: str | None = None


def fetch_page(url: str) -> FetchedPage:
    try:
        with httpx.Client(follow_redirects=True, timeout=TIMEOUT, headers=HEADERS) as client:
            r = client.get(url)
    except httpx.HTTPError as e:
        return FetchedPage(url, url, None, None, "", f"{type(e).__name__}: {e}")

    final_url = str(r.url)
    ctype = r.headers.get("content-type", "")
    if "html" not in ctype and "xml" not in ctype:
        # PDFs, images, etc. – keep the link, summarise from URL/title only (MVP)
        return FetchedPage(url, final_url, r.status_code, None, "", f"non-HTML content: {ctype}")

    html = r.text
    title, text, description = None, "", None
    if trafilatura is not None:
        text = trafilatura.extract(html, url=final_url, include_comments=False,
                                   include_tables=True, favor_recall=True) or ""
        meta = trafilatura.extract_metadata(html)
        if meta:
            title, description = meta.title, meta.description
    else:
        p = _SimpleExtractor()
        p.feed(html)
        text, description = p.text(), p.description
    if not title:
        m = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
        title = html_lib.unescape(re.sub(r"\s+", " ", m.group(1)).strip()) if m else None
    if not text and description:
        text = description
    return FetchedPage(url, final_url, r.status_code, title, text)


class _SimpleExtractor(HTMLParser):
    """Stdlib fallback: keep text from headings/paragraphs/list items, skip page chrome."""
    SKIP = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "button"}
    KEEP = {"p", "h1", "h2", "h3", "h4", "li", "blockquote", "pre", "td"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.keep_depth = 0
        self.blocks: list[str] = []
        self.buf: list[str] = []
        self.description = None

    def handle_starttag(self, tag, attrs):
        if tag == "meta":
            a = dict(attrs)
            if (a.get("name") or a.get("property") or "").lower() in ("description", "og:description"):
                self.description = self.description or a.get("content")
        if tag in self.SKIP:
            self.skip_depth += 1
        elif tag in self.KEEP:
            self.keep_depth += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip_depth:
            self.skip_depth -= 1
        elif tag in self.KEEP and self.keep_depth:
            self.keep_depth -= 1
            block = re.sub(r"\s+", " ", "".join(self.buf)).strip()
            if len(block) > 30 or tag.startswith("h"):
                self.blocks.append(block)
            self.buf = []

    def handle_data(self, data):
        if self.keep_depth and not self.skip_depth:
            self.buf.append(data)

    def text(self) -> str:
        return "\n".join(b for b in self.blocks if b)


async def check_link(client: httpx.AsyncClient, url: str) -> tuple[int | None, bool]:
    """Return (status, is_broken). Only clear failures count as broken;
    403/429/5xx/timeouts are treated as 'uncertain' so we don't flag bot-blocking sites."""
    try:
        r = await client.head(url)
        if r.status_code >= 400:          # many servers reject HEAD; confirm with GET
            r = await client.get(url)
        return r.status_code, r.status_code in (404, 410)
    except (httpx.ConnectError, httpx.UnsupportedProtocol, httpx.InvalidURL):
        return None, True                 # DNS failure / refused / malformed
    except httpx.HTTPError:
        return None, False
