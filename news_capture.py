"""News capture layer for gigi-forecaster (Metaculus MiniBench/FutureEval).

Sources (AskNews rejected Gmail/GitHub signup 2026-12-21, replaced by):
  1. Currents API - free 250 req/day, no delay, commercial w/ attribution.
                 Env CURRENTS_API_KEY (official currentsapi client installed).
  2. Guardian Open Platform - free dev key 500 calls/day, full text, no delay.
                 Env GUARDIAN_API_KEY. Non-commercial dev tier.
  3. Tavily / Exa search - free 1k credits/mo / $10 credit/mo, no card.
                 Env TAVILY_API_KEY / EXA_API_KEY (REST, no SDK needed).
  4. GNews - free 100 req/day but 12h delay (background only).
                 Env GNEWS_API_KEY (official gnews-io-python installed).
  5. Keyless: GDELT, Google News RSS, curated RSS + groundish-news
     66-outlet/103-feed registry (MIT, pure stdlib), HN Algolia search.
  6. Polymarket Gamma API - public read-only odds as a reference signal.
  AskNews code kept dormant in case official credits open next season.
Article body extraction: trafilatura. Dedup/relevance: pure-python TF-IDF
cosine (no torch / sentence-transformers, keeps RAM tiny).

Usage:
  python news_capture.py "Will the Fed cut rates in January 2027?"
Env vars only for secrets; never hard-code tokens.
"""
import json
import math
import os
import re
import sys
import time
import urllib.parse
from collections import Counter

import feedparser
import requests

UA = {"User-Agent": "gigi-forecaster/0.1 (Metaculus bot research)"}
CURATED_FEEDS = [
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://www.aljazeera.com/xml/rss/all.xml",
    "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
    "https://feeds.a.dj.com/rss/RSSWorldNews.xml",
    "https://www.theguardian.com/world/rss",
]


def gdelt_search(query: str, timespan: str = "3d", maxrecords: int = 30) -> list[dict]:
    """GDELT DOC 2.0: returns [{title, url, domain, seendate}]."""
    params = {
        "query": f'"{query}" sourcelang:english' if " " in query else query,
        "mode": "artlist", "format": "json",
        "maxrecords": maxrecords, "timespan": timespan, "sort": "datedesc",
    }
    try:
        r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc",
                         params=params, headers=UA, timeout=20)
        if r.status_code != 200:
            return []
        arts = r.json().get("articles", [])
    except Exception:
        return []
    return [{"title": a.get("title", ""), "url": a.get("url", ""),
             "domain": a.get("domain", ""), "date": a.get("seendate", ""),
             "source": "gdelt"} for a in arts]


def google_news_rss(query: str) -> list[dict]:
    q = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    try:
        feed = feedparser.parse(requests.get(url, headers=UA, timeout=20).content)
    except Exception:
        return []
    return [{"title": e.get("title", ""), "url": e.get("link", ""),
             "domain": "news.google.com", "date": e.get("published", ""),
             "source": "google-news-rss"} for e in feed.entries[:30]]


_FIREHOSE_CACHE: dict = {}


def _cached(name: str, ttl: int, fn):
    """Process-level cache so a multi-question run fetches RSS firehoses once."""
    now = time.time()
    hit = _FIREHOSE_CACHE.get(name)
    if hit and now - hit[0] < ttl:
        return list(hit[1])
    result = fn()
    _FIREHOSE_CACHE[name] = (now, result)
    return list(result)


def curated_rss() -> list[dict]:
    return _cached("curated", 900, _curated_rss_uncached)


def _curated_rss_uncached() -> list[dict]:
    out = []
    for url in CURATED_FEEDS:
        try:
            feed = feedparser.parse(requests.get(url, headers=UA, timeout=15).content)
            out += [{"title": e.get("title", ""), "url": e.get("link", ""),
                     "domain": urllib.parse.urlparse(url).netloc,
                     "date": e.get("published", ""), "source": "rss"}
                    for e in feed.entries[:20]]
        except Exception:
            continue
    return out


def polymarket_search(query: str) -> list[dict]:
    """Public read-only odds signal. Never trades, never needs a wallet."""
    try:
        r = requests.get("https://gamma-api.polymarket.com/public-search",
                         params={"q": query, "limit_per_type": 5, "events_status": "active"},
                         headers={**UA, "Accept-Encoding": "gzip"}, timeout=20)
        events = r.json().get("events", []) if r.status_code == 200 else []
    except Exception:
        return []
    out = []
    for ev in events:
        for m in ev.get("markets", []):
            try:
                prices = json.loads(m.get("outcomePrices") or "[]")
            except Exception:
                prices = []
            out.append({"title": m.get("question", ""), "url": "",
                        "domain": "polymarket.com", "date": m.get("endDate", ""),
                        "source": "polymarket", "yes_price": prices[0] if prices else None})
    return out


def asknews_search(query: str) -> list[dict]:
    """Optional: only if ASKNEWS_CLIENT_ID/SECRET env vars are set."""
    cid, secret = os.getenv("ASKNEWS_CLIENT_ID"), os.getenv("ASKNEWS_CLIENT_SECRET")
    if not (cid and secret):
        return []
    try:
        from asknews_sdk import AskNewsSDK
        sdk = AskNewsSDK(client_id=cid, client_secret=secret)
        resp = sdk.news.search_news(query=query, n_articles=10, return_type="dicts")
        return [{"title": a.get("eng_title", ""), "url": a.get("article_url", ""),
                 "domain": a.get("source_id", ""), "date": str(a.get("pub_date", "")),
                 "source": "asknews", "summary": a.get("summary", "")}
                for a in resp.as_dicts]
    except Exception:
        return []



def currents_search(query: str) -> list[dict]:
    """Currents API: free 250/day, no freshness delay. Env CURRENTS_API_KEY."""
    key = os.getenv("CURRENTS_API_KEY")
    if not key:
        return []
    try:
        from currentsapi import CurrentsAPI
        resp = CurrentsAPI(key).search(keywords=query, language="en")
        news = resp.get("news", []) if isinstance(resp, dict) else []
    except Exception:
        return []
    return [{"title": a.get("title", ""), "url": a.get("url", ""),
             "domain": a.get("author", ""), "date": a.get("published", ""),
             "source": "currents", "summary": (a.get("description") or "")[:300]}
            for a in news[:20]]


def guardian_search(query: str) -> list[dict]:
    """Guardian Open Platform: free dev key 500/day, full body text.
    Env GUARDIAN_API_KEY. Content must be refreshed/deleted every 24h."""
    key = os.getenv("GUARDIAN_API_KEY")
    if not key:
        return []
    try:
        r = requests.get("https://content.guardianapis.com/search",
                         params={"q": query, "api-key": key, "page-size": 20,
                                 "order-by": "newest",
                                 "show-fields": "trailText,bodyText"},
                         headers=UA, timeout=20)
        results = r.json().get("response", {}).get("results", []) if r.status_code == 200 else []
    except Exception:
        return []
    out = []
    for a in results:
        f = a.get("fields", {})
        out.append({"title": a.get("webTitle", ""), "url": a.get("webUrl", ""),
                    "domain": "theguardian.com", "date": a.get("webPublicationDate", ""),
                    "source": "guardian", "summary": f.get("trailText", ""),
                    "body": (f.get("bodyText") or "")[:3000]})
    return out


def gnews_search(query: str) -> list[dict]:
    """GNews free tier has 12h delay: background context only.
    Env GNEWS_API_KEY."""
    key = os.getenv("GNEWS_API_KEY")
    if not key:
        return []
    try:
        from gnews_io import GNews
        resp = GNews(key).search(query, lang="en", max_results=10)
        arts = resp.articles if hasattr(resp, "articles") else []
    except Exception:
        return []
    return [{"title": a.title or "", "url": a.url or "",
             "domain": (a.source.name if a.source else ""),
             "date": str(a.published_at or ""), "source": "gnews",
             "summary": (a.description or "")[:300]} for a in arts]


def tavily_search(query: str) -> list[dict]:
    """Tavily: free 1000 credits/mo, no card. Env TAVILY_API_KEY."""
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return []
    try:
        r = requests.post("https://api.tavily.com/search",
                          json={"api_key": key, "query": query, "topic": "news",
                                "days": 3, "max_results": 10},
                          headers=UA, timeout=25)
        results = r.json().get("results", []) if r.status_code == 200 else []
    except Exception:
        return []
    return [{"title": a.get("title", ""), "url": a.get("url", ""),
             "domain": urllib.parse.urlparse(a.get("url", "")).netloc,
             "date": a.get("published_date", ""), "source": "tavily",
             "summary": (a.get("content") or "")[:500]} for a in results]


def exa_search(query: str) -> list[dict]:
    """Exa: $10 free credit/mo (~2500 lite searches), no card.
    Env EXA_API_KEY."""
    key = os.getenv("EXA_API_KEY")
    if not key:
        return []
    try:
        r = requests.post("https://api.exa.ai/search",
                          json={"query": query, "category": "news",
                                "numResults": 10,
                                "contents": {"highlights": True}},
                          headers={**UA, "x-api-key": key}, timeout=25)
        results = r.json().get("results", []) if r.status_code == 200 else []
    except Exception:
        return []
    return [{"title": a.get("title", ""), "url": a.get("url", ""),
             "domain": urllib.parse.urlparse(a.get("url", "")).netloc,
             "date": a.get("publishedDate", ""), "source": "exa",
             "summary": " ".join(a.get("highlights") or [])[:500]}
            for a in results]


def hn_search(query: str) -> list[dict]:
    """Hacker News Algolia: keyless, tech/science social signal."""
    try:
        r = requests.get("https://hn.algolia.com/api/v1/search_by_date",
                         params={"query": query, "tags": "story", "hitsPerPage": 10},
                         headers=UA, timeout=15)
        hits = r.json().get("hits", []) if r.status_code == 200 else []
    except Exception:
        return []
    return [{"title": h.get("title", ""), "url": h.get("url", "") or "",
             "domain": "news.ycombinator.com", "date": h.get("created_at", ""),
             "source": "hackernews", "points": h.get("points")}
            for h in hits if h.get("title")]


def groundish_rss(max_feeds: int = 103, per_feed: int = 8) -> list[dict]:
    return _cached("groundish", 900,
                   lambda: _groundish_rss_uncached(max_feeds, per_feed))


def _groundish_rss_uncached(max_feeds: int = 103, per_feed: int = 8) -> list[dict]:
    """groundish-news registry: 66 outlets / 103 feeds, MIT, pure stdlib.
    Threaded fetch, titles only, keeps RAM tiny."""
    try:
        import importlib.util
        from concurrent.futures import ThreadPoolExecutor
        spec = importlib.util.spec_from_file_location(
            "groundish_sources",
            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "groundish", "sources.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        feeds = [(s["name"], u) for s in mod.SOURCES for u in s["urls"]][:max_feeds]
    except Exception:
        return []

    def fetch(item):
        name, url = item
        try:
            feed = feedparser.parse(requests.get(url, headers=UA, timeout=8).content)
            return [{"title": e.get("title", ""), "url": e.get("link", ""),
                     "domain": name, "date": e.get("published", ""),
                     "source": "groundish-rss"} for e in feed.entries[:per_feed]]
        except Exception:
            return []

    out = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for rows in ex.map(fetch, feeds):
            out += rows
    return out


STOP = set("the a an and or of to in on for will be is are was were by with at from as it its this that".split())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 2]


def rank_and_dedup(question: str, articles: list[dict], top_k: int = 12) -> list[dict]:
    """TF-IDF cosine vs question + near-duplicate title removal. Pure python."""
    docs = [_tokens(a["title"]) for a in articles]
    df = Counter(t for d in docs for t in set(d))
    n = max(len(docs), 1)

    def vec(tokens):
        tf = Counter(tokens)
        return {t: (1 + math.log(c)) * math.log(1 + n / (1 + df.get(t, 0)))
                for t, c in tf.items()}

    qv = vec(_tokens(question))
    qnorm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
    scored = []
    for a, d in zip(articles, docs):
        dv = vec(d)
        dot = sum(qv.get(t, 0) * v for t, v in dv.items())
        norm = math.sqrt(sum(v * v for v in dv.values())) or 1.0
        scored.append({**a, "relevance": round(dot / (qnorm * norm), 3)})
    scored.sort(key=lambda x: -x["relevance"])
    kept, seen = [], []
    for a in scored:
        toks = set(_tokens(a["title"]))
        if any(toks and len(toks & s) / max(len(toks | s), 1) > 0.7 for s in seen):
            continue
        seen.append(toks)
        kept.append(a)
        if len(kept) >= top_k:
            break
    return kept


def extract_body(url: str, max_chars: int = 3000) -> str:
    try:
        from trafilatura import extract
        html = requests.get(url, headers=UA, timeout=15).text
        return (extract(html) or "")[:max_chars]
    except Exception:
        return ""


def capture(question: str, keywords: str | None = None) -> dict:
    """Full pipeline, designed to finish well inside the 3-hour window
    (target < 3 minutes). Returns evidence bundle for the LLM forecaster."""
    if keywords:
        kw = keywords
    else:
        # strip question scaffolding so search APIs get entities, not prose
        toks = [t for t in _tokens(question)
                if t not in ("many", "much", "before", "after", "during")]
        kw = " ".join(toks[:8]) or question
    articles = []
    articles += currents_search(kw)
    articles += guardian_search(kw)
    articles += tavily_search(kw)
    articles += exa_search(kw)
    articles += gnews_search(kw)
    articles += asknews_search(kw)  # dormant unless credits open
    articles += google_news_rss(kw)
    articles += hn_search(kw)
    time.sleep(5)  # respect GDELT rate limit
    articles += gdelt_search(kw)
    articles += curated_rss()
    articles += groundish_rss()
    ranked = [a for a in rank_and_dedup(question, articles) if a["relevance"] > 0.02]
    for a in ranked[:5]:
        if a["url"] and not a.get("summary"):
            a["body"] = extract_body(a["url"])
    return {"question": question, "articles": ranked,
            "polymarket": polymarket_search(kw)[:5]}


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "Federal Reserve interest rate decision"
    bundle = capture(q)
    print(json.dumps(bundle, indent=2, ensure_ascii=False)[:6000])
