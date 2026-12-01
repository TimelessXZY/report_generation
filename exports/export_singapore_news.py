#!/usr/bin/env python3
"""Export Singapore current-affairs / society news as a historical hotspot corpus."""

from __future__ import annotations

import csv
import json
import os
import time
import urllib.request
from pathlib import Path

ES = os.environ.get("ES_URL", "http://127.0.0.1:9201")
_desktop = Path.home() / "Desktop"
OUT_DIR = Path(os.environ.get("OUT_DIR", str(_desktop if _desktop.exists() else Path.home()))).expanduser()
OUT_DIR.mkdir(parents=True, exist_ok=True)
STAMP = time.strftime("%Y%m%d")
LIMIT = int(os.environ.get("MAX_DOCS", "0") or 0)
# 默认只要 2025 年及以后（约 6700 篇）。若要 2024 起，设 FROM_DATE=2024-01-01。
FROM_DATE = os.environ.get("FROM_DATE", "2025-01-01")
TO_DATE = os.environ.get("TO_DATE", "")
JSONL_PATH = OUT_DIR / f"zaobao_singapore_news_{STAMP}.jsonl"
CSV_PATH = OUT_DIR / f"zaobao_singapore_news_{STAMP}.csv"
CATALOG_PATH = OUT_DIR / f"zaobao_singapore_news_{STAMP}_目录.csv"
META_PATH = OUT_DIR / f"zaobao_singapore_news_{STAMP}.meta.json"

# 新加坡时政/社会新闻：新闻频道 + 即时新闻 + 本地时政专题。
# 排除财经、副刊、娱乐、体育、论坛评论。
_SG_CHANNEL = {
    "bool": {
        "should": [
            {"term": {"url_cls": "news/singapore"}},
            {"term": {"url_cls": "realtime/singapore"}},
            {"term": {"url_cls": "znews/singapore"}},
            {"wildcard": {"url": "*/news/singapore/*"}},
            {"wildcard": {"url": "*/realtime/singapore/*"}},
            {"wildcard": {"url": "*/znews/singapore/*"}},
            {"prefix": {"url_cls": "special/report/singapore"}},
            {"prefix": {"url_cls": "zpolitics"}},
        ],
        "minimum_should_match": 1,
        "must_not": [
            {"wildcard": {"url": "*entertainment*"}},
            {"wildcard": {"url": "*sports*"}},
            {"wildcard": {"url": "*lifestyle*"}},
            {"wildcard": {"url": "*finance*"}},
            {"prefix": {"url_cls": "finance"}},
            {"prefix": {"url_cls": "lifestyle"}},
            {"prefix": {"url_cls": "news/fukan"}},
            {"prefix": {"url_cls": "forum"}},
            {"prefix": {"url_cls": "news/sports"}},
            {"prefix": {"url_cls": "entertainment"}},
            {"wildcard": {"url_cls": "*chinese-new-year*"}},
            {"wildcard": {"url_cls": "*seagames*"}},
            {"wildcard": {"url_cls": "*xmas*"}},
            {"wildcard": {"url_cls": "*zbhappyread*"}},
        ],
    }
}
_date_range = {"gte": FROM_DATE}
if TO_DATE:
    _date_range["lte"] = TO_DATE
SG_NEWS_QUERY = {
    "bool": {
        "must": [
            _SG_CHANNEL,
            {"range": {"publish_date": _date_range}},
        ]
    }
}


def es(path: str, body=None, method: str = "GET"):
    url = ES + path
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method=method if data is None else "POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.load(resp)


def channel_of(url: str, url_cls: str) -> str:
    u = (url or "").lower()
    c = (url_cls or "").lower()
    if "/realtime/singapore" in u or c == "realtime/singapore":
        return "新加坡即时"
    if "/news/singapore" in u or c == "news/singapore":
        return "新加坡新闻"
    if "/znews/singapore" in u or c == "znews/singapore":
        return "新加坡新闻"
    if c.startswith("zpolitics") or "politic" in c or "/ge/" in c or "budget" in c:
        return "新加坡时政专题"
    return url_cls or "新加坡其他"


def scroll_articles():
    first = es(
        "/zaobao_articles/_search?scroll=5m",
        {
            "size": 500,
            "track_total_hits": True,
            "sort": [{"publish_date": "desc"}, {"id": "asc"}],
            "_source": ["id", "title", "publish_date", "url", "author", "url_cls"],
            "query": SG_NEWS_QUERY,
        },
    )
    scroll_id = first["_scroll_id"]
    total = first["hits"]["total"]["value"]
    hits = list(first["hits"]["hits"])
    print(f"total articles to export: {total}", flush=True)
    if LIMIT:
        print(f"MAX_DOCS={LIMIT}, will stop early", flush=True)
    while True:
        if LIMIT and len(hits) >= LIMIT:
            hits = hits[:LIMIT]
            break
        nxt = es("/_search/scroll", {"scroll": "5m", "scroll_id": scroll_id})
        batch = nxt["hits"]["hits"]
        if not batch:
            break
        hits.extend(batch)
        scroll_id = nxt.get("_scroll_id", scroll_id)
        print(f"  fetched articles {len(hits)}/{total}", flush=True)
    try:
        es("/_search/scroll", {"scroll_id": [scroll_id]}, method="DELETE")
    except Exception:
        pass
    return hits, total


def fetch_paragraphs(article_ids):
    out = {str(i): [] for i in article_ids}
    chunk_size = 150
    ids = [str(i) for i in article_ids]
    for start in range(0, len(ids), chunk_size):
        chunk = ids[start : start + chunk_size]
        res = es(
            "/zaobao_paragraphs_new/_search",
            {
                "size": 8000,
                "track_total_hits": True,
                "sort": [{"id": "asc"}],
                "_source": ["id", "article_id", "text_str", "paragraph_index"],
                "query": {
                    "bool": {
                        "should": [
                            {"terms": {"article_id": chunk}},
                            {"terms": {"article_id": [int(x) for x in chunk if x.isdigit()]}},
                        ],
                        "minimum_should_match": 1,
                    }
                },
            },
        )
        total = res["hits"]["total"]["value"]
        hits = res["hits"]["hits"]
        if total > len(hits):
            scroll = es(
                "/zaobao_paragraphs_new/_search?scroll=5m",
                {
                    "size": 1000,
                    "sort": [{"id": "asc"}],
                    "_source": ["id", "article_id", "text_str", "paragraph_index"],
                    "query": {
                        "bool": {
                            "should": [
                                {"terms": {"article_id": chunk}},
                                {
                                    "terms": {
                                        "article_id": [int(x) for x in chunk if x.isdigit()]
                                    }
                                },
                            ],
                            "minimum_should_match": 1,
                        }
                    },
                },
            )
            sid = scroll["_scroll_id"]
            hits = list(scroll["hits"]["hits"])
            while True:
                nxt = es("/_search/scroll", {"scroll": "5m", "scroll_id": sid})
                batch = nxt["hits"]["hits"]
                if not batch:
                    break
                hits.extend(batch)
                sid = nxt.get("_scroll_id", sid)
            try:
                es("/_search/scroll", {"scroll_id": [sid]}, method="DELETE")
            except Exception:
                pass

        grouped = {}
        for h in hits:
            src = h["_source"]
            aid = str(src.get("article_id") or "")
            grouped.setdefault(aid, []).append(src)
        for aid, paras in grouped.items():
            paras.sort(
                key=lambda p: (
                    p.get("paragraph_index") is None,
                    p.get("paragraph_index") if p.get("paragraph_index") is not None else 0,
                    str(p.get("id") or ""),
                )
            )
            texts = [(p.get("text_str") or "").strip() for p in paras]
            if aid in out:
                out[aid] = [t for t in texts if t]
        print(f"  paragraphs for articles {start + 1}-{min(start + chunk_size, len(ids))}/{len(ids)}", flush=True)
    return out


def main():
    t0 = time.time()
    article_hits, index_total = scroll_articles()
    articles = []
    seen = set()
    for h in article_hits:
        src = h["_source"]
        aid = str(src.get("id") or h["_id"])
        if aid in seen:
            continue
        seen.add(aid)
        url = src.get("url") or ""
        url_cls = src.get("url_cls") or ""
        articles.append(
            {
                "id": aid,
                "title": src.get("title") or "",
                "publish_date": src.get("publish_date") or "",
                "url": url,
                "author": src.get("author") or "",
                "url_cls": url_cls,
                "channel": channel_of(url, url_cls),
            }
        )

    para_map = fetch_paragraphs([a["id"] for a in articles])
    empty_body = 0
    for a in articles:
        paras = para_map.get(a["id"], [])
        a["paragraph_count"] = len(paras)
        a["text"] = "\n".join(paras)
        if not a["text"]:
            empty_body += 1

    fields_full = [
        "id",
        "publish_date",
        "channel",
        "title",
        "url",
        "author",
        "url_cls",
        "paragraph_count",
        "text",
    ]
    fields_catalog = [f for f in fields_full if f != "text"]

    with JSONL_PATH.open("w", encoding="utf-8") as f:
        for a in articles:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields_full)
        writer.writeheader()
        writer.writerows(articles)

    with CATALOG_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields_catalog)
        writer.writeheader()
        for a in articles:
            writer.writerow({k: a[k] for k in fields_catalog})

    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "index": "zaobao_articles + zaobao_paragraphs_new",
        "query": "Singapore news/realtime/znews + local political specials; exclude finance/lifestyle/forum/fukan/sports/entertainment",
        "from_date": FROM_DATE,
        "to_date": TO_DATE or None,
        "index_match_total": index_total,
        "article_count": len(articles),
        "empty_body_count": empty_body,
        "jsonl": str(JSONL_PATH),
        "csv": str(CSV_PATH),
        "catalog_csv": str(CATALOG_PATH),
        "elapsed_sec": round(time.time() - t0, 1),
        "note": "This is Singapore current-affairs/society news, not phrase-matched 热点事件. Full-text CSV may be too large for Excel; use 目录.csv for titles or JSONL for the body.",
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
