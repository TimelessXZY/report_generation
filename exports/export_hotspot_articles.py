#!/usr/bin/env python3
"""Export articles whose title or body mentions 热点事件 / 突发事件 / 重大事件."""

from __future__ import annotations

import csv
import json
import os
import time
import urllib.request
from pathlib import Path

ES = os.environ.get("ES_URL", "http://127.0.0.1:9201")
OUT_DIR = Path(os.environ.get("OUT_DIR", str(Path.home() / "Desktop"))).expanduser()
OUT_DIR.mkdir(parents=True, exist_ok=True)
STAMP = time.strftime("%Y%m%d")
JSONL_PATH = OUT_DIR / f"zaobao_hotspot_articles_{STAMP}.jsonl"
CSV_PATH = OUT_DIR / f"zaobao_hotspot_articles_{STAMP}.csv"
META_PATH = OUT_DIR / f"zaobao_hotspot_articles_{STAMP}.meta.json"

PHRASES = ["热点事件", "突发事件", "重大事件"]


def phrase_should(field: str):
    return {
        "bool": {
            "should": [{"match_phrase": {field: p}} for p in PHRASES],
            "minimum_should_match": 1,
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
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def collect_article_ids():
    ids = set()

    first = es(
        "/zaobao_paragraphs_new/_search?scroll=2m",
        {
            "size": 500,
            "track_total_hits": True,
            "_source": ["article_id"],
            "query": phrase_should("text_str"),
        },
    )
    scroll_id = first["_scroll_id"]
    total = first["hits"]["total"]["value"]
    hits = list(first["hits"]["hits"])
    print(f"matching paragraphs: {total}", flush=True)
    while True:
        for h in hits:
            aid = h.get("_source", {}).get("article_id")
            if aid is not None:
                ids.add(str(aid))
        nxt = es("/_search/scroll", {"scroll": "2m", "scroll_id": scroll_id})
        hits = nxt["hits"]["hits"]
        if not hits:
            break
        scroll_id = nxt.get("_scroll_id", scroll_id)
        print(f"  unique articles so far: {len(ids)}", flush=True)
    try:
        es("/_search/scroll", {"scroll_id": [scroll_id]}, method="DELETE")
    except Exception:
        pass

    title_hits = es(
        "/zaobao_articles/_search",
        {
            "size": 200,
            "track_total_hits": True,
            "_source": ["id"],
            "query": phrase_should("title"),
        },
    )
    for h in title_hits["hits"]["hits"]:
        src = h.get("_source") or {}
        ids.add(str(src.get("id") or h["_id"]))
    print(f"article ids after adding title hits: {len(ids)}", flush=True)
    return sorted(ids, key=lambda x: int(x) if x.isdigit() else x)


def fetch_articles(article_ids):
    articles = []
    seen = set()
    chunk_size = 100
    for start in range(0, len(article_ids), chunk_size):
        chunk = article_ids[start : start + chunk_size]
        res = es(
            "/zaobao_articles/_search",
            {
                "size": len(chunk),
                "_source": ["id", "title", "publish_date", "url", "author", "url_cls"],
                "query": {
                    "bool": {
                        "should": [
                            {"terms": {"id": chunk}},
                            {"terms": {"id": [int(x) for x in chunk if x.isdigit()]}},
                        ],
                        "minimum_should_match": 1,
                    }
                },
            },
        )
        for h in res["hits"]["hits"]:
            src = h["_source"]
            aid = str(src.get("id") or h["_id"])
            if aid in seen:
                continue
            seen.add(aid)
            articles.append(
                {
                    "id": aid,
                    "title": src.get("title") or "",
                    "publish_date": src.get("publish_date") or "",
                    "url": src.get("url") or "",
                    "author": src.get("author") or "",
                    "url_cls": src.get("url_cls") or "",
                }
            )
        print(
            f"  article metadata {start + 1}-{min(start + chunk_size, len(article_ids))}",
            flush=True,
        )
    articles.sort(key=lambda a: a.get("publish_date") or "", reverse=True)
    return articles


def fetch_paragraphs(article_ids):
    out = {str(i): [] for i in article_ids}
    chunk_size = 80
    ids = [str(i) for i in article_ids]
    for start in range(0, len(ids), chunk_size):
        chunk = ids[start : start + chunk_size]
        res = es(
            "/zaobao_paragraphs_new/_search",
            {
                "size": 5000,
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
                "/zaobao_paragraphs_new/_search?scroll=2m",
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
                nxt = es("/_search/scroll", {"scroll": "2m", "scroll_id": sid})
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
        print(f"  paragraphs for articles {start + 1}-{min(start + chunk_size, len(ids))}", flush=True)
    return out


def main():
    t0 = time.time()
    article_ids = collect_article_ids()
    articles = fetch_articles(article_ids)
    para_map = fetch_paragraphs([a["id"] for a in articles])
    empty_body = 0
    for a in articles:
        paras = para_map.get(a["id"], [])
        a["paragraph_count"] = len(paras)
        a["text"] = "\n".join(paras)
        if not a["text"]:
            empty_body += 1

    with JSONL_PATH.open("w", encoding="utf-8") as f:
        for a in articles:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "publish_date",
                "title",
                "url",
                "author",
                "url_cls",
                "paragraph_count",
                "text",
            ],
        )
        writer.writeheader()
        writer.writerows(articles)

    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "index": "zaobao_articles + zaobao_paragraphs_new",
        "query": "title or body match_phrase: 热点事件 / 突发事件 / 重大事件",
        "article_count": len(articles),
        "empty_body_count": empty_body,
        "jsonl": str(JSONL_PATH),
        "csv": str(CSV_PATH),
        "elapsed_sec": round(time.time() - t0, 1),
        "note": "These are articles that mention the phrases, not a labeled hot-event news desk. Many are about emergency response, media regulation, or 'hot-topic hype', not a single news event.",
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
