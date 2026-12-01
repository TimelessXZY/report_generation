#!/usr/bin/env python3
"""Export all title-matched port articles plus concatenated paragraph text."""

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
JSONL_PATH = OUT_DIR / f"zaobao_port_articles_{STAMP}.jsonl"
CSV_PATH = OUT_DIR / f"zaobao_port_articles_{STAMP}.csv"
META_PATH = OUT_DIR / f"zaobao_port_articles_{STAMP}.meta.json"

PORT_TITLE_QUERY = {
    "bool": {
        "should": [
            {"match_phrase": {"title": "港口"}},
            {"match_phrase": {"title": "港务集团"}},
            {"match_phrase": {"title": "集装箱"}},
            {"match_phrase": {"title": "航运"}},
            {"match_phrase": {"title": "码头"}},
            {"match_phrase": {"title": "巴西班让"}},
            {"match_phrase": {"title": "新加坡港"}},
        ],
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


def scroll_articles():
    first = es(
        "/zaobao_articles/_search?scroll=2m",
        {
            "size": 200,
            "track_total_hits": True,
            "sort": [{"publish_date": "desc"}, {"id": "asc"}],
            "_source": [
                "id",
                "title",
                "publish_date",
                "url",
                "author",
                "url_cls",
                "paragraph_ids",
            ],
            "query": PORT_TITLE_QUERY,
        },
    )
    scroll_id = first["_scroll_id"]
    total = first["hits"]["total"]["value"]
    hits = list(first["hits"]["hits"])
    print(f"total articles to export: {total}", flush=True)
    while True:
        nxt = es("/_search/scroll", {"scroll": "2m", "scroll_id": scroll_id})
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
    return hits


def fetch_paragraphs(article_ids):
    """Return {article_id_str: [text, ...]} preserving paragraph order."""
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
            # Fallback scroll for unusually long articles in this chunk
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
            texts = []
            for p in paras:
                t = (p.get("text_str") or "").strip()
                if t:
                    texts.append(t)
            if aid in out:
                out[aid] = texts
        print(f"  paragraphs for articles {start + 1}-{min(start + chunk_size, len(ids))}", flush=True)
    return out


def main():
    t0 = time.time()
    article_hits = scroll_articles()
    articles = []
    seen = set()
    for h in article_hits:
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
        "query": "title match_phrase: 港口 / 港务集团 / 集装箱 / 航运 / 码头 / 巴西班让 / 新加坡港",
        "article_count": len(articles),
        "empty_body_count": empty_body,
        "jsonl": str(JSONL_PATH),
        "csv": str(CSV_PATH),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
