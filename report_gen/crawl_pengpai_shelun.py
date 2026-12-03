#!/usr/bin/env python3
"""
澎湃新闻「社论」栏目爬虫
nodeId = 25444  (https://www.thepaper.cn/list_25444)

翻页 API: POST /contentapi/nodeCont/getByNodeIdPortal
         payload: {nodeId, startTime, pageSize}
         返回: {code:200, data:{list, startTime, hasNext}}

用法:
    python crawl_pengpai_shelun.py                     # 默认爬 2000 篇
    python crawl_pengpai_shelun.py --target 3000       # 指定数量
    python crawl_pengpai_shelun.py --no-resume         # 重新开始
"""

import argparse
import json
import re
import time
import random
from datetime import datetime
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ── 配置 ──────────────────────────────────────────────────────────
NODE_ID      = 25444
LIST_URL     = "https://www.thepaper.cn/list_25444"
LIST_API     = "https://www.thepaper.cn/contentapi/nodeCont/getByNodeIdPortal"
DETAIL_URL   = "https://www.thepaper.cn/newsDetail_forward_{cont_id}"
PAGE_SIZE    = 20

PROXIES = {
    "http":  "http://10.229.18.30:8412",
    "https": "http://10.229.18.30:8412",
}
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept":          "text/html,application/xhtml+xml,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Referer":         "https://www.thepaper.cn/",
    "Origin":          "https://www.thepaper.cn",
}

# 请求间隔（秒）
LIST_INTERVAL   = (1.0, 2.0)   # 列表 API
DETAIL_INTERVAL = (1.5, 3.0)   # 文章详情页
# ─────────────────────────────────────────────────────────────────


def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=2,
                  status_forcelist=[429, 500, 502, 503, 504])
    s.mount("http://",  HTTPAdapter(max_retries=retry))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update(HEADERS)
    s.proxies.update(PROXIES)
    return s


def extract_next_data(html: str) -> dict:
    m = re.search(
        r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>',
        html, re.DOTALL
    )
    if not m:
        return {}
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return {}


def fetch_first_page(session: requests.Session) -> tuple[list, int, bool]:
    """获取第一页（SSR 预渲染数据）"""
    try:
        r = session.get(LIST_URL, timeout=20)
        r.raise_for_status()
        nd = extract_next_data(r.text)
        data = nd.get("props", {}).get("pageProps", {}).get("data", {})
        items = data.get("list", [])
        st    = data.get("startTime", 0)
        has_next = bool(data.get("hasNext", False))
        return items, st, has_next
    except Exception as e:
        print(f"[WARN] first page error: {e}")
        return [], 0, False


def fetch_next_page(session: requests.Session,
                    start_time: int) -> tuple[list, int, bool]:
    """调用翻页 API 获取下一页"""
    payload = {
        "nodeId":    NODE_ID,
        "startTime": start_time,
        "pageSize":  PAGE_SIZE,
    }
    try:
        r = session.post(
            LIST_API,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=20
        )
        r.raise_for_status()
        resp = r.json()
        if resp.get("code") != 200:
            print(f"[WARN] API code={resp.get('code')}")
            return [], 0, False
        data = resp.get("data", {})
        items    = data.get("list", [])
        st       = data.get("startTime", 0)
        has_next = bool(data.get("hasNext", False))
        return items, st, has_next
    except Exception as e:
        print(f"[WARN] fetch_next_page error: {e}")
        return [], 0, False


def clean_html(html_content: str) -> str:
    """去除 HTML 标签，保留纯文本"""
    text = re.sub(r'<img[^>]*/?>', '', html_content)
    text = re.sub(r'<[^>]+>', '', text)
    text = (text
            .replace('&nbsp;', ' ')
            .replace('&lt;',   '<')
            .replace('&gt;',   '>')
            .replace('&amp;',  '&')
            .replace('&quot;', '"')
            .replace('&#39;',  "'"))
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+',  ' ',   text)
    return text.strip()


def fetch_article(session: requests.Session, cont_id: str) -> dict | None:
    """获取单篇文章正文"""
    url = DETAIL_URL.format(cont_id=cont_id)
    try:
        r = session.get(url, timeout=25)
        if r.status_code != 200:
            return None
        nd = extract_next_data(r.text)
        cd = (
            nd.get("props", {})
              .get("pageProps", {})
              .get("detailData", {})
              .get("contentDetail", {})
        )
        if not cd:
            return None

        title        = cd.get("name",    "").strip()
        content_html = cd.get("content", "")
        summary      = cd.get("summary", "").strip()
        author       = cd.get("author",  "").strip()
        source       = cd.get("source",  "").strip()
        pub_time     = cd.get("pubTime", "").strip()
        ni           = cd.get("nodeInfo", {})
        tags         = [t.get("tag","") for t in cd.get("tagList", [])]

        content = clean_html(content_html)
        if len(content) < 200:   # 过滤空文章
            return None

        return {
            "contId":         cont_id,
            "url":            url,
            "title":          title,
            "summary":        summary,
            "author":         author,
            "source":         source,
            "pubTime":        pub_time,
            "nodeId":         ni.get("nodeId", ""),
            "nodeName":       ni.get("name",   ""),
            "tags":           tags,
            "content":        content,
            "content_length": len(content),
        }
    except Exception as e:
        print(f"[WARN] article {cont_id}: {e}")
        return None


def crawl(target: int, out_dir: Path, resume: bool = True) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path      = out_dir / "pengpai_shelun_raw.jsonl"
    progress_path = out_dir / "crawl_progress.json"

    session = make_session()

    # ── 加载进度 ─────────────────────────────────────────────────
    saved_ids:        set = set()
    start_time_cursor:int = 0

    if resume and out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                try:
                    saved_ids.add(json.loads(line)["contId"])
                except Exception:
                    pass
        print(f"[RESUME] {len(saved_ids)} articles already saved")

    if resume and progress_path.exists():
        with open(progress_path) as f:
            prog = json.load(f)
        start_time_cursor = prog.get("start_time_cursor", 0)
        print(f"[RESUME] startTime cursor = {start_time_cursor}")

    total = len(saved_ids)
    out_f = open(out_path, "a", encoding="utf-8")

    try:
        page = 0
        consecutive_empty = 0

        while total < target:
            # ── 获取列表 ─────────────────────────────────────────
            if page == 0 and start_time_cursor == 0:
                print(f"\n[Page 0] Fetching first page (SSR)...")
                items, next_st, has_next = fetch_first_page(session)
            else:
                cursor = start_time_cursor
                print(f"\n[Page {page}] cursor={cursor}  total={total}/{target}")
                items, next_st, has_next = fetch_next_page(session, cursor)

            if not items:
                consecutive_empty += 1
                print(f"[WARN] Empty ({consecutive_empty}/3)")
                if consecutive_empty >= 3:
                    print("[STOP] 3 consecutive empty pages")
                    break
                time.sleep(8)
                continue

            consecutive_empty = 0
            new_in_page = 0

            # ── 逐篇抓取 ─────────────────────────────────────────
            for item in items:
                cont_id = item.get("contId", "")
                if not cont_id or cont_id in saved_ids:
                    continue

                time.sleep(random.uniform(*DETAIL_INTERVAL))

                article = fetch_article(session, cont_id)
                if article:
                    out_f.write(json.dumps(article, ensure_ascii=False) + "\n")
                    out_f.flush()
                    saved_ids.add(cont_id)
                    total        += 1
                    new_in_page  += 1
                    print(f"  ✓ [{total:4d}] {article['title'][:52]:52s} "
                          f"({article['content_length']:5d}字)")
                else:
                    print(f"  ✗ skip {cont_id}")

                if total >= target:
                    break

            print(f"[Page {page}] new={new_in_page}  total={total}  hasNext={has_next}")

            if not has_next:
                print("[INFO] Reached end of channel")
                break

            # 更新 cursor & 保存进度
            start_time_cursor = next_st
            with open(progress_path, "w") as f:
                json.dump({
                    "start_time_cursor": start_time_cursor,
                    "total_fetched":     total,
                    "updated":           datetime.now().isoformat(),
                }, f, ensure_ascii=False, indent=2)

            page += 1
            time.sleep(random.uniform(*LIST_INTERVAL))

    finally:
        out_f.close()

    print(f"\n{'='*50}")
    print(f"[DONE] Total articles saved: {total}")
    print(f"[DONE] File: {out_path}")
    return total


# ── SFT 数据构建 ──────────────────────────────────────────────────
SFT_SYSTEM = (
    "你是一位资深的时事评论员，专门撰写澎湃新闻风格的社论。"
    "请根据提供的核心议题和背景素材，写一篇高质量的社论文章。"
    "要求：语气克制理性，论证有力，从具体事件切入，逐步扩展到制度或社会层面，"
    "给出明确的价值判断和建议，结尾有超越具体事件的警示或倡导。"
)

def build_sft_data(raw_path: Path, sft_path: Path,
                   min_len: int = 400, max_len: int = 5000):
    """
    从原始爬取数据构建 LLaMA-Factory 格式的 SFT 训练集
    格式（alpaca style）:
    {
        "instruction": "...",
        "input": "...",
        "output": "..."
    }
    """
    if not raw_path.exists():
        print(f"[ERROR] {raw_path} not found")
        return

    records = []
    skipped = 0

    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            try:
                art = json.loads(line.strip())
            except Exception:
                continue

            content = art.get("content", "").strip()
            title   = art.get("title",   "").strip()
            summary = art.get("summary", "").strip()

            if not content or not title:
                skipped += 1
                continue
            if len(content) < min_len or len(content) > max_len:
                skipped += 1
                continue

            # 清理标题中的【社论】前缀，提取干净标题
            clean_title = re.sub(r'^【[^】]*】\s*', '', title).strip()
            if not clean_title:
                clean_title = title

            # instruction: 给出写作要求
            instruction = (
                f"请根据以下议题，写一篇澎湃新闻风格的社论文章。\n"
                f"议题：{clean_title}"
            )

            # input: 提供摘要作为辅助信息（如果有的话）
            inp = ""
            if summary and len(summary) > 20:
                inp = f"参考摘要：{summary}"

            # output: 完整社论正文（去掉标题行，只保留正文）
            # 有时正文开头会重复标题，去掉
            output = content
            if output.startswith(title) or output.startswith(clean_title):
                output = output[len(title):].lstrip()

            records.append({
                "instruction": instruction,
                "input":       inp,
                "output":      output,
            })

    # 写出 JSON 数组（LLaMA-Factory 标准格式）
    with open(sft_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"\n[SFT] Built {len(records)} training pairs")
    print(f"[SFT] Skipped {skipped} (too short/long/empty)")
    print(f"[SFT] Saved to: {sft_path}")

    # 打印示例
    if records:
        ex = records[0]
        print(f"\n[SFT EXAMPLE]")
        print(f"  instruction: {ex['instruction'][:80]}")
        print(f"  input:       {ex['input'][:60]}")
        print(f"  output:      {ex['output'][:100]}...")


def main():
    parser = argparse.ArgumentParser(description="澎湃社论爬虫 + SFT 数据构建")
    parser.add_argument("--target",    type=int, default=2000,
                        help="爬取目标数量（默认 2000）")
    parser.add_argument("--out",       type=str,
                        default="/mnt/dolphinfs/ssd_pool/docker/user/"
                                "hadoop-hlsc02-3a/3A/multimodal/xiaozhiyou/"
                                "report_gen/pengpai_shelun",
                        help="输出目录")
    parser.add_argument("--no-resume", action="store_true",
                        help="重新开始，不继续上次进度")
    parser.add_argument("--sft-only",  action="store_true",
                        help="只构建 SFT 数据，不爬取")
    parser.add_argument("--min-len",   type=int, default=400,
                        help="SFT 最短正文字数（默认 400）")
    parser.add_argument("--max-len",   type=int, default=5000,
                        help="SFT 最长正文字数（默认 5000）")
    args = parser.parse_args()

    out_dir  = Path(args.out)
    raw_path = out_dir / "pengpai_shelun_raw.jsonl"
    sft_path = out_dir / "pengpai_shelun_sft.json"

    if not args.sft_only:
        print(f"[CONFIG] Target : {args.target} articles")
        print(f"[CONFIG] NodeId : {NODE_ID}  (澎湃社论)")
        print(f"[CONFIG] Output : {out_dir}")
        print(f"[CONFIG] Resume : {not args.no_resume}")
        print()
        crawl(args.target, out_dir, resume=not args.no_resume)

    # 爬完后自动构建 SFT 数据
    if raw_path.exists():
        build_sft_data(raw_path, sft_path,
                       min_len=args.min_len,
                       max_len=args.max_len)
    else:
        print(f"[SKIP] {raw_path} not found, skip SFT building")


if __name__ == "__main__":
    main()
