#!/usr/bin/env python3
"""
逆向生成无风格结构化 JSON 草稿
输入：pengpai_shelun_raw.jsonl（1205 篇澎湃社论）
输出：pengpai_shelun_with_draft.jsonl（原字段 + draft 字段）

draft 字段格式：
{
  "topic": "一句话核心议题",
  "sections": [
    {"id": 1, "function": "事件引入", "draft": "中性陈述句..."},
    ...
  ]
}

用法：
    python gen_draft.py                    # 处理全部 1205 篇
    python gen_draft.py --limit 5          # 只处理前 5 篇（测试）
    python gen_draft.py --workers 5        # 并发数（默认 5）
"""

import argparse
import json
import time
import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

# ── 配置 ──────────────────────────────────────────────────────────────────────
HERE        = Path(__file__).resolve().parent
API_URL     = "https://aigc.sankuai.com/v1/openai/native/chat/completions"
KEY         = "2004071097641320529"
MODEL       = "gpt-5.5"
PROXIES     = {"http": "http://10.229.18.30:8412", "https": "http://10.229.18.30:8412"}

INPUT_FILE  = HERE / "pengpai_shelun" / "pengpai_shelun_raw.jsonl"
OUTPUT_FILE = HERE / "pengpai_shelun" / "pengpai_shelun_with_draft.jsonl"
FAILED_FILE = HERE / "pengpai_shelun" / "draft_failed.jsonl"

MAX_RETRIES = 3
RETRY_DELAY = 5
# ─────────────────────────────────────────────────────────────────────────────

DESTYLE_SYSTEM = ""  # gpt-5.5 system role 暂不使用

DESTYLE_PROMPT = """请将以下社论转化为结构化写作草稿，去除风格和评价词，保留核心事实，输出 JSON（不要有说明文字）：
格式：{{"topic":"一句话议题","sections":[{{"id":1,"function":"事件引入","draft":"中性陈述"}},...]}}
功能标签可选：事件引入/背景铺垫/问题分析/原因归因/案例举证/对比分析/政策解读/建议倡议/展望结语
要求：4-7个section，每段draft 30-90字，去除排比反问评价词，保留具体数字机构政策名称

原文：
{article}"""


def call_api(article: str) -> dict | None:
    """调用 GPT-5.5，返回解析后的 draft dict；全部失败返回 None"""
    prompt = DESTYLE_PROMPT.format(article=article)
    headers = {
        "Authorization": f"Bearer {KEY}",
        "Content-Type": "application/json",
    }
    # gpt-5.5 不支持 temperature != 1，不支持 response_format，直接 user only
    messages = [{"role": "user", "content": prompt}]
    if DESTYLE_SYSTEM:
        messages = [{"role": "system", "content": DESTYLE_SYSTEM}] + messages

    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 1200,
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(
                API_URL, headers=headers, json=payload,
                proxies=PROXIES, timeout=60
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"].strip()

            # 清理可能的 markdown 代码块包裹
            if raw.startswith("```"):
                lines = raw.split("\n")
                # 去掉第一行（```json 或 ```）和最后一行（```）
                end = -1 if lines[-1].strip() == "```" else len(lines)
                raw = "\n".join(lines[1:end]).strip()

            draft = json.loads(raw)

            # 校验结构
            if not isinstance(draft.get("topic"), str) or not draft["topic"].strip():
                raise ValueError("topic 字段缺失或为空")
            sections = draft.get("sections", [])
            if not isinstance(sections, list) or len(sections) < 2:
                raise ValueError(f"sections 数量不足：{len(sections)}")
            for s in sections:
                if not isinstance(s.get("draft"), str) or len(s["draft"].strip()) < 5:
                    raise ValueError(f"section id={s.get('id')} draft 为空或过短")
                if not s.get("function"):
                    raise ValueError(f"section id={s.get('id')} function 缺失")

            return draft

        except json.JSONDecodeError as e:
            print(f"    [JSONError attempt {attempt}/{MAX_RETRIES}] {e}")
        except ValueError as e:
            print(f"    [ValidateError attempt {attempt}/{MAX_RETRIES}] {e}")
        except requests.RequestException as e:
            print(f"    [APIError attempt {attempt}/{MAX_RETRIES}] {e}")
        except Exception as e:
            print(f"    [Unknown attempt {attempt}/{MAX_RETRIES}] {type(e).__name__}: {e}")

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAY * attempt)

    return None


def load_done_ids(output_file: Path) -> set:
    """读取已处理的 contId，支持断点续跑"""
    done = set()
    if output_file.exists():
        with open(output_file, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["contId"])
                except Exception:
                    pass
    return done


def process_one(article_obj: dict) -> tuple:
    """处理单篇，返回 (contId, draft_or_None, article_obj)"""
    draft = call_api(article_obj["content"])
    return article_obj["contId"], draft, article_obj


def main():
    parser = argparse.ArgumentParser(description="澎湃社论逆向去风格化")
    parser.add_argument("--limit",   type=int, default=0,
                        help="只处理前 N 篇（0=全部）")
    parser.add_argument("--start",   type=int, default=0,
                        help="从第 N 篇开始（0-indexed）")
    parser.add_argument("--workers", type=int, default=5,
                        help="并发线程数（默认 5）")
    args = parser.parse_args()

    # 读取原始数据
    print(f"[INFO] 读取: {INPUT_FILE}")
    with open(INPUT_FILE, encoding="utf-8") as f:
        all_articles = [json.loads(l) for l in f]
    print(f"[INFO] 总篇数: {len(all_articles)}")

    articles = all_articles[args.start:]
    if args.limit > 0:
        articles = articles[:args.limit]

    # 断点续跑
    done_ids = load_done_ids(OUTPUT_FILE)
    todo = [a for a in articles if a["contId"] not in done_ids]
    print(f"[INFO] 已完成: {len(done_ids)}  跳过: {len(articles)-len(todo)}  "
          f"待处理: {len(todo)}  并发: {args.workers}")

    if not todo:
        print("[INFO] 全部已完成！")
        return

    out_f  = open(OUTPUT_FILE, "a", encoding="utf-8")
    fail_f = open(FAILED_FILE, "a", encoding="utf-8")

    ok, fail = 0, 0
    t0 = time.time()

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(process_one, a): a for a in todo}
            for future in as_completed(futures):
                try:
                    cont_id, draft, art = future.result()
                except Exception as e:
                    fail += 1
                    print(f"[THREAD ERROR] {e}")
                    continue

                done_n = ok + fail + 1
                elapsed = time.time() - t0
                eta = elapsed / done_n * (len(todo) - done_n) if done_n < len(todo) else 0

                if draft is not None:
                    out_obj = dict(art)
                    out_obj["draft"] = draft
                    out_f.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
                    out_f.flush()
                    ok += 1
                    n_sec = len(draft.get("sections", []))
                    print(f"  ✓ [{done_n:4d}/{len(todo)}] {art['title'][:42]:42s} "
                          f"secs={n_sec}  ETA={eta/60:.1f}m")
                else:
                    fail_f.write(json.dumps(
                        {"contId": cont_id, "title": art["title"]},
                        ensure_ascii=False
                    ) + "\n")
                    fail_f.flush()
                    fail += 1
                    print(f"  ✗ [{done_n:4d}/{len(todo)}] FAIL {art['title'][:42]}")
    finally:
        out_f.close()
        fail_f.close()

    total_t = time.time() - t0
    print(f"\n{'='*55}")
    print(f"[DONE] 成功={ok}  失败={fail}  用时={total_t/60:.1f}min")
    print(f"[OUT]  {OUTPUT_FILE}")
    if fail:
        print(f"[FAIL] {FAILED_FILE}")


if __name__ == "__main__":
    main()
