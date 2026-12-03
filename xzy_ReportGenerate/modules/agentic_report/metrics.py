#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单次运行量化报告：过程指标 + 终稿指标。

设计原则：
- 每次只跑一版，自动落盘 metrics.json / metrics.md，便于纵向对比历史 run。
- 不依赖第二次对照跑；多样性默认用字符 bigram Jaccard（轻量、可复现）。
- 可选传入 SentenceTransformer，用余弦相似度替换文本相似度。
"""

from __future__ import annotations

import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from modules.agentic_report.models import Claim, DebateMove, FactVerdict, GameResult

NUMBER_RE = re.compile(
    r"(?:\d{1,3}(?:,\d{3})+)(?:\.\d+)?|"  # 千分位大数
    r"\d+(?:\.\d+)?(?:%|％|万|亿)|"  # 带单位/百分号
    r"(?:1万|一万|三倍|五年|23个|1亿)"  # 常见政策数字短语
)
ENTITY_HINT_RE = re.compile(
    r"(?:AI\.SG|全国人工智能策略(?:2\.0)?|全国人工智能核心|"
    r"新加坡国立研究基金会|国际数据公司|IDC|"
    r"[A-Z]{2,}(?:\.[A-Z0-9]+)?)"
)
CAUTIOUS_RE = re.compile(
    r"可能|或将|有待|尚需|据报道|据悉|预计|未必|仍存|风险|不确定|有限"
)
ABSOLUTE_RE = re.compile(
    r"必将|已经证明|毫无疑问|必然|一定能|彻底解决|绝对"
)
SECTION_RE = re.compile(r"^#{1,3}\s+.+$", re.M)


def _strip_report_meta(text: str) -> str:
    """去掉标题/生成时间等元信息，避免可追溯率被时间戳污染。"""
    lines = []
    for i, line in enumerate((text or "").splitlines()):
        if i < 8 and re.search(r"生成时间|早报段落|关于[「\"“]", line):
            continue
        if re.fullmatch(r"\d{4}[-_/]\d{2}[-_/]\d{2}.*", line.strip()):
            continue
        lines.append(line)
    return "\n".join(lines)


def _char_bigrams(text: str) -> set:
    s = re.sub(r"\s+", "", text or "")
    if len(s) < 2:
        return set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _jaccard(a: str, b: str) -> float:
    sa, sb = _char_bigrams(a), _char_bigrams(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _mean(xs: Sequence[float]) -> Optional[float]:
    return float(statistics.mean(xs)) if xs else None


def _std(xs: Sequence[float]) -> Optional[float]:
    if len(xs) < 2:
        return 0.0 if xs else None
    return float(statistics.pstdev(xs))


def _pairwise_sims(
    texts: Sequence[str],
    embedder: Any = None,
) -> List[float]:
    n = len(texts)
    if n < 2:
        return []
    if embedder is not None:
        try:
            import numpy as np

            vecs = embedder.encode(list(texts), normalize_embeddings=True)
            sims: List[float] = []
            for i in range(n):
                for j in range(i + 1, n):
                    sims.append(float(np.dot(vecs[i], vecs[j])))
            return sims
        except Exception:
            pass
    sims = []
    for i in range(n):
        for j in range(i + 1, n):
            sims.append(_jaccard(texts[i], texts[j]))
    return sims


def _as_claim_dicts(claims: Sequence[Union[Claim, dict]]) -> List[dict]:
    out = []
    for c in claims:
        if isinstance(c, Claim):
            out.append(
                {
                    "id": c.id,
                    "cluster_id": c.cluster_id,
                    "role": c.role,
                    "title": c.title,
                    "explanation": c.explanation,
                    "stance": c.stance,
                    "confidence": c.confidence,
                    "evidence_refs": [
                        {
                            "paragraph_id": e.paragraph_id,
                            "article_id": e.article_id,
                            "text": e.text,
                            "score": e.score,
                        }
                        for e in c.evidence_refs
                    ],
                }
            )
        else:
            out.append(c)
    return out


def _as_verdict_dicts(verdicts: Sequence[Union[FactVerdict, dict]]) -> List[dict]:
    out = []
    for v in verdicts:
        if isinstance(v, FactVerdict):
            out.append(
                {
                    "claim_id": v.claim_id,
                    "supported": v.supported,
                    "score": v.score,
                    "issues": v.issues,
                    "band": v.band,
                    "judge_a_support": v.judge_a_support,
                    "judge_b_support": v.judge_b_support,
                }
            )
        else:
            out.append(v)
    return out


def _as_move_dicts(moves: Sequence[Union[DebateMove, dict]]) -> List[dict]:
    out = []
    for m in moves:
        if isinstance(m, DebateMove):
            out.append(
                {
                    "round_id": m.round_id,
                    "role": m.role,
                    "action": m.action,
                    "content": m.content,
                    "target_claim_id": m.target_claim_id,
                }
            )
        else:
            out.append(m)
    return out


def _claim_text(c: dict) -> str:
    return f"{c.get('title', '')}。{c.get('explanation', '')}".strip()


def _evidence_corpus(claims: Sequence[dict]) -> str:
    chunks = []
    for c in claims:
        for e in c.get("evidence_refs") or []:
            chunks.append(e.get("text") or "")
    return "\n".join(chunks)


def _extract_tokens(text: str) -> List[str]:
    nums = [m.group(0) for m in NUMBER_RE.finditer(text or "")]
    ents = [m.group(0) for m in ENTITY_HINT_RE.finditer(text or "")]
    cleaned = []
    for t in nums + ents:
        t = t.strip()
        if not t:
            continue
        # 过滤纯年份/短序号噪声（保留带单位数字）
        if re.fullmatch(r"20\d{2}", t):
            continue
        cleaned.append(t)
    seen = set()
    out = []
    for t in cleaned:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _traceability(source_text: str, evidence_text: str) -> Dict[str, Any]:
    tokens = _extract_tokens(_strip_report_meta(source_text))
    if not tokens:
        return {
            "token_count": 0,
            "hit_count": 0,
            "rate": None,
            "misses": [],
        }
    corpus = evidence_text or ""
    hits = [t for t in tokens if t in corpus]
    misses = [t for t in tokens if t not in corpus]
    return {
        "token_count": len(tokens),
        "hit_count": len(hits),
        "rate": len(hits) / len(tokens),
        "misses": misses[:20],
    }


def _parse_claim_id_from_challenge(content: str) -> Optional[str]:
    """从「针对 xxx：」类质询文案解析 claim_id。"""
    m = re.search(r"针对\s+([A-Za-z0-9_]+)", content or "")
    return m.group(1) if m else None


def compute_process_metrics(
    claims: Sequence[Union[Claim, dict]],
    fact_verdicts: Sequence[Union[FactVerdict, dict]],
    debate_moves: Sequence[Union[DebateMove, dict]],
    embedder: Any = None,
) -> Dict[str, Any]:
    claims_d = _as_claim_dicts(claims)
    verdicts_d = _as_verdict_dicts(fact_verdicts)
    moves_d = _as_move_dicts(debate_moves)

    roles = [c.get("role") for c in claims_d]
    stances = [c.get("stance") for c in claims_d]
    role_counts: Dict[str, int] = {}
    stance_counts: Dict[str, int] = {}
    for r in roles:
        role_counts[r or "unknown"] = role_counts.get(r or "unknown", 0) + 1
    for s in stances:
        stance_counts[s or "unknown"] = stance_counts.get(s or "unknown", 0) + 1

    texts = [_claim_text(c) for c in claims_d]
    all_sims = _pairwise_sims(texts, embedder=embedder)

    # 预构建 (i,j)->sim，避免手写上三角下标出错
    pair_sim: Dict[Tuple[int, int], float] = {}
    k = 0
    for i in range(len(claims_d)):
        for j in range(i + 1, len(claims_d)):
            if all_sims:
                pair_sim[(i, j)] = all_sims[k]
                k += 1
            else:
                pair_sim[(i, j)] = _jaccard(texts[i], texts[j])

    cross_role_sims: List[float] = []
    same_role_sims: List[float] = []
    for (i, j), sim in pair_sim.items():
        if claims_d[i].get("role") == claims_d[j].get("role"):
            same_role_sims.append(sim)
        else:
            cross_role_sims.append(sim)

    scores = [float(v.get("score") or 0.0) for v in verdicts_d]
    bands: Dict[str, int] = {"pass": 0, "conditional": 0, "reject": 0, "unknown": 0}
    sa_sb_gaps: List[float] = []
    for v in verdicts_d:
        band = v.get("band") or "unknown"
        if band not in bands:
            bands[band] = 0
        bands[band] = bands.get(band, 0) + 1
        sa, sb = v.get("judge_a_support"), v.get("judge_b_support")
        if sa is not None and sb is not None:
            sa_sb_gaps.append(abs(float(sa) - float(sb)))

    challenges = [m for m in moves_d if m.get("action") == "challenge"]
    revises = [m for m in moves_d if m.get("action") == "revise"]

    # 质询→修订响应：按 claim_id 对齐，算内容重叠
    revise_by_claim: Dict[str, List[str]] = {}
    for m in revises:
        cid = m.get("target_claim_id")
        if cid:
            revise_by_claim.setdefault(cid, []).append(m.get("content") or "")

    response_sims: List[float] = []
    challenged_ids = set()
    for m in challenges:
        cid = m.get("target_claim_id") or _parse_claim_id_from_challenge(m.get("content") or "")
        if not cid:
            continue
        challenged_ids.add(cid)
        revs = revise_by_claim.get(cid) or []
        if not revs:
            response_sims.append(0.0)
            continue
        response_sims.append(max(_jaccard(m.get("content") or "", r) for r in revs))

    evidence_text = _evidence_corpus(claims_d)
    claim_trace = _traceability("\n".join(texts), evidence_text)

    return {
        "n_claims": len(claims_d),
        "n_roles": len(role_counts),
        "role_counts": role_counts,
        "stance_counts": stance_counts,
        "claim_similarity": {
            "method": "embedding_cosine" if embedder is not None else "char_bigram_jaccard",
            "pairwise_mean": _mean(all_sims),
            "pairwise_max": max(all_sims) if all_sims else None,
            "cross_role_mean": _mean(cross_role_sims),
            "same_role_mean": _mean(same_role_sims),
            "n_pairs": len(all_sims),
        },
        "fact_judge": {
            "n_verdicts": len(verdicts_d),
            "score_mean": _mean(scores),
            "score_std": _std(scores),
            "band_counts": bands,
            "supported_rate": (
                sum(1 for v in verdicts_d if v.get("supported")) / len(verdicts_d)
                if verdicts_d
                else None
            ),
            "sa_sb_gap_mean": _mean(sa_sb_gaps),
            "sa_sb_gap_n": len(sa_sb_gaps),
        },
        "debate": {
            "n_challenge": len(challenges),
            "n_revise": len(revises),
            "n_challenged_claims": len(challenged_ids),
            "revise_coverage": (
                sum(1 for cid in challenged_ids if revise_by_claim.get(cid))
                / len(challenged_ids)
                if challenged_ids
                else None
            ),
            "challenge_revise_overlap_mean": _mean(response_sims),
        },
        "claim_evidence_traceability": claim_trace,
    }


def compute_report_metrics(
    report_text: str,
    evidence_text: str = "",
    embedder: Any = None,
) -> Dict[str, Any]:
    text = report_text or ""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sections = SECTION_RE.findall(text)
    # 去掉极短段落后再算自相似
    body_paras = [p for p in paras if len(p) >= 40][:30]
    self_sims = _pairwise_sims(body_paras, embedder=embedder)

    cautious = len(CAUTIOUS_RE.findall(text))
    absolute = len(ABSOLUTE_RE.findall(text))
    hedge_total = cautious + absolute

    trace = _traceability(text, evidence_text) if evidence_text else {
        "token_count": len(_extract_tokens(text)),
        "hit_count": None,
        "rate": None,
        "misses": [],
        "note": "no_evidence_corpus",
    }

    return {
        "char_count": len(text),
        "paragraph_count": len(paras),
        "section_count": len(sections),
        "self_similarity": {
            "method": "embedding_cosine" if embedder is not None else "char_bigram_jaccard",
            "pairwise_mean": _mean(self_sims),
            "pairwise_max": max(self_sims) if self_sims else None,
            "n_pairs": len(self_sims),
        },
        "hedging": {
            "cautious_hits": cautious,
            "absolute_hits": absolute,
            "cautious_ratio": (cautious / hedge_total) if hedge_total else None,
        },
        "evidence_traceability": trace,
    }


def compute_run_metrics(
    game_result: Optional[Union[GameResult, dict]] = None,
    *,
    claims: Optional[Sequence] = None,
    fact_verdicts: Optional[Sequence] = None,
    debate_moves: Optional[Sequence] = None,
    report_text: str = "",
    query: str = "",
    report_path: Optional[str] = None,
    embedder: Any = None,
) -> Dict[str, Any]:
    if game_result is not None:
        if isinstance(game_result, GameResult):
            claims = game_result.claims
            fact_verdicts = game_result.fact_verdicts
            debate_moves = game_result.debate_moves
        else:
            claims = game_result.get("claims", [])
            fact_verdicts = game_result.get("fact_verdicts", [])
            debate_moves = game_result.get("debate_moves", [])
            query = query or game_result.get("query", "")

    claims = claims or []
    fact_verdicts = fact_verdicts or []
    debate_moves = debate_moves or []

    process = compute_process_metrics(
        claims, fact_verdicts, debate_moves, embedder=embedder
    )
    evidence_text = _evidence_corpus(_as_claim_dicts(claims))
    report = (
        compute_report_metrics(report_text, evidence_text=evidence_text, embedder=embedder)
        if report_text
        else None
    )

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "query": query,
        "report_path": report_path,
        "process": process,
        "report": report,
    }


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        if math.isnan(v):
            return "—"
        return f"{v:.{digits}f}"
    return str(v)


def metrics_to_markdown(metrics: Dict[str, Any]) -> str:
    p = metrics.get("process") or {}
    r = metrics.get("report")
    sim = p.get("claim_similarity") or {}
    fj = p.get("fact_judge") or {}
    db = p.get("debate") or {}
    ct = p.get("claim_evidence_traceability") or {}
    bands = fj.get("band_counts") or {}

    lines = [
        "# 单次运行量化报告",
        "",
        f"- **查询**: {metrics.get('query') or '—'}",
        f"- **生成时间**: {metrics.get('generated_at') or '—'}",
        f"- **终稿路径**: {metrics.get('report_path') or '—'}",
        "",
        "> 说明：单跑纵向对比用。多样性默认字符 bigram Jaccard；有 embedding 时用余弦。",
        "",
        "## 1. 过程指标（Agentic）",
        "",
        "### 观点与角色",
        "",
        f"| 指标 | 值 |",
        f"|------|-----|",
        f"| 观点数 | {p.get('n_claims', 0)} |",
        f"| 角色种类 | {p.get('n_roles', 0)} |",
        f"| 角色分布 | {json.dumps(p.get('role_counts') or {}, ensure_ascii=False)} |",
        f"| 立场分布 | {json.dumps(p.get('stance_counts') or {}, ensure_ascii=False)} |",
        "",
        "### 观点多样性（越低越趋同）",
        "",
        f"| 指标 | 值 |",
        f"|------|-----|",
        f"| 方法 | {sim.get('method', '—')} |",
        f"| 两两相似度均值 | {_fmt(sim.get('pairwise_mean'))} |",
        f"| 两两相似度最大 | {_fmt(sim.get('pairwise_max'))} |",
        f"| 跨角色相似度均值 | {_fmt(sim.get('cross_role_mean'))} |",
        f"| 同角色相似度均值 | {_fmt(sim.get('same_role_mean'))} |",
        "",
        "### 事实裁判",
        "",
        f"| 指标 | 值 |",
        f"|------|-----|",
        f"| S 均值 | {_fmt(fj.get('score_mean'))} |",
        f"| S 标准差 | {_fmt(fj.get('score_std'))} |",
        f"| pass / conditional / reject | "
        f"{bands.get('pass', 0)} / {bands.get('conditional', 0)} / {bands.get('reject', 0)} |",
        f"| supported 比例 | {_fmt(fj.get('supported_rate'))} |",
        f"| `|Sa−Sb|` 均值 | {_fmt(fj.get('sa_sb_gap_mean'))} |",
        "",
        "### 辩论过程",
        "",
        f"| 指标 | 值 |",
        f"|------|-----|",
        f"| challenge 数 | {db.get('n_challenge', 0)} |",
        f"| revise 数 | {db.get('n_revise', 0)} |",
        f"| 被质询 claim 覆盖 revise 比例 | {_fmt(db.get('revise_coverage'))} |",
        f"| 质询-修订文本重叠均值 | {_fmt(db.get('challenge_revise_overlap_mean'))} |",
        "",
        "### Claim 相对证据可追溯",
        "",
        f"| 指标 | 值 |",
        f"|------|-----|",
        f"| 抽取 token 数 | {ct.get('token_count', 0)} |",
        f"| 命中数 | {ct.get('hit_count', 0)} |",
        f"| 可追溯率 | {_fmt(ct.get('rate'))} |",
        f"| 未命中样例 | {', '.join((ct.get('misses') or [])[:8]) or '—'} |",
        "",
    ]

    if r:
        rs = r.get("self_similarity") or {}
        rh = r.get("hedging") or {}
        rt = r.get("evidence_traceability") or {}
        lines.extend(
            [
                "## 2. 终稿指标（Report）",
                "",
                f"| 指标 | 值 |",
                f"|------|-----|",
                f"| 字数 | {r.get('char_count', 0)} |",
                f"| 段落数 | {r.get('paragraph_count', 0)} |",
                f"| 章节标题数 | {r.get('section_count', 0)} |",
                f"| 段落自相似均值 | {_fmt(rs.get('pairwise_mean'))} |",
                f"| 谨慎用语命中 | {rh.get('cautious_hits', 0)} |",
                f"| 绝对用语命中 | {rh.get('absolute_hits', 0)} |",
                f"| 谨慎占比 | {_fmt(rh.get('cautious_ratio'))} |",
                f"| 终稿证据可追溯率 | {_fmt(rt.get('rate'))} |",
                f"| 终稿未命中样例 | {', '.join((rt.get('misses') or [])[:8]) or '—'} |",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## 2. 终稿指标（Report）",
                "",
                "_本次未提供终稿文本，仅输出过程指标。_",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. 怎么读",
            "",
            "- **跨角色相似度↓**：Persona/选角改动是否拉开观点。",
            "- **S 标准差↑、band 不全是 pass**：双裁判是否有区分度。",
            "- **可追溯率↑、未命中数字↓**：幻觉风险是否下降。",
            "- **质询-修订重叠**：过高可能改得不够；过低可能没回应质询。",
            "",
        ]
    )
    return "\n".join(lines)


def save_run_metrics(
    artifacts_dir: Union[str, Path],
    metrics: Dict[str, Any],
    *,
    json_name: str = "metrics.json",
    md_name: str = "metrics.md",
) -> Dict[str, Path]:
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / json_name
    md_path = out_dir / md_name
    json_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(metrics_to_markdown(metrics), encoding="utf-8")
    return {"json": json_path, "md": md_path}


def build_and_save_run_metrics(
    artifacts_dir: Union[str, Path],
    game_result: Union[GameResult, dict],
    *,
    query: str = "",
    report_text: str = "",
    report_path: Optional[str] = None,
    embedder: Any = None,
) -> Tuple[Dict[str, Any], Dict[str, Path]]:
    metrics = compute_run_metrics(
        game_result,
        query=query,
        report_text=report_text,
        report_path=report_path,
        embedder=embedder,
    )
    paths = save_run_metrics(artifacts_dir, metrics)
    return metrics, paths


def load_agentic_json(path: Union[str, Path]) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def metrics_from_artifacts_dir(
    artifacts_dir: Union[str, Path],
    *,
    report_path: Optional[Union[str, Path]] = None,
    style: str = "shelun",
    embedder: Any = None,
) -> Tuple[Dict[str, Any], Dict[str, Path]]:
    """对已有 run 目录补算量化报告（可离线复盘）。"""
    d = Path(artifacts_dir)
    agentic_path = d / f"agentic_{style}.json"
    if not agentic_path.exists():
        # 兜底：找任意 agentic_*.json
        cands = sorted(d.glob("agentic_*.json"))
        if not cands:
            raise FileNotFoundError(f"未找到 agentic_*.json: {d}")
        agentic_path = cands[0]

    payload = load_agentic_json(agentic_path)
    report_text = ""
    report_path_str = None
    if report_path:
        rp = Path(report_path)
        report_text = rp.read_text(encoding="utf-8")
        report_path_str = str(rp)

    return build_and_save_run_metrics(
        d,
        payload,
        query=payload.get("query", ""),
        report_text=report_text,
        report_path=report_path_str,
        embedder=embedder,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="为一次 run 产物生成量化报告")
    parser.add_argument("artifacts_dir", type=str, help="review_arguements/时间戳_query 目录")
    parser.add_argument("--report", type=str, default="", help="可选终稿 md 路径")
    parser.add_argument("--style", type=str, default="shelun")
    args = parser.parse_args()
    metrics, paths = metrics_from_artifacts_dir(
        args.artifacts_dir,
        report_path=args.report or None,
        style=args.style,
    )
    print(f"metrics.json -> {paths['json']}")
    print(f"metrics.md   -> {paths['md']}")
    print(
        json.dumps(
            {
                "n_claims": metrics["process"]["n_claims"],
                "cross_role_sim": metrics["process"]["claim_similarity"]["cross_role_mean"],
                "score_mean": metrics["process"]["fact_judge"]["score_mean"],
                "bands": metrics["process"]["fact_judge"]["band_counts"],
                "report_trace": (metrics.get("report") or {})
                .get("evidence_traceability", {})
                .get("rate"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
