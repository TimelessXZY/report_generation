#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plan-Write agent 写作模块。

结合 AutoSurvey 思路，实现：
1) 先规划（Plan）结构化写作计划
2) 再分段写作（Section Write，可并行）
3) 最后整合润色与自评（Refine + Evaluate）
"""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional


def _extract_json_text(raw_text: str) -> str:
    """从模型输出中提取 JSON 文本。"""
    if not raw_text:
        return ""
    text = raw_text.strip()
    fenced_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced_match:
        return fenced_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1].strip()
    return text


def resolve_writing_mode(report_style, writing_mode=None):
    if writing_mode is None:
        writing_mode = "api" if report_style == "gongwen" or os.environ.get("RG_EDITORIAL_WRITER") == "legacy" else "lora"
    if not isinstance(writing_mode, str) or writing_mode not in {"lora", "api"}:
        raise ValueError("写作模式必须是 lora 或 api")
    if report_style == "gongwen" and writing_mode == "lora":
        raise ValueError("当前 LoRA 仅支持社论，公文请使用 API 写作模式")
    return writing_mode


class PlanWriteAgent:
    """
    基于 LLM 的 Plan-Write 报告生成器。
    """

    def __init__(
        self,
        llm: Any,
        load_prompt_func: Any,
        max_workers: int = 4,
    ) -> None:
        self.llm = llm
        self.load_prompt = load_prompt_func
        self.max_workers = max(1, max_workers)

    def generate(
        self,
        query: str,
        report_style: str,
        clusters: List[Dict[str, Any]],
        editorial_plan: Optional[Dict[str, Any]] = None,
        game_result: Any = None,
        artifacts_dir: Any = None,
        progress: Any = None,
        writing_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        生成最终报告正文及中间产物。

        editorial_plan : 若传入由 EditorialRhetoricPlanner 生成的写作计划，
                         则跳过内部 _build_plan 直接使用；否则自行规划。
        """
        writing_mode = resolve_writing_mode(report_style, writing_mode)
        if writing_mode == "lora":
            from modules.editorial_draft import write_editorial
            return write_editorial(query, self.llm, clusters, editorial_plan or {},
                                   game_result=game_result, artifacts_dir=artifacts_dir, progress=progress)
        notify = progress or (lambda stage, message: None)
        notify("writing", "正在使用 API 模型规划并分节写作（原 Plan–Write 流程）…")
        if editorial_plan and editorial_plan.get("sections"):
            plan = editorial_plan
        else:
            plan = self._build_plan(query=query, report_style=report_style, clusters=clusters)
        # print(f"plan: {plan}")
        section_drafts = self._write_sections(
            query=query,
            report_style=report_style,
            plan=plan,
            clusters=clusters,
        )
        # print(f"section_drafts: {section_drafts}")
        merged_text = self._merge_sections(
            query=query,
            report_style=report_style,
            section_drafts=section_drafts,
            clusters=clusters,
        )
        # print(f"merged_text: {merged_text}")
        notify("audit", "正在使用 API 模型统稿润色与质量自评…")
        refined_text, quality = self._refine_and_evaluate(
            query=query,
            report_style=report_style,
            merged_text=merged_text,
            clusters=clusters,
        )
        # print(f"refined_text: {refined_text}")
        # print(f"quality: {quality}")
        return {
            "final_text": refined_text,
            "plan": plan,
            "section_drafts": section_drafts,
            "quality": quality,
            "writer": "api:" + str(getattr(self.llm, "model", "remote_model")),
            "writing_mode": "api",
        }

    def _shelun_style_guide(self) -> str:
        return """
联合早报社论风格要点：
- 标题格式：社论：{8-18字判断句}
- 全文 7-10 个自然段，每段 120-220 字，评论笔调统一
- 结构：事件切入 → 事实铺陈 → 深层分析 → 问题张力 → 路径回应 → 收束展望
- 理性克制、以分析说理为主，不用大陆官媒口号和排比套语
""".strip()

    def _build_plan(self, query: str, report_style: str, clusters: List[Dict[str, Any]]) -> Dict[str, Any]:
        evidence_text = self._build_evidence_text(clusters)
        shelun_constraints = ""
        if report_style == "shelun":
            shelun_constraints = f"""
额外约束（report_style=shelun）：
- title_hint 必须是“社论：……”格式，8-18字，不用“关于……”
- sections 数量 6 个，对应：切入段、事实铺陈、分析展开、问题张力、路径回应、收束展望
- 每个 section 的 goal 须说明该段评论功能，确保各段文风一致
- {self._shelun_style_guide()}
"""

        prompt = f"""
你是“报告规划智能体（planner）”，需要先做结构化写作计划。

任务：
- 根据 query、report_style、聚类论点，输出报告写作计划 JSON。
- 计划用于后续分段并行写作，请保证结构完整、层级清晰、可执行。

输入：
query: {query}
report_style: {report_style}
clusters:
{evidence_text}

输出 JSON 格式（必须严格返回 JSON，不要额外文本）：
{{
  "title_hint": "建议标题",
  "global_thesis": "全文核心主旨（1-2句）",
  "sections": [
    {{
      "id": "section_1",
      "name": "章节名",
      "goal": "章节目标",
      "key_points": ["要点1", "要点2"],
      "related_cluster_ids": ["cluster_0", "cluster_1"]
    }}
  ]
}}

约束：
- sections 数量 4-7 个。
- related_cluster_ids 尽量覆盖主要聚类；若无法对应可置空数组。
- 使用中文。
{shelun_constraints}
""".strip()

        raw = self.llm.chat(prompt, temperature=0.2, system_message="你是严谨的写作规划专家。")
        try:
            parsed = json.loads(_extract_json_text(raw or ""))
            sections = parsed.get("sections", [])
            if not isinstance(sections, list) or not sections:
                raise ValueError("sections 为空")
            return parsed
        except Exception:
            return self._fallback_plan(query=query, report_style=report_style, clusters=clusters)

    def _write_sections(
        self,
        query: str,
        report_style: str,
        plan: Dict[str, Any],
        clusters: List[Dict[str, Any]],
    ) -> List[Dict[str, str]]:
        sections = plan.get("sections", [])
        if not sections:
            return []

        outputs: List[Optional[Dict[str, str]]] = [None] * len(sections)
        workers = min(self.max_workers, len(sections))

        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_index = {
                executor.submit(
                    self._write_single_section,
                    query,
                    report_style,
                    section,
                    clusters,
                    idx + 1,
                    len(sections),
                ): idx
                for idx, section in enumerate(sections)
            }
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    outputs[idx] = future.result()
                except Exception as exc:
                    section_name = sections[idx].get("name", f"部分{idx + 1}")
                    raise RuntimeError(f"章节 {section_name} 写作失败") from exc

        return [item for item in outputs if item]

    def _write_single_section(
        self,
        query: str,
        report_style: str,
        section: Dict[str, Any],
        clusters: List[Dict[str, Any]],
        section_index: int,
        section_total: int,
    ) -> Dict[str, str]:
        section_name = section.get("name", f"第{section_index}部分")
        section_goal = section.get("goal", "")
        key_points = section.get("key_points", [])
        related_ids = set(section.get("related_cluster_ids", []))

        selected_clusters = [c for c in clusters if c.get("id") in related_ids] if related_ids else clusters
        section_evidence = self._build_evidence_text(selected_clusters, per_cluster_tweets=4)

        shelun_writer_rules = ""
        if report_style == "shelun":
            shelun_writer_rules = f"""
6) 本节须采用联合早报社论评论笔调：理性、克制、分析性，不写口号。
7) 本节只写 1-2 个自然段，每段 120-220 字，段首直接入题，段末自然收束。
8) 与其他章节保持同一语调，不要写成新闻快讯、演讲稿或政策摘要。
9) {self._shelun_style_guide()}
"""

        prompt = f"""
你是“章节写作智能体（writer）”，请只完成当前这一节内容。

输入：
query: {query}
report_style: {report_style}
当前节序号: {section_index}/{section_total}
章节名称: {section_name}
章节目标: {section_goal}
章节要点: {json.dumps(key_points, ensure_ascii=False)}
证据材料:
{section_evidence}

写作要求：
1) 只输出本章节正文（以二级标题 `## {section_name}` 开头）。
2) 内容要围绕章节目标，体现要点，不要脱离主题。
3) 用自然段组织，不写“我是AI”等无关描述。
4) 不编造具体数据；仅基于证据做归纳。
5) 与 report_style 风格一致：shelun 偏联合早报社论评论，gongwen 偏规范调研。
{shelun_writer_rules}
""".strip()

        content = self.llm.chat(prompt, temperature=0.35, system_message="你是高质量中文长文写作专家。")
        if not content:
            raise RuntimeError(f"章节 {section_name} 未返回正文")
        if f"## {section_name}" not in content:
            content = f"## {section_name}\n\n{content.strip()}"

        return {
            "section_id": section.get("id", f"section_{section_index}"),
            "section_name": section_name,
            "content": content.strip(),
        }

    def _merge_sections(
        self,
        query: str,
        report_style: str,
        section_drafts: List[Dict[str, str]],
        clusters: List[Dict[str, Any]],
    ) -> str:
        drafts_text = "\n\n".join(item.get("content", "") for item in section_drafts if item.get("content"))
        evidence_text = self._build_evidence_text(clusters, per_cluster_tweets=2)

        style_to_prompt = {
            "shelun": "shelun_report_prompt",
            "gongwen": "gongwen_report_prompt",
        }
        prompt_name = style_to_prompt.get(report_style, "shelun_report_prompt")
        style_prompt = self.load_prompt(prompt_name)

        shelun_merge_rules = ""
        if report_style == "shelun":
            shelun_merge_rules = """
- 删除所有二级标题，整合为 7-10 个自然段，段间空一行；
- 首行输出标题，格式为“社论：……”，标题后空一行再写正文；
- 全篇保持联合早报社论统一的评论笔调，避免段与段风格割裂；
- 不使用大陆官媒口号、排比套语和“第一部分”等结构标签。
"""

        merge_prompt = f"""
下面是分段写作后的初稿，请完成整合，并确保全文衔接自然、结构完整、表达统一：

query: {query}
report_style: {report_style}

【分段初稿】
{drafts_text}

【聚类证据摘要】
{evidence_text}

请满足：
- 保留并增强有效观点，删除重复表述；
- 段落过渡自然、逻辑连贯；
- 各段文风保持一致，句式与语气统一；
- 风格与下述模板要求一致；
- 仅输出完整报告正文，不输出解释。
{shelun_merge_rules}

【风格模板】
{style_prompt}
""".strip()

        merged = self.llm.chat(merge_prompt, temperature=0.3, system_message="你是资深总编辑，擅长统稿。")
        return (merged or drafts_text).strip()

    def _refine_and_evaluate(
        self,
        query: str,
        report_style: str,
        merged_text: str,
        clusters: List[Dict[str, Any]],
    ) -> (str, Dict[str, Any]):
        evidence_text = self._build_evidence_text(clusters, per_cluster_tweets=2)
        shelun_review_rules = ""
        if report_style == "shelun":
            shelun_review_rules = """
润色时额外检查：
- 标题是否为“社论：……”格式；
- 正文是否为 7-10 个自然段，每段 120-220 字；
- 全篇是否保持联合早报社论统一的评论笔调，无风格跳跃；
- 是否删除了大陆官媒套语、结构标签和二级标题。
"""

        prompt = f"""
你是“质检与润色智能体（reviewer）”。

请对下述报告做两件事：
1) 在不改变主旨的前提下润色，使其更连贯、更严谨。
2) 给出质量自评 JSON（coverage / structure / relevance / faithfulness，1-5分）。

输入：
query: {query}
report_style: {report_style}
证据材料:
{evidence_text}
报告草稿:
{merged_text}
{shelun_review_rules}

请严格输出 JSON：
{{
  "refined_text": "润色后的完整正文",
  "quality": {{
    "coverage": 4.5,
    "structure": 4.3,
    "relevance": 4.6,
    "faithfulness": 4.2,
    "notes": "一句话说明主要优缺点"
  }}
}}
""".strip()

        raw = self.llm.chat(prompt, temperature=0.2, system_message="你是审稿专家，输出必须可解析。")
        try:
            parsed = json.loads(_extract_json_text(raw or ""))
            refined_text = (parsed.get("refined_text") or merged_text).strip()
            quality = parsed.get("quality") if isinstance(parsed.get("quality"), dict) else {}
            return refined_text, quality
        except Exception:
            return merged_text, {}

    def _build_evidence_text(self, clusters: List[Dict[str, Any]], per_cluster_tweets: int = 3) -> str:
        if not clusters:
            return "暂无聚类证据。"

        blocks: List[str] = []
        for idx, cluster in enumerate(clusters, 1):
            lines = [
                f"聚类{idx}: {cluster.get('id', '')}",
                f"共同主题: {cluster.get('theme', '')}",
            ]

            structured = (cluster.get("structured_summary") or "").strip()
            if structured:
                lines.append(structured)
            else:
                lines.append(f"论点总结:\n{cluster.get('summary', '')}")

            for j, tweet in enumerate(cluster.get("tweets", [])[:per_cluster_tweets], 1):
                text = (tweet.get("text", "") or "").replace("\n", " ").strip()
                if text:
                    lines.append(f"- 段落样例{j}: {text[:280]}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def _fallback_plan(
        self,
        query: str,
        report_style: str,
        clusters: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        sections: List[Dict[str, Any]] = []
        clusters = clusters or []
        if report_style == "gongwen":
            names = ["总体情况", "主要问题", "原因分析", "工作建议", "总结与下一步"]
            title_hint = f"关于{query}的分析"
            global_thesis = f"围绕“{query}”进行结构化分析并提出可执行观点。"
        else:
            names = [
                "切入段",
                "事实铺陈",
                "分析展开",
                "问题张力",
                "路径回应",
                "收束展望",
            ]
            title_hint = f"社论：{query[:16]}"
            global_thesis = f"围绕“{query}”展开评论，由具体事实层层推进至社会意义与行动方向。"

        for i, name in enumerate(names, 1):
            related = []
            if clusters:
                related = [clusters[(i - 1) % len(clusters)].get("id", "")]
            sections.append(
                {
                    "id": f"section_{i}",
                    "name": name,
                    "goal": f"围绕“{query}”完成{name}，并保持联合早报社论评论笔调。",
                    "key_points": [f"结合聚类证据完成{name}"],
                    "related_cluster_ids": [x for x in related if x],
                }
            )

        return {
            "title_hint": title_hint,
            "global_thesis": global_thesis,
            "sections": sections,
        }
