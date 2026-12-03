#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
专家交互审阅会话：展示论点与证据，支持编辑后用于后续报告生成。
"""

import re
import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional

from .formatter import ArgumentFormatter
from .models import (
    DIMENSION_TITLES,
    ClusterArgumentReview,
    EvidenceItem,
    ReviewSession,
    Viewpoint,
)
from .session_store import ReviewSessionStore


class ExpertReviewSession:
    """
    命令行交互式专家审阅。

    工作流可在此暂停；用户确认后返回 ReviewSession 供后续报告生成使用。
    """

    HELP_TEXT = """
可用命令：
  help                          显示帮助
  list                          列出所有聚类及状态
  show <cluster_id>             查看聚类详情（论点、证据、代表 tweet）
  theme <cluster_id> <主题>      修改聚类共同主题
  note <cluster_id> <意见>       添加/覆盖聚类级专家意见
  edit <cluster_id> <vp_id> title <新标题>
  edit <cluster_id> <vp_id> explanation <新解释>
  edit <cluster_id> <vp_id> evidence <新证据文本>
  expert <cluster_id> <vp_id> <专家补充>
  add <cluster_id> <标题> | <解释> | <证据，可选tweet标注>
  remove <cluster_id> <vp_id>   删除论点
  approve [cluster_id]          批准单个或全部聚类
  save [路径]                   保存审阅会话 JSON
  continue                      完成审阅，进入后续报告生成
  quit                          退出且不继续报告（仍会保存若已 approve）
""".strip()

    def __init__(
        self,
        session: ReviewSession,
        store: Optional[ReviewSessionStore] = None,
        auto_save: bool = True,
    ) -> None:
        self.session = session
        self.store = store or ReviewSessionStore()
        self.auto_save = auto_save
        self._saved_path: Optional[Path] = None

    def run(self, interactive: bool = True) -> ReviewSession:
        """
        运行专家审阅。interactive=False 时仅展示摘要并自动批准。
        """
        self._print_banner()
        self._print_overview()

        if not interactive:
            print("\n[非交互模式] 跳过专家编辑，直接使用 LLM 生成结果。")
            self._approve_all()
            return self.session

        print(self.HELP_TEXT)
        print("\n请输入命令进行审阅（输入 continue 完成并继续报告生成）：\n")

        while True:
            try:
                line = input("专家审阅> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n已中断。输入 continue 可确认并继续，或 save 保存后退出。")
                continue

            if not line:
                continue

            parts = self._split_command(line)
            cmd = parts[0].lower()

            if cmd in {"help", "?"}:
                print(self.HELP_TEXT)
            elif cmd == "list":
                self._cmd_list()
            elif cmd == "show" and len(parts) >= 2:
                self._cmd_show(parts[1])
            elif cmd == "theme" and len(parts) >= 3:
                self._cmd_theme(parts[1], " ".join(parts[2:]))
            elif cmd == "note" and len(parts) >= 3:
                self._cmd_cluster_note(parts[1], " ".join(parts[2:]))
            elif cmd == "edit" and len(parts) >= 5:
                self._cmd_edit(parts[1], parts[2], parts[3], " ".join(parts[4:]))
            elif cmd == "expert" and len(parts) >= 4:
                self._cmd_expert(parts[1], parts[2], " ".join(parts[3:]))
            elif cmd == "add" and len(parts) >= 3:
                self._cmd_add(parts[1], " ".join(parts[2:]))
            elif cmd == "remove" and len(parts) >= 3:
                self._cmd_remove(parts[1], parts[2])
            elif cmd == "approve":
                cid = parts[1] if len(parts) > 1 else None
                self._cmd_approve(cid)
            elif cmd == "save":
                path = Path(" ".join(parts[1:])) if len(parts) > 1 else None
                self._cmd_save(path)
            elif cmd == "continue":
                if self._finalize():
                    return self.session
            elif cmd == "quit":
                self._cmd_save(None)
                print("已退出专家审阅，未标记为可继续报告生成。")
                return self.session
            else:
                print("未知命令。输入 help 查看帮助。")

    def _split_command(self, line: str) -> List[str]:
        """简单分词，保留带引号的片段。"""
        try:
            return shlex.split(line)
        except ValueError:
            return line.split()

    def _find_cluster(self, cluster_id: str) -> Optional[ClusterArgumentReview]:
        for c in self.session.clusters:
            if c.cluster_id == cluster_id:
                return c
        return None

    def _print_banner(self) -> None:
        print("\n" + "=" * 60)
        print("  论点与证据 — 专家交互审阅")
        print("=" * 60)
        print(f"查询主题: {self.session.query}")
        print(f"报告风格: {self.session.report_style}")
        if self.session.stats:
            print(
                f"数据统计: tweets={self.session.stats.get('total_tweets', '?')}, "
                f"聚类={self.session.stats.get('cluster_count', '?')}, "
                f"噪声={self.session.stats.get('noise_count', '?')}"
            )

    def _print_overview(self) -> None:
        print("\n--- 聚类论点概览 ---")
        for i, cluster in enumerate(self.session.clusters, 1):
            n_vp = len(cluster.viewpoints)
            theme_preview = (cluster.theme or "（未解析主题）")[:60]
            print(
                f"  [{i}] {cluster.cluster_id} | 主题: {theme_preview} | "
                f"论点数: {n_vp} | 状态: {cluster.status}"
            )

    def _cmd_list(self) -> None:
        self._print_overview()

    def _cmd_show(self, cluster_id: str) -> None:
        cluster = self._find_cluster(cluster_id)
        if not cluster:
            print(f"未找到聚类: {cluster_id}")
            return

        print(f"\n{'=' * 50}")
        print(f"聚类: {cluster.cluster_id}")
        print(f"共同主题: {cluster.theme or '（空）'}")
        if cluster.expert_cluster_note:
            print(f"专家聚类意见: {cluster.expert_cluster_note}")
        print(f"状态: {cluster.status}")
        print("-" * 50)

        if cluster.viewpoints:
            for i, vp in enumerate(cluster.viewpoints, 1):
                dim_label = DIMENSION_TITLES.get(vp.dimension, vp.dimension)
                print(f"\n【{dim_label} · 要点 {i}】{vp.title} (id={vp.id})")
                print(f"  解释: {vp.explanation or '（空）'}")
                if vp.evidence:
                    print("  证据:")
                    for e in vp.evidence:
                        ref = f" → 段落 {e.tweet_ref}" if e.tweet_ref else ""
                        print(f"    - {e.text}{ref}")
                if vp.expert_note:
                    print(f"  专家补充: {vp.expert_note}")
        else:
            print("\n（结构化解析为空，显示原始 LLM 输出）")
            print(cluster.raw_summary[:2000])

        print("\n--- 代表性段落 ---")
        for j, tw in enumerate(cluster.representative_tweets, 1):
            text = (tw.get("text", "") or "").replace("\n", " ")[:200]
            author = tw.get("author_name", "")
            print(f"  段落{j} [{author}]: {text}...")

        print(f"\n--- 格式化摘要预览 ---\n")
        print(ArgumentFormatter.cluster_to_summary(cluster)[:1500])
        if len(ArgumentFormatter.cluster_to_summary(cluster)) > 1500:
            print("...（已截断）")

    def _cmd_theme(self, cluster_id: str, theme: str) -> None:
        cluster = self._find_cluster(cluster_id)
        if not cluster:
            print(f"未找到聚类: {cluster_id}")
            return
        cluster.theme = theme.strip()
        self.session.touch()
        print(f"已更新 {cluster_id} 主题为: {cluster.theme}")

    def _cmd_cluster_note(self, cluster_id: str, note: str) -> None:
        cluster = self._find_cluster(cluster_id)
        if not cluster:
            print(f"未找到聚类: {cluster_id}")
            return
        cluster.expert_cluster_note = note.strip()
        self.session.touch()
        print(f"已记录 {cluster_id} 专家意见")

    def _cmd_edit(self, cluster_id: str, vp_id: str, field: str, value: str) -> None:
        cluster = self._find_cluster(cluster_id)
        if not cluster:
            print(f"未找到聚类: {cluster_id}")
            return
        vp = next((v for v in cluster.viewpoints if v.id == vp_id), None)
        if not vp:
            print(f"未找到论点 {vp_id}，可用: {[v.id for v in cluster.viewpoints]}")
            return

        field = field.lower()
        if field == "title":
            vp.title = value.strip()
        elif field == "explanation":
            vp.explanation = value.strip()
        elif field == "evidence":
            vp.evidence = ArgumentSummaryParserLite.parse_evidence_line(value)
        else:
            print("字段仅支持: title, explanation, evidence")
            return
        self.session.touch()
        print(f"已更新论点 {vp_id} 的 {field}")

    def _cmd_expert(self, cluster_id: str, vp_id: str, note: str) -> None:
        cluster = self._find_cluster(cluster_id)
        if not cluster:
            print(f"未找到聚类: {cluster_id}")
            return
        vp = next((v for v in cluster.viewpoints if v.id == vp_id), None)
        if not vp:
            print(f"未找到论点 {vp_id}")
            return
        vp.expert_note = note.strip()
        vp.source = "expert"
        self.session.touch()
        print(f"已为论点 {vp_id} 添加专家补充")

    def _cmd_add(self, cluster_id: str, payload: str) -> None:
        """
        格式: 标题 | 解释 | 证据（可选含 tweet N 标注）
        """
        cluster = self._find_cluster(cluster_id)
        if not cluster:
            print(f"未找到聚类: {cluster_id}")
            return

        segments = [s.strip() for s in payload.split("|")]
        if len(segments) < 2:
            print("格式: add <cluster_id> 标题 | 解释 | [证据]")
            return

        title = segments[0]
        explanation = segments[1]
        evidence_text = segments[2] if len(segments) > 2 else ""
        evidence = ArgumentSummaryParserLite.parse_evidence_line(evidence_text)

        new_id = f"vp_expert_{len(cluster.viewpoints) + 1}"
        cluster.viewpoints.append(
            Viewpoint(
                id=new_id,
                title=title,
                explanation=explanation,
                evidence=evidence,
                source="expert",
            )
        )
        self.session.touch()
        print(f"已添加专家论点 {new_id}: {title}")

    def _cmd_remove(self, cluster_id: str, vp_id: str) -> None:
        cluster = self._find_cluster(cluster_id)
        if not cluster:
            print(f"未找到聚类: {cluster_id}")
            return
        before = len(cluster.viewpoints)
        cluster.viewpoints = [v for v in cluster.viewpoints if v.id != vp_id]
        if len(cluster.viewpoints) == before:
            print(f"未找到论点 {vp_id}")
        else:
            self.session.touch()
            print(f"已删除论点 {vp_id}")

    def _cmd_approve(self, cluster_id: Optional[str]) -> None:
        if cluster_id:
            cluster = self._find_cluster(cluster_id)
            if not cluster:
                print(f"未找到聚类: {cluster_id}")
                return
            cluster.status = "approved"
            print(f"已批准聚类 {cluster_id}")
        else:
            self._approve_all()
            print("已批准全部聚类")
        self.session.touch()

    def _approve_all(self) -> None:
        for c in self.session.clusters:
            c.status = "approved"
        self.session.approved = True

    def _cmd_save(self, path: Optional[Path]) -> None:
        out = self.store.save(self.session, path)
        self._saved_path = out
        print(f"审阅会话已保存: {out}")

    def _finalize(self) -> bool:
        unapproved = [c.cluster_id for c in self.session.clusters if c.status != "approved"]
        if unapproved:
            confirm = input(
                f"以下聚类尚未批准: {unapproved}。是否仍继续？(y/N): "
            ).strip().lower()
            if confirm not in {"y", "yes"}:
                print("已取消。可使用 approve 命令批准后重试。")
                return False

        expert = input("请输入专家姓名（可选，直接回车跳过）: ").strip()
        if expert:
            self.session.expert_name = expert

        self.session.approved = True
        self.session.touch()
        path = self.store.save(self.session)
        self._saved_path = path
        print(f"\n审阅完成，会话已保存: {path}")
        print("后续将使用编辑后的论点生成报告。")
        return True

    @property
    def saved_path(self) -> Optional[Path]:
        return self._saved_path


class ArgumentSummaryParserLite:
    """供专家会话内联编辑证据使用。"""

    EVIDENCE_REF_PATTERN = re.compile(
        r"[（(]\s*(?:段落|tweet)\s*(\d+)\s*[）)]",
        re.IGNORECASE,
    )

    @classmethod
    def parse_evidence_line(cls, text: str) -> List[EvidenceItem]:
        text = (text or "").strip()
        if not text:
            return []
        chunks = re.split(r"[；;]\s*", text)
        items: List[EvidenceItem] = []
        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue
            refs = cls.EVIDENCE_REF_PATTERN.findall(chunk)
            tweet_ref = int(refs[-1]) if refs else None
            clean = cls.EVIDENCE_REF_PATTERN.sub("", chunk).strip()
            if clean:
                items.append(EvidenceItem(text=clean, tweet_ref=tweet_ref))
        return items
