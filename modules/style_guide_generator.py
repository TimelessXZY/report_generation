#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文风总结写作指导生成器（独立于报告生成系统）。

读取 shelun_articles/template/<source>/ 下的社论 JSONL 文章，
通读样本后由大模型提炼文风与行文结构，生成一份可直接使用的
“写作指导提示词”，并写入 prompts/ 目录。
"""

import datetime
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


DEFAULT_ARTICLES_ROOT = Path(
    "/mnt/ecf82360-d01d-4966-b234-c47ea01078db/shelun_articles/template"
)

# 子文件夹 -> 中文来源标签，用于提示词中描述来源
SOURCE_LABELS: Dict[str, str] = {
    "pengpai": "澎湃新闻",
    "zaobao": "联合早报",
}

# 上下文 token 控制默认值（Qwen2.5 系列上下文上限为 32768）
DEFAULT_MODEL_MAX_TOKENS = 32768
DEFAULT_OUTPUT_RESERVE_TOKENS = 2000
# 自动裁剪时至少保留的文章数，保证文风样本仍具代表性
MIN_ARTICLES_KEEP = 5
# 无可用 tokenizer 时的字符->token 估算比值（偏保守，倾向于高估 token 数）
FALLBACK_CHARS_PER_TOKEN = 1.5

# tokenizer 缓存：path -> tokenizer 实例
_TOKENIZER_CACHE: Dict[str, Any] = {}


def source_label(source: str) -> str:
    return SOURCE_LABELS.get(source, source)


class StyleGuideGenerator:
    """读取社论样本并生成文风写作指导提示词。"""

    def __init__(
        self,
        llm: Any,
        load_prompt_func: Callable[[str], str],
        articles_root: Path = DEFAULT_ARTICLES_ROOT,
        prompts_dir: Optional[Path] = None,
        temperature: float = 0.3,
        model_max_tokens: int = DEFAULT_MODEL_MAX_TOKENS,
        output_reserve_tokens: int = DEFAULT_OUTPUT_RESERVE_TOKENS,
        tokenizer_path: Optional[str] = None,
    ) -> None:
        self.llm = llm
        self.load_prompt = load_prompt_func
        self.articles_root = Path(articles_root)
        if prompts_dir is None:
            prompts_dir = Path(__file__).resolve().parent.parent / "prompts"
        self.prompts_dir = Path(prompts_dir)
        self.temperature = temperature
        # 上下文 token 预算：输入 prompt 不应占满整个上下文，需为输出预留空间
        self.model_max_tokens = int(model_max_tokens)
        self.output_reserve_tokens = int(output_reserve_tokens)
        self.tokenizer_path = (tokenizer_path or "").strip()

    # ------------------------------------------------------------------
    # token 计数
    # ------------------------------------------------------------------
    @property
    def max_prompt_tokens(self) -> int:
        """输入 prompt 允许的最大 token 数。"""
        return max(2000, self.model_max_tokens - self.output_reserve_tokens)

    def _get_tokenizer(self) -> Optional[Any]:
        """惰性加载本地 tokenizer；不可用时返回 None（回退字符估算）。"""
        if not self.tokenizer_path:
            return None
        if self.tokenizer_path in _TOKENIZER_CACHE:
            return _TOKENIZER_CACHE[self.tokenizer_path]
        tokenizer = None
        try:
            import os

            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
        except Exception as e:  # noqa: BLE001
            print(f"[token检测] 无法加载 tokenizer({self.tokenizer_path})，回退字符估算: {e}")
            tokenizer = None
        _TOKENIZER_CACHE[self.tokenizer_path] = tokenizer
        return tokenizer

    def count_tokens(self, text: str) -> int:
        """统计文本 token 数；无 tokenizer 时用保守的字符估算。"""
        if not text:
            return 0
        tokenizer = self._get_tokenizer()
        if tokenizer is not None:
            try:
                return len(tokenizer.encode(text))
            except Exception:  # noqa: BLE001
                pass
        return int(len(text) / FALLBACK_CHARS_PER_TOKEN) + 1

    def load_articles(
        self,
        source: str,
        max_articles: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """读取指定来源子文件夹下所有 JSONL 文章。"""
        source_dir = self.articles_root / source
        if not source_dir.exists():
            raise FileNotFoundError(f"来源文件夹不存在: {source_dir}")

        jsonl_files = sorted(source_dir.glob("*.jsonl"))
        if not jsonl_files:
            raise FileNotFoundError(f"未在 {source_dir} 找到任何 .jsonl 文件")

        articles: List[Dict[str, str]] = []
        for path in jsonl_files:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    title = (obj.get("title") or "").strip()
                    content = (obj.get("content") or "").strip()
                    if not title and not content:
                        continue
                    articles.append(
                        {
                            "title": title,
                            "content": content,
                            "address": (obj.get("address") or "").strip(),
                        }
                    )

        print(f"从 {source_dir} 读取到 {len(articles)} 篇文章（来自 {len(jsonl_files)} 个文件）")

        if max_articles and len(articles) > max_articles:
            articles = articles[:max_articles]
            print(f"按 max_articles={max_articles} 截断，实际使用 {len(articles)} 篇")
        return articles

    def _build_articles_text(
        self,
        articles: List[Dict[str, str]],
        max_chars_per_article: int = 1600,
    ) -> str:
        blocks: List[str] = []
        for i, art in enumerate(articles, 1):
            content = art.get("content", "")
            if max_chars_per_article and len(content) > max_chars_per_article:
                content = content[:max_chars_per_article] + "……"
            blocks.append(f"【第{i}篇】标题：{art.get('title', '')}\n正文：{content}")
        return "\n\n".join(blocks)

    def build_analysis_prompt(
        self,
        articles: List[Dict[str, str]],
        source: str,
        reference_template: str,
        max_chars_per_article: int = 1600,
    ) -> str:
        meta_prompt = self.load_prompt("style_summary_prompt")
        articles_text = self._build_articles_text(articles, max_chars_per_article)
        return meta_prompt.format(
            source_label=source_label(source),
            article_count=len(articles),
            articles=articles_text,
            reference_template=reference_template,
        )

    def _output_path(self, source: str) -> Path:
        self.prompts_dir.mkdir(parents=True, exist_ok=True)
        return self.prompts_dir / f"shelun_style_guide_{source}.txt"

    def _fit_prompt_to_budget(
        self,
        articles: List[Dict[str, str]],
        source: str,
        reference_template: str,
        max_chars_per_article: int,
        notify: Callable[[str], None],
    ) -> Tuple[str, List[Dict[str, str]]]:
        """
        在调用大模型前做上下文 token 检测：
        若拼装出的分析 prompt 超过 max_prompt_tokens（模型上限 - 输出预留），
        则自动删去末尾若干篇文章，直至落入预算（至少保留 MIN_ARTICLES_KEEP 篇）。

        Returns:
            (最终分析 prompt, 实际使用的文章列表)
        """
        budget = self.max_prompt_tokens
        original_count = len(articles)
        working = list(articles)

        while True:
            prompt = self.build_analysis_prompt(
                articles=working,
                source=source,
                reference_template=reference_template,
                max_chars_per_article=max_chars_per_article,
            )
            n_tokens = self.count_tokens(prompt)

            if n_tokens <= budget or len(working) <= MIN_ARTICLES_KEEP:
                if len(working) < original_count:
                    notify(
                        f"上下文检测：原 {original_count} 篇约 {n_tokens} tokens，"
                        f"已自动裁剪为 {len(working)} 篇以满足模型 "
                        f"{self.model_max_tokens} token 上限（预算 {budget}）。"
                    )
                else:
                    notify(f"上下文检测通过：约 {n_tokens} tokens，未超过预算 {budget}。")
                return prompt, working

            # 按 token 超出比例估算应保留的文章数，快速收敛
            keep = max(MIN_ARTICLES_KEEP, int(len(working) * budget / n_tokens))
            if keep >= len(working):
                keep = len(working) - 1
            notify(
                f"上下文检测：当前约 {n_tokens} tokens 超过预算 {budget}，"
                f"文章数 {len(working)} → {keep}，重新检测…"
            )
            working = working[:keep]

    def generate(
        self,
        source: str,
        reference_prompt_name: str = "shelun_report_prompt",
        max_articles: Optional[int] = None,
        max_chars_per_article: int = 1600,
        output_path: Optional[Path] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> Tuple[str, Path]:
        """生成写作指导提示词并写入 prompts 目录。

        Returns:
            (生成的提示词文本, 输出文件路径)
        """
        def notify(msg: str) -> None:
            print(msg)
            if progress_callback:
                try:
                    progress_callback(msg)
                except Exception:  # noqa: BLE001
                    pass

        articles = self.load_articles(source, max_articles=max_articles)
        if not articles:
            raise ValueError(f"来源 {source} 没有可用文章")

        reference_template = self.load_prompt(reference_prompt_name)

        # 上下文 token 检测：超限则自动删减文章
        analysis_prompt, articles = self._fit_prompt_to_budget(
            articles=articles,
            source=source,
            reference_template=reference_template,
            max_chars_per_article=max_chars_per_article,
            notify=notify,
        )

        notify(f"调用大模型分析 {source_label(source)} 文风并生成写作指导提示词（{len(articles)} 篇）...")
        generated = self.llm.chat(
            analysis_prompt,
            temperature=self.temperature,
            system_message="你是资深社论编辑与写作风格分析专家，擅长提炼文风并产出可执行的写作指导提示词。",
        )
        if not generated or not generated.strip():
            raise RuntimeError("大模型未返回有效内容，生成失败")

        generated = generated.strip()

        if output_path:
            out = Path(output_path)
            # 若传入的是目录（已存在的目录，或无 .txt 后缀），则在其中生成默认文件名
            if out.is_dir() or out.suffix.lower() != ".txt":
                out.mkdir(parents=True, exist_ok=True)
                out = out / f"shelun_style_guide_{source}.txt"
        else:
            out = self._output_path(source)
        out.parent.mkdir(parents=True, exist_ok=True)

        header = (
            f"# 文风总结写作指导（自动生成）\n"
            f"# 来源: {source_label(source)} ({source})\n"
            f"# 样本数: {len(articles)} 篇\n"
            f"# 生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"# 说明: 基于样本社论文风提炼，可直接作为写作模型的风格模板使用。\n\n"
        )
        out.write_text(header + generated + "\n", encoding="utf-8")

        print(f"写作指导提示词已生成: {out}")
        return generated, out
