#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文风总结写作指导生成 —— 独立入口脚本。

读取 shelun_articles/template/<source>/ 下的社论文章，
由大模型提炼文风，生成写作指导提示词到 prompts/ 目录。

该脚本独立于报告生成系统，不依赖 Elasticsearch / 向量模型。
"""

from modules.runtime_secrets import get_api_key
import argparse
from pathlib import Path
from typing import Optional

from models_inference.api_model import APIModel
from modules.style_guide_generator import (
    DEFAULT_ARTICLES_ROOT,
    StyleGuideGenerator,
    source_label,
)


def load_prompt(prompt_name: str, prompts_dir: Optional[Path] = None) -> str:
    """从 prompts 目录加载 prompt 模板（与主系统约定一致）。"""
    if prompts_dir is None:
        prompts_dir = Path(__file__).resolve().parent / "prompts"
    prompt_file = Path(prompts_dir) / f"{prompt_name}.txt"
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt文件不存在: {prompt_file}")
    with prompt_file.open("r", encoding="utf-8") as f:
        return f.read().strip()


def main():
    parser = argparse.ArgumentParser(description="文风总结写作指导提示词生成器")
    parser.add_argument(
        "--source",
        type=str,
        default="pengpai",
        help="来源子文件夹名（如 pengpai 澎湃 / zaobao 联合早报）",
    )
    parser.add_argument(
        "--articles_root",
        type=str,
        default=str(DEFAULT_ARTICLES_ROOT),
        help="社论样本根目录（默认 shelun_articles/template）",
    )
    parser.add_argument(
        "--reference_prompt",
        type=str,
        default="shelun_report_prompt",
        help="参考模板 prompt 名（默认 shelun_report_prompt）",
    )
    parser.add_argument(
        "--max_articles",
        type=int,
        default=40,
        help="参与分析的最大文章数（默认 40，0 表示不限制）",
    )
    parser.add_argument(
        "--max_chars_per_article",
        type=int,
        default=1600,
        help="每篇文章参与分析的最大字符数（默认 1600）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="输出文件路径（默认 prompts/shelun_style_guide_<source>.txt）",
    )
    parser.add_argument(
        "--llm_api_key",
        type=str,
        default="",
        help="大模型 API 密钥（留空则用脚本内默认值）",
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default="Qwen/Qwen2.5-72B-Instruct",
        help="大模型名称",
    )
    parser.add_argument(
        "--llm_api_url",
        type=str,
        default="https://api.siliconflow.cn/v1",
        help="大模型 API 地址",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="生成温度（默认 0.3）",
    )
    args = parser.parse_args()

    api_key = args.llm_api_key or get_api_key("legacy")
    llm = APIModel(model=args.llm_model, api_key=api_key, api_url=args.llm_api_url)

    generator = StyleGuideGenerator(
        llm=llm,
        load_prompt_func=load_prompt,
        articles_root=Path(args.articles_root),
        temperature=args.temperature,
    )

    print("=" * 60)
    print("文风总结写作指导生成")
    print("=" * 60)
    print(f"来源:        {source_label(args.source)} ({args.source})")
    print(f"样本根目录:  {args.articles_root}")
    print(f"参考模板:    {args.reference_prompt}")
    print(f"最大文章数:  {args.max_articles or '不限'}")
    print("=" * 60)

    max_articles = args.max_articles if args.max_articles > 0 else None
    output_path = Path(args.output) if args.output else None

    _, out_path = generator.generate(
        source=args.source,
        reference_prompt_name=args.reference_prompt,
        max_articles=max_articles,
        max_chars_per_article=args.max_chars_per_article,
        output_path=output_path,
    )

    print("\n" + "=" * 60)
    print("生成完成")
    print(f"输出文件: {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
