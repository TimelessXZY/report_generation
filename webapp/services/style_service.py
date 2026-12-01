#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
写作模版（文风写作指导）生成服务。

封装 modules.style_guide_generator.StyleGuideGenerator，
为 Web 端提供：
- 可用来源（样本子文件夹）列举；
- 已生成模版列举；
- 后台异步生成文风写作指导提示词。
"""

import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from webapp import config

from models_inference.api_model import APIModel
from modules.style_guide_generator import StyleGuideGenerator, source_label
from tweet_clustering_report_clean import load_prompt


def list_sources() -> List[Dict[str, str]]:
    """列举样本根目录下可用的来源子文件夹。"""
    root = config.STYLE_ARTICLES_ROOT
    sources: List[Dict[str, str]] = []
    try:
        if root.exists() and root.is_dir():
            for child in sorted(root.iterdir()):
                if child.is_dir():
                    sources.append({"name": child.name, "label": source_label(child.name)})
    except Exception:
        pass
    return sources


def list_generated_templates() -> List[Dict[str, Any]]:
    """列举已经生成的写作模版文件。"""
    out_dir = config.STYLE_OUTPUT_DIR
    templates: List[Dict[str, Any]] = []
    try:
        if out_dir.exists():
            for path in sorted(out_dir.glob("*.txt")):
                stat = path.stat()
                templates.append({
                    "name": path.name,
                    "size": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                })
    except Exception:
        pass
    return templates


def get_template_path(name: str) -> Optional[Path]:
    """安全地按文件名定位已生成的模版文件（防目录穿越）。"""
    out_dir = config.STYLE_OUTPUT_DIR.resolve()
    candidate = (out_dir / Path(name).name).resolve()
    if candidate.parent == out_dir and candidate.exists():
        return candidate
    return None


# ----------------------------------------------------------------------------
# 异步生成任务
# ----------------------------------------------------------------------------
class StyleJob:
    def __init__(self, source: str, max_articles: int, max_chars: int,
                 temperature: float):
        self.id = uuid.uuid4().hex
        self.source = source
        self.max_articles = max_articles
        self.max_chars = max_chars
        self.temperature = temperature

        self.status = "running"  # running | succeeded | failed
        self.message = "正在读取样本并生成写作模版..."
        self.error: Optional[str] = None
        self.content: Optional[str] = None
        self.output_file: Optional[str] = None
        self.created_at = datetime.now()
        self._lock = threading.Lock()

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "id": self.id,
                "source": self.source,
                "source_label": source_label(self.source),
                "status": self.status,
                "message": self.message,
                "error": self.error,
                "content": self.content,
                "output_file": self.output_file,
                "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            }


class StyleJobManager:
    def __init__(self) -> None:
        self._jobs: Dict[str, StyleJob] = {}
        self._lock = threading.Lock()

    def create(self, source: str, max_articles: int, max_chars: int,
               temperature: float) -> StyleJob:
        job = StyleJob(source, max_articles, max_chars, temperature)
        with self._lock:
            self._jobs[job.id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def get(self, job_id: str) -> Optional[StyleJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def _run(self, job: StyleJob) -> None:
        try:
            llm = APIModel(
                model=config.STYLE_LLM_MODEL,
                api_key=config.STYLE_LLM_API_KEY,
                api_url=config.STYLE_LLM_API_URL,
            )
            generator = StyleGuideGenerator(
                llm=llm,
                load_prompt_func=load_prompt,
                articles_root=config.STYLE_ARTICLES_ROOT,
                temperature=job.temperature,
                model_max_tokens=config.STYLE_MODEL_MAX_TOKENS,
                output_reserve_tokens=config.STYLE_OUTPUT_RESERVE_TOKENS,
                tokenizer_path=config.STYLE_TOKENIZER_PATH,
            )
            config.STYLE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

            def on_progress(msg: str) -> None:
                with job._lock:
                    job.message = msg

            content, out_path = generator.generate(
                source=job.source,
                reference_prompt_name="shelun_report_prompt",
                max_articles=job.max_articles if job.max_articles > 0 else None,
                max_chars_per_article=job.max_chars,
                output_path=config.STYLE_OUTPUT_DIR,
                progress_callback=on_progress,
            )
            with job._lock:
                job.content = content
                job.output_file = Path(out_path).name
                job.status = "succeeded"
                job.message = "写作模版生成完成"
        except Exception as e:  # noqa: BLE001
            with job._lock:
                job.status = "failed"
                job.error = str(e)
                job.message = f"生成失败: {e}"


style_job_manager = StyleJobManager()
