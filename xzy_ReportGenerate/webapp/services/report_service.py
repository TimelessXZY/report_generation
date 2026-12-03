#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
报告生成服务（带进度的分阶段执行 + 后台任务管理）。

设计目标：
- 复用项目已有的 TweetClustering / PlanWriteAgent / 各类落盘逻辑；
- 将原本一体化的 generate_report 拆成可观察的阶段，便于前端展示进度；
- 在“观点生成”阶段即产出“观点文档（arguments markdown）”，供用户下载；
- 全流程结束后产出“最终报告”，供前端展示与下载。

任务在后台线程执行，前端通过轮询 /api/report/status/<job_id> 获取进度。
"""

import copy
import threading
from concurrent.futures import ThreadPoolExecutor
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from webapp import config

# 复用主系统的模块（运行时父目录已加入 sys.path，见 webapp/app.py）
from models_inference.api_model import APIModel
from tweet_clustering_report_clean import TweetClustering, generate_report
from modules.plan_write_agent import resolve_writing_mode



# 阶段定义（顺序展示在前端进度条）
STAGES = [
    {"key": "rewrite", "label": "查询改写与语义检索"},
    {"key": "cluster", "label": "段落聚类分析"},
    {"key": "argument", "label": "多角色观点生成"},
    {"key": "draft", "label": "无风格素材整理"},
    {"key": "writing", "label": "最终文章写作"},
    {"key": "audit", "label": "事实与覆盖核查"},
    {"key": "done", "label": "完成"},
]


# ----------------------------------------------------------------------------
# 聚类工具单例（向量模型只加载一次）
# ----------------------------------------------------------------------------
_clustering_tool: Optional[TweetClustering] = None
_tool_lock = threading.Lock()


def get_clustering_tool() -> TweetClustering:
    """惰性创建并复用 TweetClustering 实例。"""
    global _clustering_tool
    with _tool_lock:
        if _clustering_tool is None:
            _clustering_tool = TweetClustering(
                es_host=config.ES_HOST,
                es_port=config.ES_PORT,
                model_path=config.MODEL_PATH,
                llm_api_key=config.REPORT_LLM_API_KEY,
                paragraph_index=config.PARAGRAPH_INDEX,
                article_index=config.ARTICLE_INDEX,
            )
            # 使用 webapp 统一大模型配置（model / key / url）
            _clustering_tool.llm = APIModel(
                model=config.REPORT_LLM_MODEL,
                api_key=config.REPORT_LLM_API_KEY,
                api_url=config.REPORT_LLM_API_URL,
            )
        return _clustering_tool


# ----------------------------------------------------------------------------
# 任务对象
# ----------------------------------------------------------------------------
class ReportJob:
    """单次报告生成任务的状态容器。"""

    def __init__(self, query: str, report_style: str, size: int,
                 eps: float, min_samples: int, writing_mode=None):
        self.id = uuid.uuid4().hex
        self.query = query
        self.report_style = report_style
        self.writing_mode = resolve_writing_mode(report_style, writing_mode)
        self.stages = [dict(stage) for stage in STAGES if stage["key"] != "draft" or self.writing_mode == "lora"]
        if self.writing_mode == "api":
            next(s for s in self.stages if s["key"] == "audit")["label"] = "统稿润色与自评"
        self.size = size
        self.eps = eps
        self.min_samples = min_samples

        self.status = "pending"  # pending | running | succeeded | failed
        self.stage = "rewrite"
        self.stage_index = 0
        self.message = "任务已创建，等待开始"
        self.error: Optional[str] = None

        self.logs: List[str] = []

        # 中间与最终产物
        self.arguments_markdown: Optional[str] = None
        self.arguments_ready = False
        self.final_markdown: Optional[str] = None
        self.final_report: Optional[Dict[str, Any]] = None
        self.report_ready = False
        self.stats: Dict[str, Any] = {}

        self.created_at = datetime.now()
        self.updated_at = datetime.now()
        self._lock = threading.Lock()

    def set_stage(self, stage_key: str, message: str) -> None:
        with self._lock:
            self.stage = stage_key
            self.stage_index = next(
                (i for i, s in enumerate(self.stages) if s["key"] == stage_key), 0
            )
            self.message = message
            self.updated_at = datetime.now()
        self.log(message)

    def log(self, text: str) -> None:
        stamped = f"[{datetime.now().strftime('%H:%M:%S')}] {text}"
        with self._lock:
            self.logs.append(stamped)
            if len(self.logs) > 200:
                self.logs = self.logs[-200:]
        print(f"[job {self.id[:8]}] {text}")

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "id": self.id,
                "query": self.query,
                "report_style": self.report_style,
                "status": self.status,
                "stage": self.stage,
                "stage_index": self.stage_index,
                "stages": self.stages,
                "writing_mode": self.writing_mode,
                "message": self.message,
                "error": self.error,
                "logs": list(self.logs),
                "arguments_ready": self.arguments_ready,
                "arguments_markdown": self.arguments_markdown if self.arguments_ready else None,
                "structured_draft": copy.deepcopy((self.final_report or {}).get("writing_meta", {}).get("structured_draft")),
                "report_ready": self.report_ready,
                "final_markdown": self.final_markdown if self.report_ready else None,
                "stats": copy.deepcopy(self.stats),
                "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S"),
                "updated_at": self.updated_at.strftime("%Y-%m-%d %H:%M:%S"),
            }


# ----------------------------------------------------------------------------
# 任务管理器
# ----------------------------------------------------------------------------
class JobManager:
    def __init__(self) -> None:
        self._jobs: Dict[str, ReportJob] = {}
        self._lock = threading.Lock()
        # One pipeline at a time: share BGE/model safely and bound GPU memory.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="report")

    def create(self, query: str, report_style: str, size: int,
               eps: float, min_samples: int, writing_mode=None) -> ReportJob:
        job = ReportJob(query, report_style, size, eps, min_samples, writing_mode)
        with self._lock:
            if sum(j.status in {"pending", "running"} for j in self._jobs.values()) >= 8:
                raise RuntimeError("报告队列已满，请稍后再试")
            # Bound memory retained by completed jobs.
            completed = [key for key, item in self._jobs.items() if item.status in {"succeeded", "failed"}]
            for key in completed[:-49]:
                self._jobs.pop(key, None)
            self._jobs[job.id] = job
        self._executor.submit(self._run, job)
        return job

    def get(self, job_id: str) -> Optional[ReportJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def _run(self, job: ReportJob) -> None:
        try:
            with job._lock:
                job.status = "running"
            _run_report_pipeline(job)
            with job._lock:
                job.status = "succeeded"
            job.set_stage("done", "报告生成完成")
        except Exception as e:  # noqa: BLE001
            import traceback
            with job._lock:
                job.status = "failed"
                job.error = str(e)
                job.message = "报告生成失败；已完成的观点文档仍可查看与下载" if job.arguments_ready else "报告生成失败"
            job.log(f"生成失败: {e}")
            job.log(traceback.format_exc())


# ----------------------------------------------------------------------------
# 分阶段生成流程（复刻 generate_report，但带进度与中间产物）
# ----------------------------------------------------------------------------
def _run_report_pipeline(job: ReportJob) -> None:
    tool = get_clustering_tool()

    def on_arguments(markdown):
        with job._lock:
            job.arguments_markdown = markdown
            job.arguments_ready = True
        job.log("观点文档已生成，可查看或下载")

    result = generate_report(
        clustering_tool=tool, query=job.query, report_style=job.report_style,
        size=job.size, eps=job.eps, min_samples=job.min_samples,
        output_path=str(config.REPORTS_DIR),
        progress=job.set_stage, arguments_ready=on_arguments, evaluate=False,
        writing_mode=job.writing_mode,
    )
    if not result.get("success"):
        raise RuntimeError(result.get("message") or "报告生成失败")
    report = result["report"]
    with job._lock:
        job.final_report = report
        job.final_markdown = report["summary"]
        job.report_ready = True
        job.stats = report["stats"]
    job.log("完整报告和中间材料已保存")


# 全局任务管理器
job_manager = JobManager()
