from .models import (
    AgentClaim,
    AgenticClusterResult,
    Claim,
    DebateMove,
    EvidenceRef,
    FactVerdict,
    GameResult,
)
from .workflow import run_agentic_report_game
from .metrics import build_and_save_run_metrics, compute_run_metrics, metrics_from_artifacts_dir

# llm_judge 延迟导入，避免 `python -m modules.agentic_report.llm_judge` 触发 runpy 警告

__all__ = [
    # v1 兼容
    "AgentClaim",
    "AgenticClusterResult",
    # v2 新增
    "Claim",
    "DebateMove",
    "EvidenceRef",
    "FactVerdict",
    "GameResult",
    # 主入口
    "run_agentic_report_game",
    # 单跑量化
    "build_and_save_run_metrics",
    "compute_run_metrics",
    "metrics_from_artifacts_dir",
    # 终稿 LLM 评测
    "build_and_save_llm_judge",
    "llm_judge_from_artifacts_dir",
]


def __getattr__(name: str):
    if name in {"build_and_save_llm_judge", "llm_judge_from_artifacts_dir"}:
        from . import llm_judge as _llm_judge

        return getattr(_llm_judge, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

