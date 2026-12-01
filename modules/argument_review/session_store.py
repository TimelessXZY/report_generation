#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""审阅会话持久化。"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from .models import ReviewSession
from .sanitize import sanitize_session_dict


class ReviewSessionStore:
    """将专家审阅会话保存为 JSON，便于暂停与恢复工作流。"""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        if base_dir is None:
            base_dir = Path(__file__).resolve().parent.parent.parent / "review_sessions"
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _safe_query(self, query: str) -> str:
        safe = re.sub(r"[^\w\s-]", "", query).strip()[:40]
        return re.sub(r"[\s]+", "_", safe) or "query"

    def default_path(self, query: str, report_style: str) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"review_{self._safe_query(query)}_{report_style}_{timestamp}.json"
        return self.base_dir / filename

    def save(self, session: ReviewSession, path: Optional[Path] = None) -> Path:
        session.touch()
        out = Path(path) if path else self.default_path(session.query, session.report_style)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = sanitize_session_dict(session.to_dict())
        with out.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return out

    def load(self, path: Path) -> ReviewSession:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"审阅会话文件不存在: {p}")
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return ReviewSession.from_dict(data)
