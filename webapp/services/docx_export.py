#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Markdown -> Word(.docx) 转换工具。

实现一个轻量级的 Markdown 子集渲染器，覆盖报告/观点文档常见语法：
- 标题（# / ## / ### / ...）
- 无序列表（- / *）与有序列表（1. 2. ...）
- 粗体 **text**
- 水平分割线 ---
- 普通段落

返回内存中的 .docx 字节流，便于 Flask 直接作为附件下载。
"""

import io
import re
from typing import List

from docx import Document
from docx.shared import Pt, RGBColor

_BOLD_PATTERN = re.compile(r"\*\*(.+?)\*\*")
_ORDERED_PATTERN = re.compile(r"^(\d+)[.)]\s+(.*)$")
_UNORDERED_PATTERN = re.compile(r"^[-*]\s+(.*)$")


def _add_runs_with_bold(paragraph, text: str) -> None:
    """把含 **粗体** 标记的文本拆分成多个 run 写入段落。"""
    pos = 0
    for match in _BOLD_PATTERN.finditer(text):
        if match.start() > pos:
            paragraph.add_run(text[pos:match.start()])
        bold_run = paragraph.add_run(match.group(1))
        bold_run.bold = True
        pos = match.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])


def markdown_to_docx_bytes(markdown_text: str, title: str = "") -> bytes:
    """
    将 markdown 文本渲染成 .docx 字节流。

    Args:
        markdown_text: markdown 源文本
        title: 可选的文档大标题（写在最前面）

    Returns:
        .docx 文件的二进制内容
    """
    document = Document()

    # 设置正文中文默认字体
    normal_style = document.styles["Normal"]
    normal_style.font.name = "宋体"
    normal_style.font.size = Pt(11)

    if title:
        heading = document.add_heading(title, level=0)
        for run in heading.runs:
            run.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)

    lines: List[str] = (markdown_text or "").splitlines()

    for raw_line in lines:
        line = raw_line.rstrip()
        stripped = line.strip()

        if not stripped:
            continue

        # 水平分割线
        if re.fullmatch(r"-{3,}|\*{3,}|_{3,}", stripped):
            document.add_paragraph().add_run("").add_break()
            continue

        # 标题
        heading_match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading_match:
            level = min(len(heading_match.group(1)), 4)
            text = heading_match.group(2).strip()
            document.add_heading(text, level=level)
            continue

        # 有序列表
        ordered_match = _ORDERED_PATTERN.match(stripped)
        if ordered_match:
            para = document.add_paragraph(style="List Number")
            _add_runs_with_bold(para, ordered_match.group(2).strip())
            continue

        # 无序列表
        unordered_match = _UNORDERED_PATTERN.match(stripped)
        if unordered_match:
            para = document.add_paragraph(style="List Bullet")
            _add_runs_with_bold(para, unordered_match.group(1).strip())
            continue

        # 普通段落
        para = document.add_paragraph()
        _add_runs_with_bold(para, stripped)

    buffer = io.BytesIO()
    document.save(buffer)
    buffer.seek(0)
    return buffer.read()
