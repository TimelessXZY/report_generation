#!/usr/bin/env python3
"""Convert exported zaobao JSONL files on the Desktop into Word documents."""

from __future__ import annotations

import glob
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Optional
from xml.sax.saxutils import escape

DESKTOP = Path(os.environ.get("DOCX_DIR", str(Path.home() / "Desktop"))).expanduser()
CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>
"""
RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""
DOC_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>
"""
STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/>
        <w:sz w:val="21"/>
        <w:szCs w:val="21"/>
      </w:rPr>
    </w:rPrDefault>
    <w:pPrDefault>
      <w:pPr>
        <w:spacing w:after="80" w:line="276" w:lineRule="auto"/>
      </w:pPr>
    </w:pPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:styleId="Normal" w:default="1">
    <w:name w:val="Normal"/>
    <w:qFormat/>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Title">
    <w:name w:val="Title"/>
    <w:basedOn w:val="Normal"/>
    <w:qFormat/>
    <w:pPr>
      <w:spacing w:before="0" w:after="240"/>
      <w:jc w:val="center"/>
    </w:pPr>
    <w:rPr>
      <w:b/>
      <w:sz w:val="36"/>
      <w:szCs w:val="36"/>
    </w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:qFormat/>
    <w:pPr>
      <w:keepNext/>
      <w:spacing w:before="200" w:after="80"/>
      <w:outlineLvl w:val="0"/>
    </w:pPr>
    <w:rPr>
      <w:b/>
      <w:sz w:val="28"/>
      <w:szCs w:val="28"/>
      <w:color w:val="1F4E79"/>
    </w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Meta">
    <w:name w:val="Meta"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr>
      <w:spacing w:after="80"/>
    </w:pPr>
    <w:rPr>
      <w:sz w:val="18"/>
      <w:szCs w:val="18"/>
      <w:color w:val="666666"/>
    </w:rPr>
  </w:style>
</w:styles>
"""


def latest_jsonl(pattern: str) -> Path:
    paths = sorted(glob.glob(str(DESKTOP / pattern)))
    if not paths:
        raise FileNotFoundError(f"桌面上找不到 {pattern}")
    return Path(paths[-1])


def load_articles(path: Path):
    articles = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name} 第 {line_no} 行不是合法 JSON") from exc
            articles.append(obj)
    return articles


def one_line(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\x00", "")).strip()


def xml_text(text: str) -> str:
    cleaned = (text or "").replace("\x00", "")
    cleaned = re.sub(r"[^\S\n]+", " ", cleaned).strip()
    return escape(cleaned, {"'": "&apos;", '"': "&quot;"})


def para(text: str, style: Optional[str] = None) -> str:
    chunks = []
    raw = text if text else ""
    for part in raw.split("\n"):
        inner = xml_text(part)
        if not inner:
            continue
        ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
        chunks.append(f"<w:p>{ppr}<w:r><w:t>{inner}</w:t></w:r></w:p>")
    return "".join(chunks)


def hyperlink_para(label: str, url: str) -> str:
    if not url:
        return para(f"{label}（无）", "Meta")
    return para(f"{label}{url}", "Meta")


def build_document_xml(title: str, subtitle: str, articles) -> str:
    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">',
        "<w:body>",
        para(title, "Title"),
        para(subtitle, "Meta"),
        para(f"共 {len(articles)} 篇。每篇含标题、日期、链接与正文。", "Meta"),
    ]
    for i, art in enumerate(articles, 1):
        heading = one_line(art.get("title") or "") or f"无标题文章 {art.get('id', i)}"
        parts.append(para(f"{i}. {heading}", "Heading1"))
        meta_bits = [
            f"日期：{one_line(str(art.get('publish_date') or '未知'))}",
            f"作者：{one_line(art.get('author') or '') or '未知'}",
            f"编号：{one_line(str(art.get('id') or ''))}",
        ]
        if art.get("channel"):
            meta_bits.append(f"频道：{one_line(art.get('channel'))}")
        if art.get("url_cls"):
            meta_bits.append(f"栏目：{one_line(art.get('url_cls'))}")
        parts.append(para(" ｜ ".join(meta_bits), "Meta"))
        parts.append(hyperlink_para("链接：", one_line(art.get("url") or "")))
        body = (art.get("text") or "").strip()
        if body:
            for block in re.split(r"\n{2,}|\n", body):
                block = block.strip()
                if block:
                    parts.append(para(block))
        else:
            parts.append(para("（这篇没有检索到正文）", "Meta"))
    parts.append("<w:sectPr><w:pgSz w:w='11906' w:h='16838'/><w:pgMar w:top='1440' w:right='1440' w:bottom='1440' w:left='1440'/></w:sectPr>")
    parts.append("</w:body></w:document>")
    return "".join(parts)


def write_docx(out_path: Path, title: str, subtitle: str, articles) -> None:
    document_xml = build_document_xml(title, subtitle, articles)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", CONTENT_TYPES)
        zf.writestr("_rels/.rels", RELS)
        zf.writestr("word/_rels/document.xml.rels", DOC_RELS)
        zf.writestr("word/styles.xml", STYLES)
        zf.writestr("word/document.xml", document_xml.encode("utf-8"))


CHUNK_SIZE = 800


def convert_one(pattern: str, docx_name: str, title: str, subtitle: str) -> Optional[Path]:
    try:
        src = latest_jsonl(pattern)
    except FileNotFoundError as exc:
        print(f"跳过：{exc}")
        return None
    articles = load_articles(src)
    out = DESKTOP / docx_name
    write_docx(out, title, subtitle, articles)
    print(f"已读取 {src.name}（{len(articles)} 篇）")
    print(f"已生成 {out}")
    return out


def convert_chunked(pattern: str, docx_stem: str, title: str, subtitle: str) -> None:
    try:
        src = latest_jsonl(pattern)
    except FileNotFoundError as exc:
        print(f"跳过：{exc}")
        return
    articles = load_articles(src)
    print(f"已读取 {src.name}（{len(articles)} 篇）")
    if not articles:
        print("没有文章可转换")
        return
    total_parts = (len(articles) + CHUNK_SIZE - 1) // CHUNK_SIZE
    for part in range(total_parts):
        chunk = articles[part * CHUNK_SIZE : (part + 1) * CHUNK_SIZE]
        start_no = part * CHUNK_SIZE + 1
        end_no = part * CHUNK_SIZE + len(chunk)
        name = f"{docx_stem}_{part + 1:02d}.docx" if total_parts > 1 else f"{docx_stem}.docx"
        out = DESKTOP / name
        part_title = title if total_parts == 1 else f"{title}（第 {part + 1}/{total_parts} 册）"
        part_sub = subtitle + f" 本册为第 {start_no}–{end_no} 篇，共 {len(articles)} 篇。"
        write_docx(out, part_title, part_sub, chunk)
        print(f"已生成 {out}（{len(chunk)} 篇）")


def _paragraphs(document_xml: str):
    return re.findall(r"<w:p\b[^>]*>.*?</w:p>", document_xml, flags=re.DOTALL)


def _para_has_text(p: str) -> bool:
    texts = re.findall(r"<w:t\b[^>]*>(.*?)</w:t>", p, flags=re.DOTALL)
    joined = re.sub(r"\s+", "", "".join(texts))
    return bool(joined)


def clean_docx_file(path: Path) -> int:
    """Remove empty Word paragraphs in place. Returns how many were deleted."""
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        xml = zf.read("word/document.xml").decode("utf-8")
        others = {name: zf.read(name) for name in names if name != "word/document.xml"}
    paras = _paragraphs(xml)
    kept = [p for p in paras if _para_has_text(p)]
    removed = len(paras) - len(kept)
    if removed <= 0:
        return 0
    new_xml = re.sub(
        r"(<w:body[^>]*>).*(<w:sectPr\b.*?</w:sectPr>)",
        lambda m: m.group(1) + "".join(kept) + m.group(2),
        xml,
        count=1,
        flags=re.DOTALL,
    )
    tmp = path.with_suffix(".docx.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in others.items():
            zf.writestr(name, data)
        zf.writestr("word/document.xml", new_xml.encode("utf-8"))
    tmp.replace(path)
    return removed


def clean_folder_docx(folder: Path) -> None:
    folder = folder.expanduser()
    if not folder.is_dir():
        print(f"目录不存在：{folder}")
        return
    paths = sorted(
        p
        for p in folder.glob("*.docx")
        if not p.name.startswith("~$") and not p.name.startswith(".")
    )
    if not paths:
        print(f"{folder} 里没有找到 .docx 文件")
        return
    print(f"正在清理：{folder}")
    for path in paths:
        removed = clean_docx_file(path)
        print(f"{path.name}: 删除空段落 {removed} 个")


def main():
    import sys

    if "--clean-blank" in sys.argv:
        extra = [a for a in sys.argv[1:] if a != "--clean-blank"]
        folder = Path(extra[0]).expanduser() if extra else DESKTOP
        clean_folder_docx(folder)
        return

    convert_one(
        "zaobao_port_articles_*.jsonl",
        "早报_港口相关文章.docx",
        "联合早报：港口相关文章",
        "检索条件：标题含 港口 / 港务集团 / 集装箱 / 航运 / 码头 / 巴西班让 / 新加坡港。来源为联合早报历史新闻，仅供课题研究。",
    )
    convert_one(
        "zaobao_hotspot_articles_*.jsonl",
        "早报_热点事件相关文章.docx",
        "联合早报：热点事件相关文章",
        "检索条件：标题或正文含 热点事件 / 突发事件 / 重大事件。这是短语命中，不是已标注的热点专题库。来源为联合早报历史新闻，仅供课题研究。",
    )
    convert_chunked(
        "zaobao_singapore_news_*.jsonl",
        "早报_新加坡时政社会新闻_2025起",
        "联合早报：新加坡时政/社会新闻",
        "范围：2025 年 1 月 1 日及以后的新加坡新闻与即时新闻，已排除财经、副刊、论坛、娱乐、体育。来源为联合早报，仅供课题研究。",
    )


if __name__ == "__main__":
    main()
