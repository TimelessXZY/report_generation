#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
报告生成系统 Web 可视化界面（Flask 后端）。

功能：
- 主界面：展示 ES 索引中的文章数量与段落数量；
- 报告生成：输入主题 -> 分阶段生成 -> 展示观点文档（可下载 Word）-> 展示最终报告（可下载 Word）；
- 写作模版生成：基于社论样本提炼文风写作指导提示词，可在线查看并下载。

启动：
    cd xzy_ReportGenerate
    python -m webapp.app
或：
    bash webapp/run_webapp.sh
"""

import sys
from io import BytesIO
from pathlib import Path

# 将项目根目录加入 sys.path，使 webapp 能复用主系统模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_file,
    abort,
)

from webapp import config
from webapp.services import es_stats
from webapp.services import report_service
from webapp.services import style_service
from webapp.services.docx_export import markdown_to_docx_bytes
from webapp.services.benchmark_service import get_benchmark
from modules.style_controller import get_style_controller
from modules.plan_write_agent import resolve_writing_mode

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False


# ---------------------------------------------------------------------------
# 页面
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", benchmark=get_benchmark())


@app.route("/api/benchmark")
def api_benchmark():
    return jsonify(get_benchmark())


# ---------------------------------------------------------------------------
# 系统统计
# ---------------------------------------------------------------------------
@app.route("/api/stats")
def api_stats():
    return jsonify(es_stats.get_index_stats())


# ---------------------------------------------------------------------------
# 报告生成
# ---------------------------------------------------------------------------
@app.route("/api/report/generate", methods=["POST"])
def api_report_generate():
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"message": "请求必须是 JSON 对象"}), 400
    if not isinstance(data.get("query", ""), str):
        return jsonify({"message": "报告主题必须是文本"}), 400
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"success": False, "message": "请输入报告主题"}), 400
    if len(query) > 500:
        return jsonify({"message": "报告主题不能超过 500 字"}), 400

    report_style = data.get("report_style") or "shelun"
    if not isinstance(report_style, str):
        return jsonify({"message": "报告风格无效"}), 400
    report_style = report_style.strip().lower()
    if report_style not in {"shelun", "gongwen"}:
        report_style = "shelun"

    try:
        writing_mode = resolve_writing_mode(report_style, data.get("writing_mode"))
    except (ValueError, TypeError):
        return jsonify({"message": "写作模式必须是 lora 或 api；公文仅支持 api"}), 400

    try:
        size = int(data.get("size") or config.DEFAULT_SIZE)
    except (TypeError, ValueError):
        size = config.DEFAULT_SIZE
    try:
        eps = float(data.get("eps") or config.DEFAULT_EPS)
    except (TypeError, ValueError):
        eps = config.DEFAULT_EPS
    try:
        min_samples = int(data.get("min_samples") or config.DEFAULT_MIN_SAMPLES)
    except (TypeError, ValueError):
        min_samples = config.DEFAULT_MIN_SAMPLES

    if not (20 <= size <= 1000 and 0.05 <= eps <= 1 and 2 <= min_samples <= 20):
        return jsonify({"message": "参数范围：段落数 20–1000，eps 0.05–1，min_samples 2–20"}), 400
    try:
        job = report_service.job_manager.create(query=query, report_style=report_style,
                                               size=size, eps=eps, min_samples=min_samples,
                                               writing_mode=writing_mode)
    except RuntimeError as exc:
        return jsonify({"message": str(exc)}), 503
    return jsonify({"success": True, "job_id": job.id})


@app.route("/api/report/writer")
def api_report_writer():
    return jsonify(get_style_controller().status())


@app.route("/api/report/<job_id>/draft.json")
def api_report_draft(job_id):
    job = report_service.job_manager.get(job_id)
    if job is None or not job.final_report:
        abort(404)
    draft = job.final_report.get("writing_meta", {}).get("structured_draft")
    if not draft:
        abort(404)
    from modules.style_controller import INSTRUCTION
    return jsonify({"instruction": INSTRUCTION, "input": draft})


@app.route("/api/report/status/<job_id>")
def api_report_status(job_id: str):
    job = report_service.job_manager.get(job_id)
    if job is None:
        return jsonify({"success": False, "message": "任务不存在"}), 404
    return jsonify({"success": True, "job": job.to_dict()})


@app.route("/api/report/<job_id>/arguments.docx")
def api_report_arguments_docx(job_id: str):
    job = report_service.job_manager.get(job_id)
    if job is None or not job.arguments_ready or not job.arguments_markdown:
        abort(404)
    docx_bytes = markdown_to_docx_bytes(job.arguments_markdown, title="观点生成文档")
    filename = f"观点文档_{job.query}_{job.report_style}.docx"
    return _send_docx(docx_bytes, filename)


@app.route("/api/report/<job_id>/report.docx")
def api_report_report_docx(job_id: str):
    job = report_service.job_manager.get(job_id)
    if job is None or not job.report_ready or not job.final_markdown:
        abort(404)
    title = job.final_report.get("title", "最终报告") if job.final_report else "最终报告"
    docx_bytes = markdown_to_docx_bytes(job.final_markdown, title=title)
    filename = f"最终报告_{job.query}_{job.report_style}.docx"
    return _send_docx(docx_bytes, filename)


# ---------------------------------------------------------------------------
# 写作模版生成
# ---------------------------------------------------------------------------
@app.route("/api/style/sources")
def api_style_sources():
    return jsonify({
        "sources": style_service.list_sources(),
        "articles_root": str(config.STYLE_ARTICLES_ROOT),
        "templates": style_service.list_generated_templates(),
    })


@app.route("/api/style/generate", methods=["POST"])
def api_style_generate():
    data = request.get_json(silent=True) or {}
    source = (data.get("source") or "").strip()
    if not source:
        return jsonify({"success": False, "message": "请选择或输入样本来源"}), 400

    try:
        max_articles = int(data.get("max_articles") or 40)
    except (TypeError, ValueError):
        max_articles = 40
    try:
        max_chars = int(data.get("max_chars") or 1600)
    except (TypeError, ValueError):
        max_chars = 1600
    try:
        temperature = float(data.get("temperature") or 0.3)
    except (TypeError, ValueError):
        temperature = 0.3

    job = style_service.style_job_manager.create(
        source=source,
        max_articles=max_articles,
        max_chars=max_chars,
        temperature=temperature,
    )
    return jsonify({"success": True, "job_id": job.id})


@app.route("/api/style/status/<job_id>")
def api_style_status(job_id: str):
    job = style_service.style_job_manager.get(job_id)
    if job is None:
        return jsonify({"success": False, "message": "任务不存在"}), 404
    return jsonify({"success": True, "job": job.to_dict()})


@app.route("/api/style/<job_id>/download.docx")
def api_style_download_docx(job_id: str):
    job = style_service.style_job_manager.get(job_id)
    if job is None or job.status != "succeeded" or not job.content:
        abort(404)
    docx_bytes = markdown_to_docx_bytes(
        job.content, title=f"写作模版 - {job.source}"
    )
    filename = f"写作模版_{job.source}.docx"
    return _send_docx(docx_bytes, filename)


@app.route("/api/style/template/<path:name>")
def api_style_template(name: str):
    path = style_service.get_template_path(name)
    if path is None:
        abort(404)
    content = path.read_text(encoding="utf-8")
    return jsonify({"success": True, "name": path.name, "content": content})


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _send_docx(docx_bytes: bytes, filename: str):
    return send_file(
        BytesIO(docx_bytes),
        mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        as_attachment=True,
        download_name=filename,
    )


if __name__ == "__main__":
    import os
    host = os.environ.get("RG_WEB_HOST", "0.0.0.0")
    port = int(os.environ.get("RG_WEB_PORT", "5000"))
    debug = os.environ.get("RG_WEB_DEBUG", "0") == "1"
    print(f"启动报告生成 Web 界面: http://{host}:{port}")
    # threaded=True 以支持后台任务轮询与下载并发
    app.run(host=host, port=port, debug=debug, threaded=True)
