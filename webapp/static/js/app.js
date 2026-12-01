"use strict";

// ---------------------------------------------------------------------------
// 工具函数
// ---------------------------------------------------------------------------
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function toast(message, isError = false) {
    const el = $("#toast");
    el.textContent = message;
    el.classList.toggle("error", isError);
    el.classList.add("show");
    clearTimeout(el._timer);
    el._timer = setTimeout(() => el.classList.remove("show"), 3200);
}

async function fetchJSON(url, options) {
    const res = await fetch(url, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
        const error = new Error(data.message || `请求失败 (${res.status})`);
        error.status = res.status;
        throw error;
    }
    return data;
}

// 极简 Markdown -> HTML 渲染（标题/列表/粗体/分割线/段落）
function renderMarkdown(md) {
    if (!md) return "";
    const escape = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    const inline = (s) =>
        escape(s)
            .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
            .replace(/`([^`]+?)`/g, "<code>$1</code>");

    const lines = md.split(/\r?\n/);
    let html = "";
    let listType = null; // 'ul' | 'ol'

    const closeList = () => {
        if (listType) { html += `</${listType}>`; listType = null; }
    };

    for (let raw of lines) {
        const line = raw.trim();
        if (!line) { closeList(); continue; }

        if (/^-{3,}$/.test(line) || /^\*{3,}$/.test(line)) { closeList(); html += "<hr>"; continue; }

        const h = line.match(/^(#{1,6})\s+(.*)$/);
        if (h) { closeList(); const lv = h[1].length; html += `<h${lv}>${inline(h[2])}</h${lv}>`; continue; }

        const ol = line.match(/^(\d+)[.)]\s+(.*)$/);
        if (ol) {
            if (listType !== "ol") { closeList(); html += "<ol>"; listType = "ol"; }
            html += `<li>${inline(ol[2])}</li>`; continue;
        }
        const ul = line.match(/^[-*]\s+(.*)$/);
        if (ul) {
            if (listType !== "ul") { closeList(); html += "<ul>"; listType = "ul"; }
            html += `<li>${inline(ul[1])}</li>`; continue;
        }

        closeList();
        html += `<p>${inline(line)}</p>`;
    }
    closeList();
    return html;
}

function fmtNumber(n) {
    if (n === null || n === undefined || n < 0) return "不可用";
    return n.toLocaleString("zh-CN");
}

// ---------------------------------------------------------------------------
// 系统统计
// ---------------------------------------------------------------------------
async function loadStats() {
    const statusEl = $("#es-status");
    try {
        const data = await fetchJSON("/api/stats");
        $("#article-count").textContent = fmtNumber(data.article_count);
        $("#paragraph-count").textContent = fmtNumber(data.paragraph_count);
        $("#article-index").textContent = data.article_index;
        $("#paragraph-index").textContent = data.paragraph_index;
        $("#es-endpoint").textContent = data.es_endpoint;
        $("#es-connected").textContent = data.connected ? "已连接" : "未连接";

        const dot = statusEl.querySelector(".dot");
        const text = statusEl.querySelector(".stat-text");
        if (data.connected) {
            dot.className = "dot dot-ok";
            text.textContent = "Elasticsearch 已连接";
        } else {
            dot.className = "dot dot-bad";
            text.textContent = data.error || "Elasticsearch 未连接";
        }
    } catch (e) {
        statusEl.querySelector(".dot").className = "dot dot-bad";
        statusEl.querySelector(".stat-text").textContent = "统计加载失败";
        toast(e.message, true);
    }
}

// ---------------------------------------------------------------------------
// 页签切换
// ---------------------------------------------------------------------------
$$(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
        $$(".tab").forEach((t) => t.classList.remove("active"));
        $$(".tab-panel").forEach((p) => p.classList.remove("active"));
        tab.classList.add("active");
        $(`#panel-${tab.dataset.tab}`).classList.add("active");
    });
});

// ---------------------------------------------------------------------------
// 报告生成
// ---------------------------------------------------------------------------
let reportPoller = null;
let currentReportJob = null;
let reportPollBusy = false;

function renderStages(stages, activeIndex, status) {
    const list = $("#stage-list");
    list.innerHTML = "";
    stages.forEach((stage, i) => {
        const li = document.createElement("li");
        let cls = "";
        if (i < activeIndex || (status === "succeeded")) cls = "done";
        if (i === activeIndex && status !== "succeeded") cls = "active";
        li.className = cls;
        const badge = (i < activeIndex || status === "succeeded") ? "✓" : (i + 1);
        li.innerHTML = `<span class="stage-badge">${badge}</span><span>${stage.label}</span>`;
        list.appendChild(li);
    });
}


function updateWritingModeOptions() {
    const style = $("#report-style").value;
    const mode = $("#report-writing-mode");
    mode.querySelector('[value="lora"]').disabled = style === "gongwen";
    if (style === "gongwen") mode.value = "api";
    $("#report-writing-hint").textContent = mode.value === "lora"
        ? "材料整理成结构化草稿后，由训练后的 LoRA v2 完成整篇社论。"
        : "使用原有 API 模型分节写作、统稿和润色；公文与社论均可使用。";
}
$("#report-style").addEventListener("change", updateWritingModeOptions);
$("#report-writing-mode").addEventListener("change", updateWritingModeOptions);
updateWritingModeOptions();

function startReport() {
    const query = $("#report-query").value.trim();
    if (!query) { toast("请输入报告主题", true); return; }

    const payload = {
        query,
        report_style: $("#report-style").value,
        writing_mode: $("#report-writing-mode").value,
        size: parseInt($("#report-size").value, 10) || 200,
        eps: parseFloat($("#report-eps").value) || 0.2,
        min_samples: parseInt($("#report-min-samples").value, 10) || 3,
    };

    const btn = $("#btn-generate-report");
    btn.disabled = true;
    btn.textContent = "生成中…";

    // 重置展示
    $("#arguments-card").hidden = true;
    $("#report-card").hidden = true;
    $("#report-draft").hidden = true;
    $("#report-audit").textContent = "";
    $("#report-status-line").classList.remove("error");
    $("#report-status-line").textContent = "任务提交中…";

    fetchJSON("/api/report/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
    })
        .then((data) => {
            currentReportJob = data.job_id;
            localStorage.setItem("rg-report-job", data.job_id);
            pollReport(data.job_id);
        })
        .catch((e) => {
            toast(e.message, true);
            btn.disabled = false;
            btn.textContent = "开始生成报告";
        });
}

function pollReport(jobId) {
    if (reportPoller) clearInterval(reportPoller);
    const tick = async () => {
        if (reportPollBusy) return;
        reportPollBusy = true;
        try {
            const data = await fetchJSON(`/api/report/status/${jobId}`);
            const job = data.job;
            updateReportUI(job);
            if (job.status === "succeeded" || job.status === "failed") {
                clearInterval(reportPoller);
                reportPoller = null;
                const btn = $("#btn-generate-report");
                btn.disabled = false;
                btn.textContent = "开始生成报告";
            }
        } catch (e) {
            if (e.status === 404) {
                clearInterval(reportPoller);
                reportPoller = null;
                localStorage.removeItem("rg-report-job");
                $("#report-status-line").textContent = "任务已不可用（服务可能已重启），请重新提交。";
                $("#btn-generate-report").disabled = false;
                $("#btn-generate-report").textContent = "开始生成报告";
            } else {
                console.warn(e);
            }
        } finally {
            reportPollBusy = false;
        }
    };
    tick();
    reportPoller = setInterval(tick, 2500);
}

function updateReportUI(job) {
    renderStages(job.stages, job.stage_index, job.status);

    const statusLine = $("#report-status-line");
    statusLine.classList.toggle("error", job.status === "failed");
    statusLine.textContent = job.status === "failed"
        ? `失败：${job.error || job.message}`
        : job.message;

    $("#report-logs").textContent = (job.logs || []).join("\n");

    // 观点文档
    if (job.arguments_ready && job.arguments_markdown) {
        $("#arguments-card").hidden = false;
        $("#arguments-view").innerHTML = renderMarkdown(job.arguments_markdown);
    }

    // 最终报告
    if (job.report_ready && job.final_markdown) {
        $("#report-card").hidden = false;
        $("#report-view").innerHTML = renderMarkdown(job.final_markdown);
        renderReportStats(job.stats);
        const audit = job.stats.quality || {};
        const issues = [...(audit.unsupported_claims || []), ...(audit.omitted_points || []), ...(audit.unmatched_numbers || []).map(n => `草稿外数字：${n}`)];
        $("#report-audit").textContent = audit.status === "unavailable"
            ? "自动事实核查暂不可用，请人工复核全文。"
            : audit.status === "needs_review"
                ? `请人工复核：${issues.join("；")}`
                : audit.status === "checked" ? "自动核查完成，未标记明显问题；仍建议人工复核。" : "";
        $("#report-draft").hidden = !job.structured_draft;
        $("#report-draft-view").textContent = job.structured_draft ? JSON.stringify(job.structured_draft, null, 2) : "";
    }
}

function renderReportStats(stats) {
    if (!stats) return;
    const box = $("#report-final-stats");
    const chips = [
        ["段落数", stats.total_paragraphs],
        ["聚类数", stats.cluster_count],
        ["噪声点", stats.noise_count],
        ["相关文章", stats.top_articles_count],
        ["写作模型", stats.writer],
    ];
    box.replaceChildren();
    chips.filter(([, v]) => v !== undefined && v !== null).forEach(([key, value]) => {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.textContent = `${key} ${value}`;
        box.appendChild(chip);
    });
}

$("#btn-generate-report").addEventListener("click", startReport);

$("#btn-download-arguments").addEventListener("click", () => {
    if (!currentReportJob) return;
    window.location.href = `/api/report/${currentReportJob}/arguments.docx`;
});
$("#btn-download-report").addEventListener("click", () => {
    if (!currentReportJob) return;
    window.location.href = `/api/report/${currentReportJob}/report.docx`;
});

// ---------------------------------------------------------------------------
// 写作模版生成
// ---------------------------------------------------------------------------
let stylePoller = null;
let currentStyleJob = null;

async function loadStyleSources() {
    try {
        const data = await fetchJSON("/api/style/sources");
        $("#style-root").textContent = data.articles_root;

        const select = $("#style-source");
        if (data.sources && data.sources.length) {
            select.innerHTML = data.sources
                .map((s) => `<option value="${s.name}">${s.label}（${s.name}）</option>`)
                .join("");
        } else {
            select.innerHTML = `<option value="">（未发现样本目录，请手动输入）</option>`;
        }

        renderTemplateList(data.templates || []);
    } catch (e) {
        toast(e.message, true);
    }
}

function renderTemplateList(templates) {
    const ul = $("#template-list");
    if (!templates.length) {
        ul.innerHTML = `<li style="cursor:default">暂无已生成模版</li>`;
        return;
    }
    ul.innerHTML = "";
    templates.forEach((t) => {
        const li = document.createElement("li");
        li.innerHTML = `<span>${t.name}</span><span class="tpl-time">${t.modified}</span>`;
        li.addEventListener("click", () => viewTemplate(t.name));
        ul.appendChild(li);
    });
}

async function viewTemplate(name) {
    try {
        const data = await fetchJSON(`/api/style/template/${encodeURIComponent(name)}`);
        $("#style-status-line").textContent = `已加载模版：${data.name}`;
        $("#style-view").innerHTML = renderMarkdown(data.content);
        $("#btn-download-style").hidden = true;
        currentStyleJob = null;
    } catch (e) {
        toast(e.message, true);
    }
}

function startStyle() {
    const source = ($("#style-source-manual").value.trim()) || $("#style-source").value;
    if (!source) { toast("请选择或输入样本来源", true); return; }

    const payload = {
        source,
        max_articles: parseInt($("#style-max-articles").value, 10) || 40,
        max_chars: parseInt($("#style-max-chars").value, 10) || 1600,
        temperature: parseFloat($("#style-temperature").value) || 0.3,
    };

    const btn = $("#btn-generate-style");
    btn.disabled = true;
    btn.textContent = "生成中…";
    $("#btn-download-style").hidden = true;
    $("#style-view").innerHTML = "";
    $("#style-status-line").classList.remove("error");
    $("#style-status-line").textContent = "任务提交中…";

    fetchJSON("/api/style/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
    })
        .then((data) => {
            currentStyleJob = data.job_id;
            pollStyle(data.job_id);
        })
        .catch((e) => {
            toast(e.message, true);
            btn.disabled = false;
            btn.textContent = "生成写作模版";
        });
}

function pollStyle(jobId) {
    if (stylePoller) clearInterval(stylePoller);
    const tick = async () => {
        try {
            const data = await fetchJSON(`/api/style/status/${jobId}`);
            const job = data.job;
            const statusLine = $("#style-status-line");
            statusLine.classList.toggle("error", job.status === "failed");
            statusLine.textContent = job.status === "failed"
                ? `失败：${job.error || job.message}`
                : job.message;

            if (job.status === "succeeded") {
                $("#style-view").innerHTML = renderMarkdown(job.content);
                $("#btn-download-style").hidden = false;
            }

            if (job.status === "succeeded" || job.status === "failed") {
                clearInterval(stylePoller);
                stylePoller = null;
                const btn = $("#btn-generate-style");
                btn.disabled = false;
                btn.textContent = "生成写作模版";
                if (job.status === "succeeded") loadStyleSources();
            }
        } catch (e) {
            console.warn(e);
        }
    };
    tick();
    stylePoller = setInterval(tick, 3000);
}

$("#btn-generate-style").addEventListener("click", startStyle);
$("#btn-download-style").addEventListener("click", () => {
    if (!currentStyleJob) return;
    window.location.href = `/api/style/${currentStyleJob}/download.docx`;
});

$("#refresh-stats").addEventListener("click", loadStats);

// ---------------------------------------------------------------------------
// 初始化
// ---------------------------------------------------------------------------
loadStats();
loadStyleSources();
setInterval(loadStats, 60000);
const savedReportJob = localStorage.getItem("rg-report-job");
if (savedReportJob) {
    currentReportJob = savedReportJob;
    $("#btn-generate-report").disabled = true;
    $("#btn-generate-report").textContent = "正在恢复任务…";
    pollReport(savedReportJob);
}

// Offline benchmark controls: search only the ten displayed cases.
const benchmarkSearch = $("#benchmark-search");
if (benchmarkSearch) {
    benchmarkSearch.addEventListener("input", () => {
        const query = benchmarkSearch.value.trim().toLowerCase();
        let visible = 0;
        $$(".benchmark-case").forEach(row => {
            row.hidden = !row.dataset.search.toLowerCase().includes(query);
            if (!row.hidden) visible += 1;
        });
        $("#benchmark-count").textContent = `显示 ${visible} / 10 个 Case${visible ? "" : "，没有匹配的案例"}`;
    });

}
