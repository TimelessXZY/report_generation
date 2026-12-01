#!/bin/bash
# =============================================================================
# 报告生成系统 Web 可视化界面 启动脚本
#
# 启动一个 Flask 服务，提供：
#   - 主界面：展示 ES 索引文章/段落数量
#   - 报告生成：输入主题 -> 观点文档(可下载Word) -> 最终报告(可下载Word)
#   - 写作模版生成：基于社论样本提炼文风写作指导
#
# 用法:
#   bash webapp/run_webapp.sh
#   RG_WEB_PORT=8080 bash webapp/run_webapp.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# 可通过环境变量覆盖（见 webapp/config.py）
export RG_WEB_HOST="${RG_WEB_HOST:-0.0.0.0}"
export RG_WEB_PORT="${RG_WEB_PORT:-5000}"
export RG_ES_HOST="${RG_ES_HOST:-localhost}"
export RG_ES_PORT="${RG_ES_PORT:-9201}"

if [ -z "${PYTHON:-}" ]; then
    if [ -x "$PROJECT_ROOT/.venv/bin/python" ]; then
        PYTHON="$PROJECT_ROOT/.venv/bin/python"
    else
        PYTHON="python"
    fi
fi

echo "=========================================="
echo "报告生成系统 Web 界面"
echo "=========================================="
echo "项目根目录: $PROJECT_ROOT"
echo "服务地址:   http://$RG_WEB_HOST:$RG_WEB_PORT"
echo "ES:         $RG_ES_HOST:$RG_ES_PORT"
echo "=========================================="

cd "$PROJECT_ROOT"
exec "$PYTHON" -m webapp.app
