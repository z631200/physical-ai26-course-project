#!/usr/bin/env bash
# Print one assignment or open it in a new interactive Codex CLI session.
set -euo pipefail
workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$workspace"
plan=P5_RUNBOOK.md
if [[ ! -f "$plan" || ! -f physical-ai26-course-project/scripts/rollout.py ]]; then
    echo '請在工作區根目錄執行，快照需先還原到課程 repo 的上一層。' >&2
    exit 1
fi
if [[ $# -eq 0 || "$1" == --help ]]; then
    echo '用法：bash p5-agent.sh [--start] <階段>。預設只列印任務，--start 開啟互動式 Codex。'
    grep '^## [A-C][0-9] ' "$plan"
    exit 0
fi
start=false
if [[ "$1" == --start ]]; then
    start=true
    shift
fi
if [[ $# -ne 1 || ! "$1" =~ ^[A-C][0-9]$ ]] || ! grep -q "^## $1 " "$plan"; then
    echo '階段無效。請執行 bash p5-agent.sh 查看清單。' >&2
    exit 2
fi
stage=$1
assignment=$(awk -v stage="$stage" '
    /^## / { selected = ($2 == stage) }
    selected { print }
' "$plan")
prompt="請在目前工作區執行 P5 的 $stage 階段。先讀 P5_RUNBOOK.md 全文和 PROJECT_HANDOFF.md §3.5，查驗前置產物及最新交接。只執行本階段，完成後驗收並寫交接。若已完成則核對結果，避免重跑。前置缺失時回報缺項，保留所有既有結果。不得上傳、推送或操作雲端。用繁體中文回報。

$assignment"
if [[ "$start" == false ]]; then
    printf '%s\n' "$prompt"
    exit 0
fi
command -v codex >/dev/null || { echo '找不到 Codex CLI，請省略 --start 後複製任務到其他 agent。' >&2; exit 1; }
exec codex --cd "$workspace" "$prompt"
