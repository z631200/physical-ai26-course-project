#!/usr/bin/env bash
# Restore only the GPU wheels in the local ACT environment after a course uv sync.
set -euo pipefail
cd "$(dirname "$0")/physical-ai26-course-project"
export PATH="$HOME/.local/bin:$PATH"
test -x .venv/bin/python
uv pip install --python .venv/bin/python --no-deps --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu128 -r ../act-cu128.txt
.venv/bin/python ../check-act.py
