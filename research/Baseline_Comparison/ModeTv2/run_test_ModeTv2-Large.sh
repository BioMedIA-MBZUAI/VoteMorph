#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python "$project_dir/infer_ModeTv2-Large.py" --output-root "$project_dir/experiments" --checkpoint "$project_dir/experiments/ModeTv2-Large/training/best.pt" "$@"
