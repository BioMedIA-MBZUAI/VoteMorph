#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python "$project_dir/infer_TransMatch.py" --output-root "$project_dir/experiments" --checkpoint "$project_dir/experiments/TransMatch/training/best.pt" "$@"
