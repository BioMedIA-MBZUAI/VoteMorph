#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python "$project_dir/infer_GroupMorph.py" --output-root "$project_dir/experiments" --checkpoint "$project_dir/experiments/GroupMorph/training/best.pt" "$@"
