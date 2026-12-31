#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python "$project_dir/infer_deedsBCV.py" --output-dir "$project_dir/experiments/deedsBCV/testing" "$@"
