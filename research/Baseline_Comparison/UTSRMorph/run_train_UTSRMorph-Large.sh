#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python "$project_dir/train_UTSRMorph-Large.py" --output-root "$project_dir/experiments" --patience 10 --resume auto "$@"
