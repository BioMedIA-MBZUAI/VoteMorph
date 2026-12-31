#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON:-python}" "$(dirname "$0")/run_experiments.py" --experiments core "$@"   # E01-E09
