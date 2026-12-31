#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
selected_variant=TransMorph-No-RelPosEmbed
arguments=("$@")
for ((i=0; i<${#arguments[@]}; i++)); do
    case "${arguments[i]}" in
        --variant) selected_variant="${arguments[i+1]}" ;;
        --variant=*) selected_variant="${arguments[i]#--variant=}" ;;
    esac
done
python "$project_dir/infer_TransMorph-No-RelPosEmbed.py" --output-root "$project_dir/experiments" --checkpoint "$project_dir/experiments/$selected_variant/training/best.pt" "$@"
