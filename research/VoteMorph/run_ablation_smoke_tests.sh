#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec "${PYTHON:-python}" smoke_test.py \
    --model votemorph_coarsetofinest_svf --synthetic --gnn-sweep \
    --feature-mode pyramid --position-bias mlp --normalize-position \
    --mask-attention --match-uncertainty --separate-heads --separate-attention \
    --share-gnn --gnn-per-level --gnn-norm --gnn-learnable-scale --gnn-residual-scale 0.1 \
    --use-mm --physical-regularization --lam-aux-sim 0.25 --lam-cell-jac 0.01 \
    --lam-inverse 0.01 --cell-metrics --train-metrics \
    "$@"
