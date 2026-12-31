#!/usr/bin/env bash
# VoteMorph presets (VoteMorph/experiments.py) on one dataset, with that dataset's loss, preprocessing and checkpoint selection.
# E01 is the base model; E02-E09 core, E10-E12 full-resolution refinement, E13-E16 matching, E17-E20 combinations, E21-E23 ablations of the base.
# Usage: DATASET={OASIS|LPBA40|Mindboggle101|AbdomenMRCT|AbdomenCTCT} bash run_presets.sh [run_experiments.py flags...]
#   --models votemorph_coarsetofinest_svf --experiments E01      the base model, one variant
#   --models votemorph_coarsetofinest_svf --experiments core     E01-E09 (other groups: extension, matching, combined, ablation, all)
#   --models all --experiments E12                                one preset, all six variants
#   --experiments E04+E13                                         any presets combined with + ; add --dry-run to print the commands only
#   --augment                                                     training augmentation (its own run folder)
#   --symmetric                                                   symmetric inference at test time (testing folders end in _symmetric)
# Every setting below can be overridden from the environment, e.g. ROOT=/my/OASIS TRACKS=unsupervised.
set -euo pipefail

RECIPES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GM_DIR="${GM_DIR:-$RECIPES_DIR/../VoteMorph}"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
DATASET="${DATASET:?Set DATASET=OASIS|LPBA40|Mindboggle101|AbdomenMRCT|AbdomenCTCT}"
DATA_DIR="${DATA_DIR:-/path/to/datasets}"
TRACKS="${TRACKS:-semisupervised unsupervised}"
DICE_W="${DICE_W:-1}"                  # Dice weight of the semi-supervised track
EPOCHS="${EPOCHS:-200}"
PATIENCE="${PATIENCE:-10}"             # the same early-stopping budget as the baselines
NORMALIZATION="${NORMALIZATION:-robust}"

# Settings per dataset. JAC_WEIGHT is the base Jacobian weight (--jac-weight).
# ROOT is the prepared folder; LABEL_IDS and TEST_PAIRS (one file, or several separated by spaces) default to its files.
# The diffusion weight is set per variant with --model-lam-diff.
# Override one model by appending e.g. --model-lam-diff votemorph_coarsetofine_disp=30 (the last value wins).
BRAIN_DIFF=(--model-lam-diff votemorph_disp=10 --model-lam-diff votemorph_svf=10
            --model-lam-diff votemorph_coarsetofine_disp=10 --model-lam-diff votemorph_coarsetofine_svf=10
            --model-lam-diff votemorph_coarsetofinest_disp=30 --model-lam-diff votemorph_coarsetofinest_svf=10)
MODEL_DIFF=()
case "$DATASET" in
    OASIS)
        ROOT="${ROOT:-$DATA_DIR/OASIS_VoteMorph}"; PREALIGN="${PREALIGN:-none}"; JAC_WEIGHT="${JAC_WEIGHT:-0.02}"
        LOSS=(--sim-loss lncc --lncc-window "${LNCC_WIN:-9}" --lam-sim 1 --lam-diff 0.01 --lam-bend 0.01 --dice-loss final)
        MODEL_DIFF=("${BRAIN_DIFF[@]}" --model-lam-diff votemorph_coarsetofinest_svf=30 --model-lam-diff votemorph_svf=3) ;;
    LPBA40)
        ROOT="${ROOT:-$DATA_DIR/LPBA40_VoteMorph}"; PREALIGN="${PREALIGN:-none}"; JAC_WEIGHT="${JAC_WEIGHT:-0.02}"   # PREALIGN=rigid for native space
        LOSS=(--sim-loss lncc --lncc-window "${LNCC_WIN:-9}" --lam-sim 1 --lam-diff 0.01 --lam-bend 0.01 --dice-loss final)
        MODEL_DIFF=("${BRAIN_DIFF[@]}" --model-lam-diff votemorph_coarsetofinest_svf=30 --model-lam-diff votemorph_svf=3) ;;
    Mindboggle101)
        ROOT="${ROOT:-$DATA_DIR/Mindboggle101_VoteMorph}"; PREALIGN="${PREALIGN:-none}"; JAC_WEIGHT="${JAC_WEIGHT:-0.02}"   # PREALIGN=rigid for native space
        LOSS=(--sim-loss lncc --lncc-window "${LNCC_WIN:-7}" --lam-sim 1 --lam-diff 0.01 --lam-bend 0.01 --dice-loss final)
        MODEL_DIFF=("${BRAIN_DIFF[@]}" --model-lam-diff votemorph_coarsetofinest_disp=20
                    --model-lam-diff votemorph_svf=1 --model-lam-diff votemorph_disp=3 --model-lam-diff votemorph_coarsetofine_svf=3) ;;
    AbdomenMRCT)
        ROOT="${ROOT:-$DATA_DIR/AbdomenMRCT_VoteMorph}"
        TEST_PAIRS="${TEST_PAIRS:-$ROOT/registration_unpaired_test.json $ROOT/registration_paired_test.json}"   # inter- and same-patient
        PREALIGN="${PREALIGN:-deeds_affine}"; JAC_WEIGHT="${JAC_WEIGHT:-0.05}"; AUX_SIM="${AUX_SIM-0.5}"
        LOSS=(--sim-loss "${SIM_LOSS:-mind}" --lam-sim "${LAM_SIM:-3}" --lam-diff 3 --lam-bend 0.01 --dice-loss hybrid)
        MODEL_DIFF=(--model-lam-diff votemorph_coarsetofinest_disp=10 --model-lam-diff votemorph_coarsetofine_svf=1
                    --model-lam-diff votemorph_svf=0.3) ;;   # the other models keep 3
    AbdomenCTCT)   # same as abdomen_ctct.sh
        ROOT="${ROOT:-$DATA_DIR/AbdomenCTCT_VoteMorph}"; PREALIGN="${PREALIGN:-none}"; JAC_WEIGHT="${JAC_WEIGHT:-0.02}"; AUX_SIM="${AUX_SIM-0.5}"
        LOSS=(--sim-loss lncc --lncc-window "${LNCC_WIN:-7}" --lam-sim 1 --lam-diff 0.01 --lam-bend 0.01 --dice-loss final)
        MODEL_DIFF=("${BRAIN_DIFF[@]}" --model-lam-diff votemorph_coarsetofinest_disp=10 --model-lam-diff votemorph_coarsetofinest_svf=3
                    --model-lam-diff votemorph_coarsetofine_svf=1 --model-lam-diff votemorph_svf=0.3) ;;
    *) echo "Unknown DATASET=$DATASET; use OASIS, LPBA40, Mindboggle101, AbdomenMRCT or AbdomenCTCT" >&2; exit 2 ;;
esac
# Auxiliary similarity weight: 0.5 on the two abdomen sets, the base 0.25 elsewhere. A preset that
# sets lam_aux_sim itself (E22) refuses the explicit flag: run it with AUX_SIM= (empty) to leave the flag out.
[ -n "${AUX_SIM:-}" ] && LOSS+=(--lam-aux-sim "$AUX_SIM")
# An explicit --lam-diff on the command line applies to every selected model, so it replaces the per-model weights.
for arg in "$@"; do case "$arg" in --lam-diff|--lam-diff=*) MODEL_DIFF=() ;; esac; done
LABEL_IDS="${LABEL_IDS:-$ROOT/label_ids_$DATASET.json}"
# Label scoring comes from $ROOT/dataset.json ("absent_labels"); these three datasets must skip absent labels.
if grep -Eq '"absent_labels": *"skip"' "$ROOT/dataset.json" 2>/dev/null; then
    echo "$DATASET: absent labels skipped (from $ROOT/dataset.json)"
else
    case "$DATASET" in AbdomenCTCT|AbdomenMRCT|Mindboggle101)
        echo "WARNING: $ROOT/dataset.json lacks \"absent_labels\": \"skip\"; copy the current prepared dataset" >&2 ;;
    esac
fi
TEST_PAIRS="${TEST_PAIRS:-$ROOT/registration_test.json}"
read -r -a tests <<< "$TEST_PAIRS"
# The operation counter on the first training step needs about 4x the memory of a normal step (OASIS E01: 18.9 GiB
# against 4.7 GiB; E05 and E07-E09 did not fit 48 GiB cards because of it) and the allocator keeps that memory for the
# whole run. Campaign runs skip it; training GMACs are measured separately with benchmark.py. GM_PROFILE_MACS=1 restores it.
export GM_PROFILE_MACS="${GM_PROFILE_MACS:-0}"
OUT="${OUT:-$RECIPES_DIR/../experiments/$DATASET/ablation_v2}"
OUT="$(realpath -m "$OUT")"            # absolute: the runner runs from VoteMorph/

for track in $TRACKS; do
    case "$track" in
        semisupervised) dice="$DICE_W" ;;
        unsupervised) dice=0 ;;
        *) echo "Unknown track $track; use semisupervised and/or unsupervised" >&2; exit 2 ;;
    esac
    cmd=("$PYTHON" run_experiments.py --root-dir "$ROOT"
         --train-pairs-json "$ROOT/registration_train.json" --val-pairs-json "$ROOT/registration_val.json"
         --test-pairs-json "${tests[@]}" --label-ids-json "$LABEL_IDS"
         --prealign "$PREALIGN" --normalization "$NORMALIZATION" --cache-dir "$OUT/../rigid_cache" --device "$DEVICE"
         --epochs "$EPOCHS" --patience "$PATIENCE" "${LOSS[@]}" ${MODEL_DIFF[@]+"${MODEL_DIFF[@]}"} --jac-weight "$JAC_WEIGHT" --lam-dice "$dice"
         --output-root "$OUT" "$@")
    printf '\n>>> %s %s track (Dice %s):' "$DATASET" "$track" "$dice"; printf ' %q' "${cmd[@]}"; printf '\n'
    (cd "$GM_DIR" && "${cmd[@]}")
done
