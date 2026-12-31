#!/usr/bin/env bash
# Abdomen CT -> MR registration (multimodal; moving = CT, fixed = MR in the pair JSONs).
# Usage: DATASET_ROOT=/data/abdomen_ctmr bash abdomen_ctmr.sh {votemorph|baselines|conventional|sweep|summary|regsweep|regsummary|all}
# See README.md in this folder.
# The Learn2Reg AbdomenMRCT release has two test sets: inter-patient (unpaired) and same-patient (paired). Test on both.
if [ -z "${TEST_PAIRS:-}" ] && [ -f "${DATASET_ROOT:-}/registration_unpaired_test.json" ] && [ -f "${DATASET_ROOT:-}/registration_paired_test.json" ]; then
    TEST_PAIRS="$DATASET_ROOT/registration_unpaired_test.json $DATASET_ROOT/registration_paired_test.json"
fi
# Auxiliary similarity weight: 0.5 on the abdomen, 0.25 on the brain sets.
AUX_SIM="${AUX_SIM:-0.5}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

OUT="${OUT:-$RECIPES_DIR/../experiments/abdomen_ctmr}"
PREALIGN="${PREALIGN:-deeds_affine}"   # deeds linearBCV affine per pair (MIND-SSC; tools/deeds); precompute: deeds_affine.py.
TRACKS="${TRACKS:-semisupervised unsupervised}"
DICE_W="${DICE_W:-1}"
DICE_STAGE="${DICE_STAGE:-hybrid}"     # supervise every stage of the coarse-to-fine model
SIM_LOSS="${SIM_LOSS:-mind}"           # mind | nmi | mi | ccre | ngf
LAM_SIM="${LAM_SIM:-3}"

GM_LAM_DIFF="${GM_LAM_DIFF:-3}"
GM_LOSS=(--sim-loss "$SIM_LOSS" --lam-sim "$LAM_SIM" --lam-diff "$GM_LAM_DIFF" --lam-bend 0.01
         --lam-jac 0.05 --lam-cap 0.005 --dice-loss "$DICE_STAGE")

BL_DETERMINISTIC="${BL_DETERMINISTIC-VoxelMorph CycleMorph MIDIR PVT ViTVNet nnFormer TransMorph TransMorph_bspl TransMorph_Bayes UTSRMorph OTMorph GroupMorph ModeTv2 TransMatch GMF}"
BL_PROBABILISTIC="${BL_PROBABILISTIC-}"   # excluded by default; e.g. BL_PROBABILISTIC="VoxelMorph-diff TransMorph_diff"
BL_CONVENTIONAL="${BL_CONVENTIONAL-NiftyReg SyN deedsBCV}"   # LDDMM (SSD matching) is invalid across modalities
# Published per-model values that differ from the shared ones (BASELINE_SETTINGS.md §2): UTSRMorph's abdomen MR-CT
# learning rate 2e-4 (paper, all three sizes) and OTMorph's official lambda = 2. TransMatch's lambda = 4 belongs to LNCC on
# brain MRI (0.04 with MSE), so the abdomen keeps the shared value.
BL_MODEL_FLAGS=(--model-lr UTSRMorph=0.0002 --model-lr UTSRMorph-Small=0.0002 --model-lr UTSRMorph-Large=0.0002
                --model-smooth-weight OTMorph=2)
BL_LOSS=(--sim-loss "$SIM_LOSS" --smooth-weight "${BL_SMOOTH:-0.3}" "${BL_MODEL_FLAGS[@]}")
BL_PROB_LOSS=(--sim-loss "$SIM_LOSS" --sim-weight "${PROB_SIM_WEIGHT:-1000}")   # not calibrated
# TransMorph's XCAT-to-CT (abdomen) schedules, with multi-modal similarities (Mattes MI for SyN, NMI for NiftyReg; deeds uses SSC).
BL_CONV_FLAGS=(--syn-metric mattes --syn-flags "--flow-sigma 5 --syn-iterations 160 100 40"
               --niftyreg-flags "--similarity nmi --bending-weight 0.0005 --levels 5 --max-iterations 500"
               --deeds-flags "--grid-spacing 8 7 6 5 4 --search-radius 8 7 6 5 4 --quantisation 5 4 3 2 1")

track_flags_gm() { case "$1" in unsupervised) echo --lam-dice 0 ;; semisupervised) echo --lam-dice "$DICE_W" ;; esac; }
track_flags_bl() { case "$1" in unsupervised) echo --dice-weight 0 ;; semisupervised) echo --dice-weight "$DICE_W" ;; esac; }

# Stage 1: similarity weight with Dice 1. Stage 2 (after choosing LAM_SIM): Dice weight.
SWEEP=(
  "sim1_dice1|--lam-sim 1 --lam-dice 1"
  "sim3_dice1|--lam-sim 3 --lam-dice 1"
  "sim10_dice1|--lam-sim 10 --lam-dice 1"
  "sim3_dice0|--lam-sim 3 --lam-dice 0"
  "sim3_dice2|--lam-sim 3 --lam-dice 2"
  "nmi3_dice1|--sim-loss nmi --lam-sim 3 --lam-dice 1"
)

main "$@"
