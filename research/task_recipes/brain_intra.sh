#!/usr/bin/env bash
# Brain MRI intra-patient registration (same subject: longitudinal, follow-up or multi-sequence).
# Usage: DATASET_ROOT=/data/brain_intra bash brain_intra.sh {votemorph|baselines|conventional|sweep|summary|regsweep|regsummary|all}
#        CONTRAST_CHANGE=1 ... for different sequences between the two scans (e.g. T1 -> FLAIR/T2).
# See README.md in this folder.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

OUT="${OUT:-$RECIPES_DIR/../experiments/brain_intra}"
PREALIGN="${PREALIGN:-rigid}"          # essential: same head, different position
TRACKS="${TRACKS:-unsupervised}"       # add "semisupervised" for an optional low-weight Dice track
DICE_W="${DICE_W:-0.5}"
DICE_STAGE="${DICE_STAGE:-final}"
LNCC_WIN="${LNCC_WIN:-9}"
REG="${REG:-0.03}"                     # diffusion = bending weight; 3x the inter-patient default
INVERSE="${INVERSE:-0.01}"             # forward/backward consistency; 0 disables it and halves memory
CONTRAST_CHANGE="${CONTRAST_CHANGE:-0}"

if [ "$CONTRAST_CHANGE" = 1 ]; then
    SIM=(--sim-loss mind --lam-sim "${LAM_SIM:-3}"); BL_SIM=(--sim-loss mind --smooth-weight "${BL_SMOOTH:-0.3}")
else
    SIM=(--sim-loss lncc --lncc-window "$LNCC_WIN" --lam-sim "${LAM_SIM:-1}"); BL_SIM=(--sim-loss lncc --lncc-window "$LNCC_WIN" --smooth-weight "${BL_SMOOTH:-2}")
fi

GM_LOSS=("${SIM[@]}" --lam-diff "$REG" --lam-bend "$REG" --lam-jac 0.05 --lam-cap 0.005
         --lam-inverse "$INVERSE" --inverse-mode displacement --dice-loss "$DICE_STAGE")

BL_DETERMINISTIC="${BL_DETERMINISTIC-VoxelMorph CycleMorph MIDIR PVT ViTVNet nnFormer TransMorph TransMorph_bspl TransMorph_Bayes UTSRMorph OTMorph GroupMorph ModeTv2 TransMatch GMF}"
BL_PROBABILISTIC="${BL_PROBABILISTIC-VoxelMorph-diff TransMorph_diff}"
# Published per-model values that differ from the shared ones (BASELINE_SETTINGS.md §2): OTMorph's official lambda = 2.
# TransMatch's lambda = 4 was tuned for inter-subject brain registration, so this task keeps the shared value.
BL_MODEL_FLAGS=(--model-smooth-weight OTMorph=2)
BL_LOSS=("${BL_SIM[@]}" "${BL_MODEL_FLAGS[@]}")
if [ "$CONTRAST_CHANGE" = 1 ]; then
    BL_CONVENTIONAL="${BL_CONVENTIONAL-NiftyReg SyN deedsBCV}"     # LDDMM matches intensities (SSD): mono-modal only
    BL_PROB_LOSS=(--sim-loss mind --sim-weight "${PROB_SIM_WEIGHT:-1000}")
    BL_CONV_FLAGS=(--syn-metric mattes --niftyreg-flags "--similarity nmi")   # multi-modal: Mattes MI for SyN, NMI for NiftyReg; other settings as published
else
    BL_CONVENTIONAL="${BL_CONVENTIONAL-NiftyReg SyN LDDMM deedsBCV}"
    BL_PROB_LOSS=(--sim-loss mse)
    BL_CONV_FLAGS=()   # published brain settings are the code defaults
fi

track_flags_gm() { case "$1" in unsupervised) echo --lam-dice 0 ;; semisupervised) echo --lam-dice "$DICE_W" ;; esac; }
track_flags_bl() { case "$1" in unsupervised) echo --dice-weight 0 ;; semisupervised) echo --dice-weight "$DICE_W" ;; esac; }

# Sweep the regularization strength without Dice (VoteMorph only).
SWEEP=(
  "reg0.01|--lam-dice 0 --lam-diff 0.01 --lam-bend 0.01"
  "reg0.03|--lam-dice 0 --lam-diff 0.03 --lam-bend 0.03"
  "reg0.1|--lam-dice 0 --lam-diff 0.1 --lam-bend 0.1"
)

main "$@"
