#!/usr/bin/env bash
# Brain MRI inter-patient registration (single modality, e.g. T1 -> T1 of another subject).
# Usage: DATASET_ROOT=/data/brain_inter bash brain_inter.sh {votemorph|baselines|conventional|sweep|summary|regsweep|regsummary|all}
# See README.md in this folder.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

OUT="${OUT:-$RECIPES_DIR/../experiments/brain_inter}"
PREALIGN="${PREALIGN:-rigid}"          # use none if your pairs are already affinely aligned on one grid
TRACKS="${TRACKS:-unsupervised semisupervised}"
DICE_W="${DICE_W:-1}"                  # Dice weight of the semi-supervised track
DICE_STAGE="${DICE_STAGE:-final}"      # final | hybrid | coarse | fine | finer
LNCC_WIN="${LNCC_WIN:-9}"              # 9 at ~1 mm; 5-7 at ~2 mm

# Diffusion weight per variant and dataset; GM_LAM_DIFF overrides it.
case "$(basename "$DATASET_ROOT")|$GM_MODEL" in
  Mindboggle101*\|votemorph_coarsetofinest_disp) GM_LAM_DIFF="${GM_LAM_DIFF:-20}" ;;
  Mindboggle101*\|votemorph_svf) GM_LAM_DIFF="${GM_LAM_DIFF:-1}" ;;
  Mindboggle101*\|votemorph_disp|Mindboggle101*\|votemorph_coarsetofine_svf) GM_LAM_DIFF="${GM_LAM_DIFF:-3}" ;;
  *\|votemorph_coarsetofinest_disp|LPBA40*\|votemorph_coarsetofinest_svf|OASIS*\|votemorph_coarsetofinest_svf) GM_LAM_DIFF="${GM_LAM_DIFF:-30}" ;;
  *) GM_LAM_DIFF="${GM_LAM_DIFF:-10}" ;;
esac

# VoteMorph objective: the LNCC-tuned project defaults.
GM_LOSS=(--sim-loss lncc --lncc-window "$LNCC_WIN" --lam-sim 1 --lam-diff "$GM_LAM_DIFF" --lam-bend 0.01
         --lam-jac 0.02 --lam-cap 0.005 --dice-loss "$DICE_STAGE")

# Baselines: LNCC with NCC-scale smoothness; the two probabilistic models keep their native MSE likelihood.
BL_DETERMINISTIC="${BL_DETERMINISTIC-VoxelMorph CycleMorph MIDIR PVT ViTVNet nnFormer TransMorph TransMorph_bspl TransMorph_Bayes UTSRMorph OTMorph GroupMorph ModeTv2 TransMatch GMF}"
BL_PROBABILISTIC="${BL_PROBABILISTIC-VoxelMorph-diff TransMorph_diff}"
BL_CONVENTIONAL="${BL_CONVENTIONAL-NiftyReg SyN LDDMM deedsBCV}"
# Published per-model values that differ from the shared ones (BASELINE_SETTINGS.md §2): OTMorph's official
# lambda = 2 and TransMatch's lambda = 4 (paper: LNCC on inter-subject brain MRI; learning rate 4e-4 is its parser default).
# GMF (implemented from its paper) needs no flag: its published lambda 1 and learning rate 1e-4 equal the shared values.
BL_MODEL_FLAGS=(--model-smooth-weight OTMorph=2 --model-smooth-weight TransMatch=4)
BL_LOSS=(--sim-loss lncc --lncc-window "$LNCC_WIN" --smooth-weight "${BL_SMOOTH:-1}" "${BL_MODEL_FLAGS[@]}")
BL_PROB_LOSS=(--sim-loss mse)
BL_CONV_FLAGS=()   # the published brain settings (TransMorph, MedIA 2022) are the code defaults: SyN MSQ, NiftyReg SSD, LDDMM MSE, deeds SSC

track_flags_gm() { case "$1" in unsupervised) echo --lam-dice 0 ;; semisupervised) echo --lam-dice "$DICE_W" ;; esac; }
track_flags_bl() { case "$1" in unsupervised) echo --dice-weight 0 ;; semisupervised) echo --dice-weight "$DICE_W" ;; esac; }

# Short-run sweep of the Dice weight (VoteMorph only). Format: "tag|flags".
SWEEP=(
  "dice0|--lam-dice 0"
  "dice0.5|--lam-dice 0.5"
  "dice1|--lam-dice 1"
  "dice2|--lam-dice 2"
)

main "$@"
