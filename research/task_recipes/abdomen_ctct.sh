#!/usr/bin/env bash
# Abdomen CT -> CT inter-patient registration (single modality; Learn2Reg AbdomenCTCT, 13 organs).
# Usage: DATASET_ROOT=/data/AbdomenCTCT_VoteMorph bash abdomen_ctct.sh {votemorph|baselines|conventional|sweep|summary|regsweep|regsummary|all}
# See README.md in this folder.
# Test = the 45 official Learn2Reg validation pairs. dataset.json sets "absent_labels": "skip" (0013 and 0025 have no
# gallbladder), so evaluation leaves out a label absent from either input image, for VoteMorph and every baseline.
# Auxiliary similarity weight: 0.5 on the abdomen, 0.25 on the brain sets.
AUX_SIM="${AUX_SIM:-0.5}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

OUT="${OUT:-$RECIPES_DIR/../experiments/abdomen_ctct}"
PREALIGN="${PREALIGN:-none}"           # the images share one Learn2Reg grid
TRACKS="${TRACKS:-unsupervised semisupervised}"
DICE_W="${DICE_W:-1}"                  # Dice weight of the semi-supervised track
DICE_STAGE="${DICE_STAGE:-final}"      # final | hybrid | coarse | fine | finer
LNCC_WIN="${LNCC_WIN:-7}"              # 2 mm voxels: a 14 mm window, as for the 2 mm end of brain_inter.sh's range

# Diffusion weight per variant; GM_LAM_DIFF overrides it.
case "$GM_MODEL" in
  votemorph_coarsetofinest_svf) GM_LAM_DIFF="${GM_LAM_DIFF:-3}" ;;
  *) GM_LAM_DIFF="${GM_LAM_DIFF:-10}" ;;
esac

# VoteMorph objective: the LNCC objective of the brain recipe; CT intensities are comparable across patients.
GM_LOSS=(--sim-loss lncc --lncc-window "$LNCC_WIN" --lam-sim 1 --lam-diff "$GM_LAM_DIFF" --lam-bend 0.01
         --lam-jac 0.02 --lam-cap 0.005 --dice-loss "$DICE_STAGE")

# Baselines: LNCC with NCC-scale smoothness, as on the brain; the two probabilistic models keep their native MSE
# likelihood, valid within one modality. OTMorph's official lambda = 2 and TransMatch's lambda = 4 (both LNCC) as on the
# brain. UTSRMorph's 2e-4 learning rate is its abdomen MR-CT value, so the shared rate is kept here.
BL_DETERMINISTIC="${BL_DETERMINISTIC-VoxelMorph CycleMorph MIDIR PVT ViTVNet nnFormer TransMorph TransMorph_bspl TransMorph_Bayes UTSRMorph OTMorph GroupMorph ModeTv2 TransMatch GMF}"
BL_PROBABILISTIC="${BL_PROBABILISTIC-VoxelMorph-diff TransMorph_diff}"
BL_CONVENTIONAL="${BL_CONVENTIONAL-NiftyReg SyN LDDMM deedsBCV}"
BL_MODEL_FLAGS=(--model-smooth-weight OTMorph=2 --model-smooth-weight TransMatch=4)
BL_LOSS=(--sim-loss lncc --lncc-window "$LNCC_WIN" --smooth-weight "${BL_SMOOTH:-1}" "${BL_MODEL_FLAGS[@]}")
BL_PROB_LOSS=(--sim-loss mse)
# TransMorph's XCAT-to-CT (abdomen) schedules with the single-modality similarities (SyN MSQ, NiftyReg SSD, LDDMM MSE,
# deeds SSC): Hounsfield units are calibrated, so intensity differences are meaningful across CT scans.
BL_CONV_FLAGS=(--syn-flags "--flow-sigma 5 --syn-iterations 160 100 40"
               --niftyreg-flags "--bending-weight 0.0005 --levels 5 --max-iterations 500"
               --deeds-flags "--grid-spacing 8 7 6 5 4 --search-radius 8 7 6 5 4 --quantisation 5 4 3 2 1")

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
