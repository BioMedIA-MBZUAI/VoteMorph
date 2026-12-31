# Dataset settings for running baselines (and VoteMorph) through the recipes. Source it, do not run it:
#   source baseline_env.sh {OASIS|LPBA40|Mindboggle101|AbdomenMRCT|AbdomenCTCT} [DATA_DIR]
# DATA_DIR is the folder holding <DATASET>_VoteMorph (default: /path/to/datasets).
# Sets DATASET_ROOT, LABEL_IDS, OUT, PREALIGN, the loss settings and RECIPE (the script to run), then prints them.
# PYTHON, DATA_DIR and DICE_W keep a value already set in the shell.

_bl_dataset="${1:?Usage: source baseline_env.sh OASIS|LPBA40|Mindboggle101|AbdomenMRCT|AbdomenCTCT [DATA_DIR]}"
_bl_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DATA_DIR="${2:-${DATA_DIR:-/path/to/datasets}}"
export DATASET_ROOT="$DATA_DIR/${_bl_dataset}_VoteMorph"
export LABEL_IDS="${LABEL_IDS_OVERRIDE:-$DATASET_ROOT/label_ids_${_bl_dataset}.json}"
export OUT="${OUT_OVERRIDE:-$_bl_here/../experiments/$_bl_dataset}"
export DICE_W="${DICE_W:-1}"          # semi-supervised Dice weight (0 = use TRACKS=unsupervised); must equal VoteMorph's
if [ -z "${PYTHON:-}" ] && [ -x "$HOME/miniconda3/envs/votemorph/bin/python" ]; then export PYTHON="$HOME/miniconda3/envs/votemorph/bin/python"; fi
# Smoothness sweep length (regsweep): about the same number of training pairs as the OASIS sweep (40 x 314 = 12,560),
# so the datasets with more pairs per epoch run fewer epochs; their small validation sets are checked every epoch.
case "$_bl_dataset" in
    OASIS)
        export PREALIGN=none LNCC_WIN=9 RECIPE=brain_inter.sh REGSWEEP_EPOCHS=40 REGSWEEP_VAL_EVERY=2 ;;
    LPBA40)
        export PREALIGN=none LNCC_WIN=9 RECIPE=brain_inter.sh REGSWEEP_EPOCHS=23 REGSWEEP_VAL_EVERY=1 ;;
    Mindboggle101)
        export PREALIGN=none LNCC_WIN=7 RECIPE=brain_inter.sh REGSWEEP_EPOCHS=11 REGSWEEP_VAL_EVERY=1 ;;
    AbdomenMRCT)
        export PREALIGN=deeds_affine SIM_LOSS=mind LAM_SIM=3 DICE_STAGE=hybrid RECIPE=abdomen_ctmr.sh REGSWEEP_EPOCHS=11 REGSWEEP_VAL_EVERY=1 ;;
    AbdomenCTCT)   # 240 training pairs per epoch: 52 epochs give the ~12,500 sweep pairs of the other datasets
        export PREALIGN=none LNCC_WIN=7 RECIPE=abdomen_ctct.sh REGSWEEP_EPOCHS=52 REGSWEEP_VAL_EVERY=1 ;;
    *)
        echo "Unknown dataset $_bl_dataset; use OASIS, LPBA40, Mindboggle101, AbdomenMRCT or AbdomenCTCT" >&2; return 2 ;;
esac
[ -d "$DATASET_ROOT" ] || echo "WARNING: $DATASET_ROOT does not exist" >&2
[ -f "$LABEL_IDS" ] || echo "WARNING: $LABEL_IDS does not exist" >&2
echo "Dataset $_bl_dataset: DATASET_ROOT=$DATASET_ROOT"
echo "  OUT=$OUT  PREALIGN=$PREALIGN  DICE_W=$DICE_W  RECIPE=$RECIPE  PYTHON=${PYTHON:-python}"
echo "  regsweep: $REGSWEEP_EPOCHS epochs, validation every $REGSWEEP_VAL_EVERY"
# Label scoring comes from the dataset's dataset.json ("absent_labels"), for VoteMorph and every baseline alike.
# These three datasets must skip labels absent from either image; an older copy without the key would score the old way.
if grep -Eq '"absent_labels": *"skip"' "$DATASET_ROOT/dataset.json" 2>/dev/null; then
    echo "  absent labels: skip (labels absent from either image are left out of Dice, HD95 and ASSD)"
else
    echo "  absent labels: score"
    case "$_bl_dataset" in AbdomenCTCT|AbdomenMRCT|Mindboggle101)
        echo "WARNING: $DATASET_ROOT/dataset.json lacks \"absent_labels\": \"skip\"; copy the current prepared dataset" >&2 ;;
    esac
fi
# deeds_affine and deeds_affine_zsearch each keep their matrices in their own folder (prealign_<mode>).
case "$PREALIGN" in deeds_affine*)
    [ -d "$DATASET_ROOT/prealign_$PREALIGN" ] ||
        echo "WARNING: no $DATASET_ROOT/prealign_$PREALIGN; precompute it with ../VoteMorph/deeds_affine.py" >&2 ;;
esac
unset _bl_dataset _bl_here
