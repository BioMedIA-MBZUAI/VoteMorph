#!/usr/bin/env bash
# Shared helpers for the task recipes. Sourced by brain_inter.sh, brain_intra.sh and abdomen_ctmr.sh.
# Every setting below can be overridden from the environment, e.g. DEVICE=cuda:1 EPOCHS=300 bash brain_inter.sh all
set -euo pipefail

RECIPES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GM_DIR="${GM_DIR:-$RECIPES_DIR/../VoteMorph}"
BL_DIR="${BL_DIR:-$RECIPES_DIR/../Baseline_Comparison}"
PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda}"
DRY_RUN="${DRY_RUN:-0}"            # 1 = print every command without running it
# CUDA runtime for a NiftyReg GPU build (libcusolver.so.12 ...); only reg_f3d/reg_transform see it.
if [ -z "${NIFTYREG_LIB:-}" ] && [ -f "$HOME/miniconda3/lib/libcusolver.so.12" ]; then export NIFTYREG_LIB="$HOME/miniconda3/lib"; fi

# ---- dataset (override per task) -------------------------------------------------------------
: "${DATASET_ROOT:?Set DATASET_ROOT=/absolute/path/to/dataset}"
TRAIN_PAIRS="${TRAIN_PAIRS:-$DATASET_ROOT/registration_train.json}"
VAL_PAIRS="${VAL_PAIRS:-$DATASET_ROOT/registration_val.json}"
TEST_PAIRS="${TEST_PAIRS:-$DATASET_ROOT/registration_test.json}"   # one file, or several separated by spaces
LABEL_IDS="${LABEL_IDS:-$DATASET_ROOT/label_ids.json}"

# ---- shared training schedule ------------------------------------------------------------------
GM_MODEL="${GM_MODEL:-votemorph_coarsetofinest_svf}"
EPOCHS="${EPOCHS:-200}"
PATIENCE="${PATIENCE:-10}"          # one early-stopping budget for every method
GM_PATIENCE="${GM_PATIENCE:-$PATIENCE}"
BL_PATIENCE="${BL_PATIENCE:-$PATIENCE}"
VAL_EVERY="${VAL_EVERY:-1}"
NORMALIZATION="${NORMALIZATION:-robust}"
SWEEP_EPOCHS="${SWEEP_EPOCHS:-40}"
REGSWEEP_EPOCHS="${REGSWEEP_EPOCHS:-$SWEEP_EPOCHS}"
REGSWEEP_VAL_EVERY="${REGSWEEP_VAL_EVERY:-2}"   # validation is the slow part; every 2nd epoch is enough to compare smoothness
REGSWEEP_TRACK="${REGSWEEP_TRACK:-unsupervised}"   # the track whose fields get the roughest without labels
REGSWEEP_ONLY="${REGSWEEP_ONLY:-}"     # run only these tags (space or comma separated), e.g. one per GPU
# Output generation of the VoteMorph runs: they go to votemorph_<tag>/, regsweep_<tag>/ and sweep_<tag>/.
GM_TAG="${GM_TAG:-v2}"
AUX_SIM="${AUX_SIM:-0.25}"             # weight of the auxiliary similarity on the intermediate stages (0 = off)
STAGE_REG="${STAGE_REG:-1,1,1}"        # multipliers coarse,fine,finer on the diffusion/bending energies
AUGMENT="${AUGMENT:-0}"                # 1 = training augmentation (--augment); the run folder gets the suffix _aug
SYMMETRIC="${SYMMETRIC:-0}"            # 1 = symmetric inference at test time; the testing folder gets the suffix _symmetric
# Smoothness-weight sweep, "tag|flags"; later flags override the recipe's GM_LOSS. A recipe may redefine it after sourcing.
REGSWEEP=(
  "d0.1|--lam-diff 0.1"
  "d0.3|--lam-diff 0.3"
  "d1|--lam-diff 1"
  "d3|--lam-diff 3"
  "d5|--lam-diff 5"
  "d10|--lam-diff 10"
  "d20|--lam-diff 20"
  "d30|--lam-diff 30"
  "b0.3|--lam-bend 0.3"
  "b1|--lam-bend 1"
  # Per-stage multipliers coarse,fine,finer on the diffusion/bending energies at the recipe's lam-diff
  "s3-1-1|--stage-reg-weights 3,1,1"
  "s1-1-0.3|--stage-reg-weights 1,1,0.3"
  "s0.3-1-3|--stage-reg-weights 0.3,1,3"
  # LNCC window (LNCC recipes only; no effect with MIND) and auxiliary-similarity weight, at the recipe's other settings
  "w7|--lncc-window 7"
  "w9|--lncc-window 9"
  "a0|--lam-aux-sim 0"
  "a0.5|--lam-aux-sim 0.5"
  "a0.5+s0.3-1-3|--lam-aux-sim 0.5 --stage-reg-weights 0.3,1,3"
  # The same changes at lam-diff 30
  "d30+s3-1-1|--lam-diff 30 --stage-reg-weights 3,1,1"
  "d30+s1-1-0.3|--lam-diff 30 --stage-reg-weights 1,1,0.3"
  "d30+s0.3-1-3|--lam-diff 30 --stage-reg-weights 0.3,1,3"
  "d30+w7|--lam-diff 30 --lncc-window 7"
  "d30+a0|--lam-diff 30 --lam-aux-sim 0"
  "d30+a0.5|--lam-diff 30 --lam-aux-sim 0.5"
  # Auxiliary weight 0.5 at stronger diffusion
  "d5+a0.5|--lam-diff 5 --lam-aux-sim 0.5"
  "d10+a0.5|--lam-diff 10 --lam-aux-sim 0.5"
)

# VoteMorph architecture: the base model, preset E01 of VoteMorph/experiments.py.
read -r -a GM_ARCH <<< "${GM_ARCH:---feature-mode pyramid --feature-scale 2 --base-ch 16 --norm group --normalize-position --mask-attention --position-bias mlp --head-offsets per_head}"
# Loss settings of the base model that every recipe shares; appended after the recipe's GM_LOSS.
GM_BASE_LOSS=(--lam-aux-sim "$AUX_SIM" --aux-sim-scale 2 --stage-reg-weights "$STAGE_REG")

run() {
    local dir="$1"; shift
    printf '\n>>> (cd %q &&' "$dir"; printf ' %q' "$@"; printf ')\n'
    [ "$DRY_RUN" = 1 ] && return 0
    (cd "$dir" && "$@")
}

gm_data_args() {
    printf '%s\n' --root-dir "$DATASET_ROOT" --train-pairs-json "$TRAIN_PAIRS" --val-pairs-json "$VAL_PAIRS" \
        --label-ids-json "$LABEL_IDS" --prealign "$PREALIGN" --normalization "$NORMALIZATION" --device "$DEVICE"
}

# gm_train OUTPUT_DIR EPOCHS PATIENCE [extra VoteMorph flags...]; later flags override earlier ones.
gm_train() {
    local out="$1" epochs="$2" patience="$3"; shift 3
    local -a data resume=()
    mapfile -t data < <(gm_data_args)
    [ -f "$out/last.pt" ] && resume+=(--resume "$out/last.pt")    # re-running a recipe continues the run
    local -a extra_gm=()
    read -r -a extra_gm <<< "${GM_EXTRA:-}"                    # GM_EXTRA="--lam-jac 0.05" etc.
    [ "$AUGMENT" = 1 ] && extra_gm+=(--augment)
    run "$GM_DIR" "$PYTHON" "train_${GM_MODEL}.py" "${data[@]}" "${GM_ARCH[@]}" "${GM_LOSS[@]}" "${GM_BASE_LOSS[@]}" "${extra_gm[@]}" "${resume[@]}" \
        --epochs "$epochs" --patience "$patience" --val-every "$VAL_EVERY" --output-dir "$out" "$@"
}

# test_dir TESTING_DIR PAIRS_FILE: several test files append _<file stem>, so each has its own folder.
test_dir() {
    local dir="$1" files
    read -r -a files <<< "$TEST_PAIRS"
    [ "${#files[@]}" -gt 1 ] && dir+="_$(basename "$2" .json)"
    [ "$SYMMETRIC" = 1 ] && dir+="_symmetric"
    echo "$dir"
}

# gm_test TRAINING_DIR TESTING_DIR: tests best.pt, the checkpoint with the best validation score.
gm_test() {
    local training="$1" testing="$2" pairs
    local -a symmetric=()
    if [ "$SYMMETRIC" = 1 ]; then
        case "$GM_MODEL" in *_svf) symmetric=(--symmetric) ;;
            *) echo "SYMMETRIC=1 needs an SVF variant (a displacement field has no exact inverse); $GM_MODEL is tested the standard way" >&2; SYMMETRIC=0 ;;
        esac
    fi
    if [ "$DRY_RUN" != 1 ] && [ ! -f "$training/best.pt" ]; then
        echo "Skipping test: $training/best.pt does not exist" >&2; return 0
    fi
    for pairs in $TEST_PAIRS; do
        run "$GM_DIR" "$PYTHON" "infer_${GM_MODEL}.py" --checkpoint "$training/best.pt" --root-dir "$DATASET_ROOT" \
            --test-pairs-json "$pairs" --device "$DEVICE" --cell-metrics "${symmetric[@]}" --output-dir "$(test_dir "$testing" "$pairs")"
    done
}

# bl_run OUTPUT_ROOT PHASE "MODEL ..." [extra run_baselines.py flags...]
bl_run() {
    local root="$1" phase="$2" models="$3"; shift 3
    [ -z "$models" ] && return 0
    local -a names extra_bl=() tests
    read -r -a names <<< "$models"
    read -r -a tests <<< "$TEST_PAIRS"
    read -r -a extra_bl <<< "${BL_EXTRA:-}"                    # BL_EXTRA="--smooth-weight 0.5" etc.
    run "$BL_DIR" "$PYTHON" run_baselines.py --models "${names[@]}" --phase "$phase" \
        --root-dir "$DATASET_ROOT" --train-pairs-json "$TRAIN_PAIRS" --val-pairs-json "$VAL_PAIRS" \
        --test-pairs-json "${tests[@]}" \
        --label-ids-json "$LABEL_IDS" --prealign "$PREALIGN" \
        --normalization "$NORMALIZATION" --device "$DEVICE" --epochs "$EPOCHS" --patience "$BL_PATIENCE" \
        --val-every "$VAL_EVERY" --output-root "$root" "$@" "${extra_bl[@]}" || return $?
    # Copy every baseline folder of this root that has new files to the results store (a no-op without a target).
    local model_dir
    [ "$DRY_RUN" = 1 ] || for model_dir in "$root"/*/; do
        # training.lock stays behind after a run; a model is still training only while another job HOLDS that lock
        # (flock, as the trainers do). Leave such a folder to that job and copy the others.
        [ -d "$model_dir" ] || continue
        if [ -e "$model_dir/training/training.lock" ] && command -v flock >/dev/null && ! flock -n "$model_dir/training/training.lock" true 2>/dev/null; then continue; fi
        # Some cluster filesystems do not show a lock held on another node, so also require that the run has ended:
        # training_result.json is written last, so a history.csv more than a minute newer means training is going on.
        local t_res t_his
        t_res=$(stat -c %Y "$model_dir/training/training_result.json" 2>/dev/null) || continue
        t_his=$(stat -c %Y "$model_dir/training/history.csv" 2>/dev/null || echo 0)
        [ "$t_his" -gt $((t_res + 60)) ] && continue
        bash "$RECIPES_DIR/sync_results.sh" "${model_dir%/}"
    done
    return 0
}

# Run every "tag|flags" entry of SWEEP with short training, then summarize.
gm_sweep() {
    local entry tag flags
    for entry in "${SWEEP[@]}"; do
        tag="${entry%%|*}"; flags="${entry#*|}"
        local -a extra
        read -r -a extra <<< "$flags"
        gm_train "$OUT/sweep_$GM_TAG/$GM_MODEL/$tag/training" "$SWEEP_EPOCHS" 0 "${extra[@]}"
        [ "$DRY_RUN" = 1 ] || bash "$RECIPES_DIR/sync_results.sh" "$OUT/sweep_$GM_TAG/$GM_MODEL/$tag"
    done
    gm_summary
}

# Run every "tag|flags" entry of REGSWEEP on one track with short training (no early stopping), then summarize.
gm_regsweep() {
    local entry tag flags known=" "
    for entry in "${REGSWEEP[@]}"; do known+="${entry%%|*} "; done
    for tag in ${REGSWEEP_ONLY//,/ }; do
        # An unknown tag would otherwise skip every run silently and only print the old table.
        [[ "$known" == *" $tag "* ]] || { echo "REGSWEEP_ONLY: unknown tag '$tag'; this common.sh has:$known" >&2; return 2; }
    done
    for entry in "${REGSWEEP[@]}"; do
        tag="${entry%%|*}"; flags="${entry#*|}"
        [ -n "$REGSWEEP_ONLY" ] && [[ " ${REGSWEEP_ONLY//,/ } " != *" $tag "* ]] && continue
        local -a extra
        read -r -a extra <<< "$flags"
        # Unsupervised runs keep the bare tag; other tracks get a suffix (d1_semisupervised) so both sit in one table.
        [ "$REGSWEEP_TRACK" = unsupervised ] || tag+="_$(track_dir "$REGSWEEP_TRACK")"
        VAL_EVERY="$REGSWEEP_VAL_EVERY" gm_train "$OUT/regsweep_$GM_TAG/$GM_MODEL/$tag/training" "$REGSWEEP_EPOCHS" 0 \
            $(track_flags_gm "$REGSWEEP_TRACK") "${extra[@]}"
        [ "$DRY_RUN" = 1 ] || bash "$RECIPES_DIR/sync_results.sh" "$OUT/regsweep_$GM_TAG/$GM_MODEL/$tag"
    done
    gm_regsummary
}

gm_regsummary() {
    local -a cmd=("$PYTHON" "$RECIPES_DIR/summarize_sweep.py" "$OUT/regsweep_$GM_TAG/$GM_MODEL")
    [ "$DRY_RUN" = 1 ] && { printf '>>>'; printf ' %q' "${cmd[@]}"; printf '\n'; return 0; }
    "${cmd[@]}"
}

# Folder of a track, for VoteMorph and the baselines: unsupervised (Dice 0), semisupervised (Dice 1),
# semisupervised_dice<W> for any other DICE_W, so runs with different Dice weights never share a folder.
track_dir() {
    case "$1" in
        semisupervised) if [ "$DICE_W" = 1 ]; then echo semisupervised; else echo "semisupervised_dice$DICE_W"; fi ;;
        *) echo "$1" ;;
    esac
}

gm_summary() {
    [ "$DRY_RUN" = 1 ] && { echo ">>> $PYTHON $RECIPES_DIR/summarize_sweep.py $OUT/sweep_$GM_TAG/$GM_MODEL"; return 0; }
    "$PYTHON" "$RECIPES_DIR/summarize_sweep.py" "$OUT/sweep_$GM_TAG/$GM_MODEL"
}

# Dispatch: votemorph | baselines | conventional | sweep | summary | regsweep | regsummary | all
main() {
    local phase="${1:-all}" track
    case "$phase" in
        votemorph|all)
            for track in $TRACKS; do
                if [ "$track" = semisupervised ] && [ "$DICE_W" = 0 ]; then
                    echo ">>> Skipping the semisupervised VoteMorph run: DICE_W=0 is the unsupervised track"; continue
                fi
                local run="$OUT/votemorph_$GM_TAG/$GM_MODEL/$(track_dir "$track")"
                [ "$AUGMENT" = 1 ] && run+="_aug"
                gm_train "$run/training" "$EPOCHS" "$GM_PATIENCE" $(track_flags_gm "$track")
                gm_test "$run/training" "$run/testing"
                [ "$DRY_RUN" = 1 ] || bash "$RECIPES_DIR/sync_results.sh" "$run"    # copy the finished run to the results store
            done ;;&
        baselines|all)
            for track in $TRACKS; do
                if [ "$track" = semisupervised ] && [ "$DICE_W" = 0 ]; then
                    echo ">>> Skipping the semisupervised baselines: DICE_W=0 is the unsupervised track"; continue
                fi
                bl_run "$OUT/baselines/$(track_dir "$track")" all "$BL_DETERMINISTIC" "${BL_LOSS[@]}" $(track_flags_bl "$track")
                bl_run "$OUT/baselines/$(track_dir "$track")" all "$BL_PROBABILISTIC" "${BL_PROB_LOSS[@]}" $(track_flags_bl "$track")
            done ;;&
        conventional|all)
            bl_run "$OUT/baselines/conventional" test "$BL_CONVENTIONAL" "${BL_CONV_FLAGS[@]}" ;;
        sweep) gm_sweep ;;
        summary) gm_summary ;;
        regsweep) gm_regsweep ;;
        regsummary) gm_regsummary ;;
        votemorph|baselines) ;;
        *) echo "Usage: $0 {votemorph|baselines|conventional|sweep|summary|regsweep|regsummary|all}" >&2; return 2 ;;
    esac
}
