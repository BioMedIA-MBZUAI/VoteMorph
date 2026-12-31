#!/usr/bin/env bash
# Optional: copy finished run folders to a results store, keeping the path below experiments/.
# Usage: bash sync_results.sh RUN_DIR [RUN_DIR ...]      e.g. experiments/OASIS/votemorph_v2/votemorph_coarsetofinest_svf/unsupervised
# The target comes from RESULTS_SYNC_TARGET or from task_recipes/results_sync.conf (not in git):
#   RESULTS_SYNC_TARGET=user@host:/path/to/results   (a remote store)
#   RESULTS_SYNC_TARGET=/path/to/results             (a local store)
#   RESULTS_SYNC_TARGET=relay      (a machine that cannot reach the store: only marks the run as ready)
# Without a target nothing is copied. Nothing is ever deleted at the target, and a failed copy never fails the run:
# the same command can be repeated later.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -z "${RESULTS_SYNC_TARGET:-}" ] && [ -f "$here/results_sync.conf" ] && source "$here/results_sync.conf"
[ -n "${RESULTS_SYNC_TARGET:-}" ] || exit 0
status=0
for run in "$@"; do
    [ -d "$run" ] || { echo "sync_results: no folder $run" >&2; status=1; continue; }
    run="$(cd "$run" && pwd -L)"            # logical path: experiments/ may be a link to another disk
    case "$run" in */experiments/*) rel="${run##*/experiments/}" ;;
        *) echo "sync_results: $run is not below experiments/, not copied" >&2; status=1; continue ;;
    esac
    # relay: this machine cannot reach the store; mark the run so that another machine can fetch it.
    if [ "$RESULTS_SYNC_TARGET" = relay ]; then
        # Already copied and nothing changed since: leave it.
        if [ -f "$run/.synced_to_results_store" ] && [ -z "$(find "$run" -type f -newer "$run/.synced_to_results_store" ! -name '.synced_to_results_store' ! -name '.ready_for_results_store' -print -quit)" ]; then continue; fi
        rm -f "$run/.synced_to_results_store"; date '+%F %T' > "$run/.ready_for_results_store"
        echo ">>> sync_results: $rel marked for the relay"; continue
    fi
    echo ">>> sync_results: $rel -> $RESULTS_SYNC_TARGET"
    if rsync -rt --mkpath --timeout=600 --exclude '._*' --exclude .DS_Store --exclude training.lock \
             -e "ssh -o BatchMode=yes -o ConnectTimeout=20 ${RESULTS_SYNC_SSH_OPTS:-}" "$run/" "$RESULTS_SYNC_TARGET/$rel/"; then
        date '+%F %T' > "$run/.synced_to_results_store"
        # RESULTS_SYNC_PRUNE=1: once every file is in the store with the same size, remove the per-pair
        # test volumes here (testing_*/run_*/pair_*); checkpoints, histories, summaries and case tables stay.
        if [ "${RESULTS_SYNC_PRUNE:-0}" = 1 ] && [ -z "$(rsync -rtn --size-only -i --exclude '._*' --exclude .DS_Store --exclude training.lock \
               --exclude .synced_to_results_store -e "ssh -o BatchMode=yes -o ConnectTimeout=20 ${RESULTS_SYNC_SSH_OPTS:-}" "$run/" "$RESULTS_SYNC_TARGET/$rel/" | grep '^[<>]f')" ]; then
            n=$(find "$run" -mindepth 3 -maxdepth 3 -type d -path '*/testing_*/run_*/pair_*' | wc -l)
            [ "$n" -gt 0 ] && find "$run" -mindepth 3 -maxdepth 3 -type d -path '*/testing_*/run_*/pair_*' -exec rm -rf {} + \
                && echo "pair volumes moved to $RESULTS_SYNC_TARGET/$rel on $(date '+%F %T')" > "$run/.pair_volumes_in_results_store" \
                && echo ">>> sync_results: $rel copied and verified; $n pair folders removed here"
        fi
    else
        echo "sync_results: WARNING copy of $rel failed; repeat: bash $here/sync_results.sh $run" >&2; status=1
    fi
done
exit 0
