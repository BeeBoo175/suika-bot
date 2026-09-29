#!/usr/bin/env bash
# Training container entry: fetch the inputs, build the expert dataset and the copied player if
# they are missing, then practise under a hard time limit while the run directory is copied to S3
# every few minutes, so a reclaimed machine loses at most one sync interval.
#
# Settings (environment variables; docs/runbooks/cloud-training.md has the full guide):
#   RUN_NAME            run name; files go to .cache/runs/<run> (required)
#   S3_URI              s3://bucket/prefix holding inputs/, datasets/, models/ and runs/;
#                       unset keeps everything inside the container's /app/.cache
#   PRACTICE_MINUTES    practice budget summed over resumes, passed as --minutes (default 60)
#   HARD_LIMIT_MINUTES  wall-clock cap for this container, setup included (default budget + 30)
#   SYNC_MINUTES        minutes between uploads of the run directory (default 5)
#   CHECKPOINT_MINUTES  minutes between checkpoints, passed as --checkpoint-minutes (default 5)
#   PRACTICE_ARGS       further suika-practice arguments, separated by spaces
set -euo pipefail

readonly APP_DIR=/app
readonly CACHE_DIR="$APP_DIR/.cache"
readonly BIN_DIR="$APP_DIR/learner/.venv/bin"
readonly DATASET_NAME=expert-c32
readonly MODEL_FILE=imitation.pt
# Seconds a stopping step gets to save before it is killed; under the two minutes of a spot notice.
readonly STOP_GRACE_SECONDS=90
readonly POLL_SECONDS=5

log() {
    printf '%s [entrypoint] %s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" "$2"
}

fail() {
    log ERROR "$1"
    exit 2
}

require_minutes() {
    local name=$1 value=$2
    if [[ ! $value =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ $value =~ ^0+([.]0+)?$ ]]; then
        fail "$name must be a positive number of minutes, not '$value'"
    fi
}

RUN_NAME=${RUN_NAME:-}
S3_URI=${S3_URI:-}
S3_URI=${S3_URI%/}
PRACTICE_MINUTES=${PRACTICE_MINUTES:-60}
SYNC_MINUTES=${SYNC_MINUTES:-5}
CHECKPOINT_MINUTES=${CHECKPOINT_MINUTES:-5}
PRACTICE_ARGS=${PRACTICE_ARGS:-}

# The run name becomes a directory and an S3 key, so only plain names pass.
if [[ ! $RUN_NAME =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]]; then
    fail "RUN_NAME must be 1 to 64 letters, digits, '.', '_' or '-', starting with a letter or digit"
fi
if [[ -n $S3_URI && ! $S3_URI =~ ^s3://[a-z0-9][a-z0-9.-]{1,62}(/[A-Za-z0-9._/-]*)?$ ]]; then
    fail "S3_URI must look like s3://bucket/prefix, not '$S3_URI'"
fi
require_minutes PRACTICE_MINUTES "$PRACTICE_MINUTES"
require_minutes SYNC_MINUTES "$SYNC_MINUTES"
require_minutes CHECKPOINT_MINUTES "$CHECKPOINT_MINUTES"
HARD_LIMIT_MINUTES=${HARD_LIMIT_MINUTES:-$(awk -v m="$PRACTICE_MINUTES" 'BEGIN { print int(m) + 30 }')}
require_minutes HARD_LIMIT_MINUTES "$HARD_LIMIT_MINUTES"

readonly RUN_DIR="$CACHE_DIR/runs/$RUN_NAME"
readonly SYNC_SECONDS=$(awk -v m="$SYNC_MINUTES" 'BEGIN { print int(m * 60) }')
readonly DEADLINE=$(($(date +%s) + $(awk -v m="$HARD_LIMIT_MINUTES" 'BEGIN { print int(m * 60) }')))

stop_requested=false
child_pid=

on_stop_signal() {
    stop_requested=true
    log WARN "stop requested; the current step saves and stops"
    if [[ -n $child_pid ]]; then
        kill -TERM "$child_pid" 2>/dev/null || true
    fi
}
trap on_stop_signal TERM INT

s3_enabled() {
    [[ -n $S3_URI ]]
}

# Downloads never fail the run on their own: a missing prefix just means nothing to fetch yet.
s3_fetch() {
    local remote=$1 local_dir=$2
    mkdir -p "$local_dir"
    aws s3 sync "$S3_URI/$remote" "$local_dir" --only-show-errors --no-progress \
        || log WARN "could not fetch $S3_URI/$remote"
}

s3_upload() {
    local local_dir=$1 remote=$2
    if [[ ! -d $local_dir ]]; then
        return 0
    fi
    aws s3 sync "$local_dir" "$S3_URI/$remote" --only-show-errors --no-progress \
        --exclude '*.tmp' --exclude '*.tmp.js' \
        || log WARN "could not upload $local_dir to $S3_URI/$remote; the next sync retries"
}

sync_run_up() {
    if s3_enabled; then
        s3_upload "$RUN_DIR" "runs/$RUN_NAME"
    fi
}

# Runs one step in the background so stop signals reach it at once, enforces the deadline (stop,
# then kill after the grace period) and copies the run directory to S3 every SYNC_MINUTES.
supervise() {
    local name=$1
    shift
    local status=0 next_sync=$(($(date +%s) + SYNC_SECONDS)) kill_at=0 now
    log INFO "starting $name"
    "$@" &
    child_pid=$!
    if [[ $stop_requested == true ]]; then
        kill -TERM "$child_pid" 2>/dev/null || true
    fi
    while kill -0 "$child_pid" 2>/dev/null; do
        now=$(date +%s)
        if ((now >= DEADLINE && kill_at == 0)); then
            log WARN "hard limit of $HARD_LIMIT_MINUTES min reached; stopping $name"
            kill -TERM "$child_pid" 2>/dev/null || true
            kill_at=$((now + STOP_GRACE_SECONDS))
        fi
        if ((kill_at > 0 && now >= kill_at)); then
            log ERROR "$name did not stop within $STOP_GRACE_SECONDS s; killing it"
            kill -KILL "$child_pid" 2>/dev/null || true
        fi
        if ((now >= next_sync)); then
            sync_run_up
            next_sync=$((now + SYNC_SECONDS))
        fi
        sleep "$POLL_SECONDS" &
        wait $! || true
    done
    wait "$child_pid" || status=$?
    child_pid=
    if ((status != 0)); then
        log ERROR "$name exited with status $status"
    fi
    return "$status"
}

continue_or_exit() {
    if [[ $stop_requested == true ]] || (($(date +%s) >= DEADLINE)); then
        log WARN "stopping before practice started"
        exit 0
    fi
}

# A setup step that ended because a stop was asked for is a clean stop, anything else a failure.
stop_or_fail() {
    continue_or_exit
    fail "$1 failed; see the lines above"
}

fetch_inputs() {
    if ! s3_enabled; then
        log INFO "S3_URI not set; using the files already under $CACHE_DIR"
        return 0
    fi
    log INFO "fetching inputs from $S3_URI"
    s3_fetch "datasets/$DATASET_NAME" "$CACHE_DIR/datasets/$DATASET_NAME"
    s3_fetch models "$CACHE_DIR/models"
    s3_fetch "runs/$RUN_NAME" "$RUN_DIR"
    if [[ ! -d $CACHE_DIR/datasets/$DATASET_NAME ]] || [[ -z $(ls -A "$CACHE_DIR/datasets/$DATASET_NAME") ]]; then
        s3_fetch inputs/replays "$CACHE_DIR/inputs/replays"
        s3_fetch inputs/replays-coop "$CACHE_DIR/inputs/replays-coop"
    fi
}

build_dataset_if_missing() {
    local dataset_dir="$CACHE_DIR/datasets/$DATASET_NAME"
    if [[ -d $dataset_dir && -n $(ls -A "$dataset_dir") ]]; then
        log INFO "expert dataset present"
        return 0
    fi
    if [[ -z $(ls -A "$CACHE_DIR/inputs/replays" 2>/dev/null) ]]; then
        fail "no expert dataset and no replays under $CACHE_DIR/inputs/replays to build one from"
    fi
    supervise "expert dataset" "$BIN_DIR/suika-expert-data" || stop_or_fail "expert dataset"
    if s3_enabled; then
        s3_upload "$dataset_dir" "datasets/$DATASET_NAME"
    fi
}

build_model_if_missing() {
    if [[ -f $CACHE_DIR/models/$MODEL_FILE ]]; then
        log INFO "copied player present"
        return 0
    fi
    supervise "copied player" "$BIN_DIR/suika-imitate" --log "$CACHE_DIR/models/imitation-log.txt"         || stop_or_fail "copied player"
    if s3_enabled; then
        s3_upload "$CACHE_DIR/models" models
    fi
}

practise() {
    local arguments=(--run "$RUN_NAME" --minutes "$PRACTICE_MINUTES" --checkpoint-minutes "$CHECKPOINT_MINUTES")
    local status=0 extra=()
    if [[ -f $RUN_DIR/checkpoint.pt ]]; then
        log INFO "checkpoint found; resuming run $RUN_NAME"
        arguments+=(--resume)
    fi
    if [[ -n $PRACTICE_ARGS ]]; then
        read -r -a extra <<<"$PRACTICE_ARGS"
        arguments+=("${extra[@]}")
    fi
    supervise practice "$BIN_DIR/suika-practice" "${arguments[@]}" || status=$?
    sync_run_up
    log INFO "run directory synced; practice exited with status $status"
    return "$status"
}

cd "$APP_DIR"
log INFO "run $RUN_NAME: practice $PRACTICE_MINUTES min, hard limit $HARD_LIMIT_MINUTES min, sync every $SYNC_MINUTES min"
fetch_inputs
continue_or_exit
build_dataset_if_missing
continue_or_exit
build_model_if_missing
continue_or_exit
practise
