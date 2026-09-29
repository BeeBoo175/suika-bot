#!/bin/bash
# EC2 user data: run one training container, then power the instance off. Launched with the
# shutdown behaviour "terminate", powering off ends billing for the machine and its disk.
# Edit the settings block, then paste the whole file as the instance's user data
# (docs/runbooks/cloud-training.md walks through the launch).
set -uo pipefail

# ---- settings -----------------------------------------------------------------------------
IMAGE="123456789012.dkr.ecr.us-east-1.amazonaws.com/suika-training:latest"
REGION="us-east-1"
S3_URI="s3://your-bucket/suika"
RUN_NAME="ec2-run-1"
PRACTICE_MINUTES=240
HARD_LIMIT_MINUTES=270
SYNC_MINUTES=5
CHECKPOINT_MINUTES=5
PRACTICE_ARGS=""
# -------------------------------------------------------------------------------------------

readonly CONTAINER=suika-training
readonly LOG_FILE=/var/log/suika-training.log
# Extra minutes before the backstop power-off, covering the image pull and the final sync.
readonly BACKSTOP_MARGIN_MINUTES=20
# Seconds docker gives the container to save after a stop; a spot notice gives two minutes.
readonly STOP_TIMEOUT_SECONDS=100
readonly METADATA=http://169.254.169.254/latest

exec > >(tee -a "$LOG_FILE") 2>&1

log() {
    printf '%s [instance] %s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" "$2"
}

finish() {
    log INFO "uploading this log and powering off"
    aws s3 cp "$LOG_FILE" "$S3_URI/runs/$RUN_NAME/instance.log" --region "$REGION" --only-show-errors \
        || log WARN "could not upload $LOG_FILE"
    shutdown -h now
}
trap finish EXIT

# Backstop: the machine powers off even if anything below hangs.
shutdown -h "+$((HARD_LIMIT_MINUTES + BACKSTOP_MARGIN_MINUTES))"

metadata_token() {
    curl -sf -X PUT "$METADATA/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 300"
}

# A spot instance learns of its reclaim two minutes ahead through the instance metadata, not by a
# signal; this turns that notice into a stop, so practice saves and the last sync runs in time.
watch_spot_notice() {
    local token
    while sleep 5; do
        token=$(metadata_token) || continue
        if curl -sf -H "X-aws-ec2-metadata-token: $token" "$METADATA/meta-data/spot/instance-action" >/dev/null; then
            log WARN "spot reclaim notice; stopping the container"
            docker stop -t "$STOP_TIMEOUT_SECONDS" "$CONTAINER" >/dev/null
            return
        fi
    done
}

install_docker_if_missing() {
    if command -v docker >/dev/null; then
        return 0
    fi
    log INFO "installing docker"
    dnf install -y docker
}

log INFO "run $RUN_NAME on $(curl -sf -H "X-aws-ec2-metadata-token: $(metadata_token)" "$METADATA/meta-data/instance-type")"
install_docker_if_missing || exit 1
systemctl start docker || exit 1

log INFO "pulling $IMAGE"
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${IMAGE%%/*}" \
    || exit 1
docker pull "$IMAGE" || exit 1

gpu_flags=()
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    log INFO "GPU found; passing it to the container"
    gpu_flags=(--gpus all)
fi

watch_spot_notice &
watcher_pid=$!

# Host networking lets the AWS CLI inside reach the instance role through the metadata service.
docker run --name "$CONTAINER" --init --network host --stop-timeout "$STOP_TIMEOUT_SECONDS" "${gpu_flags[@]}" \
    -e AWS_REGION="$REGION" \
    -e AWS_DEFAULT_REGION="$REGION" \
    -e RUN_NAME="$RUN_NAME" \
    -e S3_URI="$S3_URI" \
    -e PRACTICE_MINUTES="$PRACTICE_MINUTES" \
    -e HARD_LIMIT_MINUTES="$HARD_LIMIT_MINUTES" \
    -e SYNC_MINUTES="$SYNC_MINUTES" \
    -e CHECKPOINT_MINUTES="$CHECKPOINT_MINUTES" \
    -e PRACTICE_ARGS="$PRACTICE_ARGS" \
    "$IMAGE"
log INFO "container exited with status $?"
kill "$watcher_pid" 2>/dev/null
