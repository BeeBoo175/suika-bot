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
RUN_NAME="ec2-run-001"
PRACTICE_MINUTES=360
HARD_LIMIT_MINUTES=400
SYNC_MINUTES=5
CHECKPOINT_MINUTES=5
# Workers and games/worker auto-scale inside suika-practice to container CPUs, RAM, and GPU.
PRACTICE_ARGS="--eval-every 20 --eval-empty 48 --eval-late 96 --patience 25"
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

retry() {
    local attempts=$1 delay=$2
    shift 2
    local n=1
    until "$@"; do
        if ((n >= attempts)); then
            return 1
        fi
        log WARN "attempt $n/$attempts failed; retrying in ${delay}s"
        sleep "$delay"
        n=$((n + 1))
    done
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
    curl -sf --connect-timeout 2 --max-time 3 -X PUT "$METADATA/api/token" \
        -H "X-aws-ec2-metadata-token-ttl-seconds: 300"
}

# A spot instance learns of its reclaim two minutes ahead through the instance metadata, not by a
# signal; this turns that notice into a stop, so practice saves and the last sync runs in time.
watch_spot_notice() {
    local token
    while sleep 5; do
        token=$(metadata_token) || continue
        if curl -sf --connect-timeout 2 --max-time 3 -H "X-aws-ec2-metadata-token: $token" \
            "$METADATA/meta-data/spot/instance-action" >/dev/null; then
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
    if command -v dnf >/dev/null; then
        dnf install -y docker
    elif command -v apt-get >/dev/null; then
        apt-get update -y && apt-get install -y docker.io
    else
        log ERROR "no supported package manager (dnf/apt-get) found to install docker"
        return 1
    fi
}

ecr_login() {
    aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${IMAGE%%/*}"
}

instance_type=$(curl -sf --connect-timeout 2 --max-time 3 \
    -H "X-aws-ec2-metadata-token: $(metadata_token)" "$METADATA/meta-data/instance-type" || echo "unknown")
log INFO "run $RUN_NAME on $instance_type"
install_docker_if_missing || exit 1
systemctl start docker || exit 1

log INFO "pulling $IMAGE"
retry 5 5 ecr_login || exit 1
retry 5 5 docker pull "$IMAGE" || exit 1

gpu_flags=()
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    if docker info 2>/dev/null | grep -qi nvidia; then
        log INFO "GPU and NVIDIA Docker runtime found; passing --gpus all"
        gpu_flags=(--gpus all)
    else
        log WARN "GPU found via nvidia-smi, but NVIDIA Docker runtime is unavailable; running on CPU"
    fi
fi

watch_spot_notice &
watcher_pid=$!

# Host networking lets the AWS CLI inside reach the instance role through the metadata service.
# --shm-size=4g avoids Docker's 64MB /dev/shm default; --ulimit nofile supports 48+ Node workers.
docker run --name "$CONTAINER" --init --network host --shm-size=4g --ulimit nofile=65536:65536 \
    --stop-timeout "$STOP_TIMEOUT_SECONDS" "${gpu_flags[@]}" \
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
