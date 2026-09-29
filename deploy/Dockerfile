# Training image: the Node game workers and the Python learner in one container.
# Build from the repository root: docker build -f deploy/Dockerfile -t suika-training .
# Runs on CPU-only and NVIDIA GPU machines alike (PyTorch's CUDA build falls back to the CPU).
FROM node:26-bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl unzip \
    && rm -rf /var/lib/apt/lists/*

# AWS CLI v2 for the S3 sync of inputs, checkpoints and logs.
RUN curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o /tmp/awscli.zip \
    && unzip -q /tmp/awscli.zip -d /tmp \
    && /tmp/aws/install \
    && rm -rf /tmp/aws /tmp/awscli.zip

COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /uvx /usr/local/bin/

WORKDIR /app

# Node workspaces first, so source edits do not reinstall dependencies.
COPY package.json package-lock.json tsconfig.base.json tsconfig.json ./
COPY packages/core/package.json packages/core/
COPY packages/engine/package.json packages/engine/
COPY packages/extractor/package.json packages/extractor/
COPY packages/overlay/package.json packages/overlay/
COPY packages/bundle/package.json packages/bundle/
COPY packages/sim/package.json packages/sim/
RUN npm ci --no-audit --no-fund

# Python environment from the lock file, then the learner itself.
COPY learner/pyproject.toml learner/uv.lock learner/
RUN cd learner && uv sync --frozen --no-dev --no-install-project
COPY packages packages
COPY learner learner
RUN cd learner && uv sync --frozen --no-dev

COPY deploy/entrypoint.sh /usr/local/bin/suika-train
RUN chmod +x /usr/local/bin/suika-train

ENTRYPOINT ["/usr/local/bin/suika-train"]
