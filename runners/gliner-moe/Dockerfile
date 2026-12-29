# gliner-moe runner island: GLiNER-MoE-MultiLingual on CPU (python 3.13).
#
# Build from the REPO ROOT so the runner-protocol path dependency
# (../_protocol) is inside the build context:
#   docker build -f runners/gliner-moe/Dockerfile -t gliner-moe-runner .
#
# The checkpoint (~6 GB) downloads into the container's HF cache on the
# first predict. To keep it across restarts, mount one:
#   docker run -v gliner-moe-hf-cache:/root/.cache/huggingface -p 8031:8031 gliner-moe-runner
# (baking weights into the image is left to the deployer — CI must never
# download model weights).

FROM python:3.13-slim

# uv: the island is a uv project; uv.lock is the reproducible environment
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /runner/gliner-moe

# git: the author's gliner fork is a git dependency
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# dependency manifests first so the (torch-heavy) layer caches
COPY runners/gliner-moe/pyproject.toml runners/gliner-moe/uv.lock runners/gliner-moe/.python-version runners/gliner-moe/README.md ./
COPY runners/_protocol /runner/_protocol
RUN uv sync --frozen --no-dev

# then the island's own code (the editable self-install refreshes)
COPY runners/gliner-moe/src /runner/gliner-moe/src
RUN uv sync --frozen --no-dev

EXPOSE 8031

CMD ["uv", "run", "--frozen", "--no-dev", "uvicorn", \
     "gliner_moe_runner.server:app", "--host", "0.0.0.0", "--port", "8031"]
