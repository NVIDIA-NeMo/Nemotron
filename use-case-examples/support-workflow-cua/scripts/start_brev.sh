#!/usr/bin/env bash
set -euo pipefail
TUTORIAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TUTORIAL_JUPYTER_PORT="${TUTORIAL_JUPYTER_PORT:-8889}"
mkdir -p "$TUTORIAL_ROOT/cache/huggingface" "$TUTORIAL_ROOT/artifacts"
# Reuse the named container to preserve all worker venvs and experiment processes.
if docker container inspect support-workflow-tutorial >/dev/null 2>&1; then
  docker start support-workflow-tutorial
else
  docker run -d --name support-workflow-tutorial --gpus all --ipc=host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -p "$TUTORIAL_JUPYTER_PORT:8888" -v "$TUTORIAL_ROOT:/workspace/tutorial" \
    -e HF_HOME=/workspace/tutorial/cache/huggingface \
    -e TUTORIAL_HARDWARE_PROFILE="${TUTORIAL_HARDWARE_PROFILE:-default}" \
    -e HF_TOKEN -e WANDB_API_KEY \
    nemo-rl-support:tutorial
fi
# The upstream image owns the checkout as nemo-runtime. The tutorial kernel
# runs as root and verifies the Git revision of this exact image-owned path.
docker exec support-workflow-tutorial git config --global --replace-all safe.directory /opt/nemo-rl '^/opt/nemo-rl$'
docker exec support-workflow-tutorial /opt/tutorial-venv/bin/python /workspace/tutorial/scripts/runtime_patches.py --apply
docker port support-workflow-tutorial 8888
echo "Jupyter is running. Open the tutorial using the Support workflow tutorial kernel inside this container."
