#!/usr/bin/env bash
# Run on the Brev VM host, from the unpacked tutorial directory.
set -euo pipefail
TUTORIAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NRL_SHA=6331e5bf6f40910e48ae1e4411c2125ab45882fd
NRL_SOURCE="$TUTORIAL_ROOT/vendor/RL"
mkdir -p "$TUTORIAL_ROOT/vendor" "$TUTORIAL_ROOT/artifacts"
if [[ ! -d "$NRL_SOURCE/.git" ]]; then
  git clone https://github.com/NVIDIA-NeMo/RL.git "$NRL_SOURCE"
fi
if [[ -n "$(git -C "$NRL_SOURCE" status --porcelain)" ]]; then
  echo "Refusing to overwrite edits in $NRL_SOURCE" >&2
  exit 1
fi
git -C "$NRL_SOURCE" fetch origin "$NRL_SHA"
git -C "$NRL_SOURCE" checkout --detach "$NRL_SHA"
git -C "$NRL_SOURCE" submodule update --init --recursive
# Build the release image from exactly the source/lockfile/submodules used here.
docker buildx build --load --target release \
  -f "$NRL_SOURCE/docker/Dockerfile" \
  --build-context "nemo-rl=$NRL_SOURCE" \
  --build-arg "NRL_GIT_REF=$NRL_SHA" \
  --build-arg "NEMO_RL_COMMIT=$NRL_SHA" \
  --build-arg SKIP_SGLANG_BUILD=1 --build-arg SKIP_TRTLLM_BUILD=1 \
  --build-arg HYBRID_EP_MULTINODE=0 --build-arg CUSTOM_SETUP_FNAME= \
  -t nemo-rl-support:base "$NRL_SOURCE"
docker buildx build --load -f "$TUTORIAL_ROOT/Dockerfile" \
  -t nemo-rl-support:tutorial "$TUTORIAL_ROOT"
docker image inspect nemo-rl-support:tutorial > "$TUTORIAL_ROOT/artifacts/container-inspect.json"
git -C "$NRL_SOURCE" submodule status --recursive > "$TUTORIAL_ROOT/artifacts/submodules.txt"
echo "Built nemo-rl-support:tutorial. Next: bash scripts/start_brev.sh"
