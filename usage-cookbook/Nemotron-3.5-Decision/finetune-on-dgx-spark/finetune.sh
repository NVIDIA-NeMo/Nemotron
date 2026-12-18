#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Fine-tune Nemotron 3.5 Decision 8B with LoRA on one DGX Spark.
# Written by Adewale Akinfaderin and Alex Steiner.
#
# Run from the folder that contains this script, one stage at a time:
#   ./finetune.sh data        download the syllogism dataset, write data/train.jsonl + data/validation.jsonl
#   ./finetune.sh setup       build the training container, download the model, pull the vLLM image
#   ./finetune.sh train       LoRA fine-tuning (about 45 minutes; run it inside tmux)
#   ./finetune.sh check       reload the fine-tuned checkpoint and check it
#   ./finetune.sh serve       serve the base model on port 8000 and the fine-tuned model on port 8001
#   ./finetune.sh quantize    make a 4-bit NVFP4 copy of the fine-tuned model (about 6 minutes)
#   ./finetune.sh serve-nvfp4 serve the NVFP4 model alone on port 8002
#   ./finetune.sh stop        stop all servers
set -euo pipefail
cd "$(dirname "$0")"
WORK="$PWD"

DATA_REPO="https://github.com/neuro-symbolic-ai/semeval_2026_task_11"
DATA_REV="6f71ea846770f9418c7d2845ec6c25e59f885bd7"
RECIPE_REPO="https://github.com/NVIDIA/model-distillation-finetuning-recipes"
RECIPE_REV="a9c14452432d91d35713a0ed8deb9577c1304f92"
MODEL_ID="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
MODEL_REV="23d5cfcfa6df559b92b1d4be81c7d980055f829e"
TRAIN_IMAGE="decision-ft:local"
QUANT_IMAGE="decision-ft:quant"   # the training image + NVIDIA ModelOpt 0.49.0
VLLM_IMAGE="vllm/vllm-openai:nemotron-3.5-decision-8b"
RUN="lora"   # output folder name under outputs/

in_container() {   # run a command in the training container with the work folders mounted
  docker run --rm --gpus all --ipc=host \
    -v "$WORK/recipes:/workspace/model-distillation-finetuning-recipes" \
    -v "$WORK/models:/models" \
    -v "$WORK/data:/data:ro" \
    -v "$WORK/outputs:/outputs" \
    "$TRAIN_IMAGE" bash -c "$1"
}

serve_one() {   # serve_one <container-name> <host-port> <model-folder> <served-name>
  docker rm -f "$1" >/dev/null 2>&1 || true
  docker run -d --name "$1" --gpus all --shm-size=1g -p "$2:8000" \
    -v "$3:/model:ro" "$VLLM_IMAGE" \
    /model --served-model-name "$4" --host 0.0.0.0 --port 8000 \
    --max-model-len 32768 --max-num-batched-tokens 32768 --gpu-memory-utilization 0.3 >/dev/null
}

case "${1:-}" in
  data)
    mkdir -p data
    [ -d semeval ] || git clone -q "$DATA_REPO" semeval
    git -C semeval checkout -q "$DATA_REV"
    cp "semeval/train_data/subtask 1/train_data.json" data/train_data.json
    cp "semeval/test_data/subtask 1/test_data_subtask_1.json" data/test_data.json
    python3 make_data.py
    ;;

  setup)
    mkdir -p models outputs
    [ -d recipes ] || git clone -q "$RECIPE_REPO" recipes
    git -C recipes checkout -q "$RECIPE_REV"
    docker build -t decision-ft:base recipes/docker/
    # the recipe's native decision path is tested with transformers 5.24.1
    printf 'FROM decision-ft:base\nRUN pip install -q "transformers==5.24.1"\n' | docker build -t "$TRAIN_IMAGE" -
    in_container "python -c \"from huggingface_hub import snapshot_download; \
snapshot_download('$MODEL_ID', revision='$MODEL_REV', local_dir='/models/decision-8b-bf16')\""
    docker pull "$VLLM_IMAGE"
    du -sh models/decision-8b-bf16
    ;;

  train)
    test -s data/train.jsonl || { echo "run ./finetune.sh data first"; exit 1; }
    if [ -e "outputs/$RUN" ]; then echo "outputs/$RUN already exists; move it away to train again"; exit 1; fi
    # 863 rows / batch 16 = 54 steps per epoch, 162 steps in all. Validation runs every 20 steps
    # and the checkpoint with the best validation accuracy is exported to outputs/lora/best/
    in_container "torchrun --standalone --nproc-per-node=1 --module scripts.decision_model.finetune_fsdp2 \
      --method lora --native-decision \
      --checkpoint /models/decision-8b-bf16 \
      --train /data/train.jsonl --eval /data/validation.jsonl --eval-every 20 \
      --output /outputs/$RUN \
      --batch 16 --per-device-batch-size 8 --epochs 3 \
      --lr 3e-5 --rank 32 --alpha 64 \
      2>&1 | tee /outputs/$RUN.log; rc=\${PIPESTATUS[0]}; \
      chown -R $(id -u):$(id -g) /outputs; exit \$rc"
    # the container runs as root, so the chown above gives the files back to you
    ;;

  check)
    test -d "outputs/$RUN/best" || { echo "run ./finetune.sh train first"; exit 1; }
    in_container "python -m scripts.decision_model.validate_checkpoint --native-decision \
      --checkpoint /outputs/$RUN/best --data /data/validation.jsonl --method lora"
    ;;

  serve)
    test -d "outputs/$RUN/best" || { echo "run ./finetune.sh train first"; exit 1; }
    serve_one decision-base 8000 "$WORK/models/decision-8b-bf16" base
    serve_one decision-ft   8001 "$WORK/outputs/$RUN/best"       finetuned
    echo "starting; waiting for both servers (2-5 minutes)..."
    for c in decision-base:8000 decision-ft:8001; do
      until curl -sf "http://localhost:${c#*:}/health" >/dev/null; do
        if [ "$(docker inspect -f '{{.State.Running}}' "${c%:*}")" != true ]; then
          docker logs --tail 30 "${c%:*}"; echo "${c%:*} stopped; see the log above"; exit 1
        fi
        sleep 5
      done
      echo "${c%:*} ready on port ${c#*:}"
    done
    ;;

  quantize)
    test -d "outputs/$RUN/best" || { echo "run ./finetune.sh train first"; exit 1; }
    if [ -e "outputs/$RUN-nvfp4" ]; then echo "outputs/$RUN-nvfp4 already exists; move it away to quantize again"; exit 1; fi
    printf 'FROM %s\nRUN pip install -q "nvidia-modelopt==0.49.0"\n' "$TRAIN_IMAGE" | docker build -q -t "$QUANT_IMAGE" -
    docker run --rm --gpus all --ipc=host -v "$WORK:/work" "$QUANT_IMAGE" bash -c \
      "python /work/quantize.py /work/outputs/$RUN/best /work/data/train.jsonl /work/nvfp4_recipe.yaml \
         /work/outputs/$RUN-nvfp4 2>&1 | tee /work/outputs/$RUN-nvfp4.log; rc=\${PIPESTATUS[0]}; \
       chown -R $(id -u):$(id -g) /work/outputs; exit \$rc"
    du -sh "outputs/$RUN/best" "outputs/$RUN-nvfp4"
    ;;

  serve-nvfp4)
    # run the NVFP4 server ALONE: starting it next to another vLLM server hung a test DGX Spark twice
    others=$(docker ps --format '{{.Names}} {{.Image}}' | grep -i vllm | grep -v '^decision-nvfp4 ' || true)
    if [ -n "$others" ]; then
      echo "other vLLM servers are running; stop them first (./finetune.sh stop, docker stop <name>):"; echo "$others"; exit 1
    fi
    serve_one decision-nvfp4 8002 "$WORK/outputs/$RUN-nvfp4" nvfp4
    echo "starting; waiting for the server (2-5 minutes)..."
    until curl -sf http://localhost:8002/health >/dev/null; do
      if [ "$(docker inspect -f '{{.State.Running}}' decision-nvfp4)" != true ]; then
        docker logs --tail 30 decision-nvfp4; echo "decision-nvfp4 stopped; see the log above"; exit 1
      fi
      sleep 5
    done
    echo "decision-nvfp4 ready on port 8002"
    ;;

  stop)
    for c in decision-base decision-ft decision-nvfp4; do
      if docker inspect "$c" >/dev/null 2>&1; then docker rm -f "$c" >/dev/null; echo "stopped $c"; fi
    done
    ;;

  *)
    sed -n '9,16p' "$0" | sed 's/^#   //'
    exit 1
    ;;
esac
