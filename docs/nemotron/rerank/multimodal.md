# Fine-Tune Nemotron 3.5 Rerankers

<a id="fine-tune-multimodal-rerankers"></a>

The `nemotron-3.5` profile fine-tunes
[Nemotron 3.5 Rerank 1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16)
by default. To fine-tune a larger model, use the [Rerank 8B overrides](#fine-tune-rerank-8b).

The reranker uses the embedding recipe’s generator and hard-negative miner.
You can start with raw documents or reuse prepared data. Deploy the consolidated
checkpoint directly with vLLM and skip Stage 4 export.

Use text-only, image-only, or paired documents. Images are optional.
For model selection and other workflows, refer to [Nemotron Reranking Fine-Tuning](index.md).

## Prerequisites

Complete the [CLI installation](../embed/multimodal.md#prerequisites)
and use a Linux machine with Python 3.12 and NVIDIA GPUs. Start with local
execution and inspect memory use with your image sizes, sequence lengths, and
batch settings before scaling. Full fine-tuning updates all model weights.

For a small save-and-resume verification using the production checkpoint writer,
refer to [Run a Basic Verification](../embed/multimodal.md#run-a-basic-verification).

### Checkpoint Resources

Budget disk space for optimizer state, sharded weights, and the consolidated
model. With `optimizer_backend=flash_adamw` and
`flash_adamw_master_weight_bits=32`, one full 1B checkpoint is estimated to
require about 15 GiB, excluding model caches and data. Reserve additional space
for the next checkpoint while the previous one remains on disk.
`checkpoint.max_recent_checkpoints=1` limits completed checkpoint history;
checkpoints referenced by pointers such as `LATEST` or `LOWEST_VAL` can also remain.
The profiles set `dist_env.timeout_minutes=30` to accommodate checkpoint writes
that finish at different times across ranks.

Allow host memory for checkpoint saving as well as GPU memory for training.
The default PyTorch 2.10 writer can retain about 9 GiB of this optimizer's
tensor data across the training ranks, plus allocator overhead and the rest of
the workload. Check available host memory and monitor the first checkpoint save.
On systems with unified memory, GPU allocations and checkpoint staging share
the same memory pool. Reserve capacity for both, plus runtime overhead.

Before loading weights, training reports available disk space and host RAM,
checkpoint size, and estimated space needed through the next save. For the
pinned model, it stops if the destination cannot hold even one model payload.
Larger checkpoint and memory estimates are advisory and exclude caches, data,
and concurrent jobs. A dry run with `-d` only previews configuration; it does not
perform these resource checks.

## Quick Start

Place text files or images in [a source directory](../embed/multimodal.md#1-prepare-your-directory).
Choose a fresh output directory and preview the four stages locally. Omitting
`-c` selects `nemotron-3.5`. Pass `-c nemotron-3.5` to pin the profile in a script.

```bash
export RERANK_RUN=./output/rerank/first-run
uv run nemotron rerank run -d \
  artifact_root="$RERANK_RUN" sdg.source_directory.path=./documents
```

Expect `sdg → prep → finetune → eval`. For paired documents or custom source
records, replace the directory argument with `sdg.sources_file=./sources.jsonl`.
Preparation and evaluation require local execution. The CLI checks the whole
range before launching any stage, including when you preview with `--run` or
`--batch`.

Configure `NVIDIA_API_KEY` in your environment and check that the
[SDG endpoints](../embed/sdg-reference.md) are approved for your data.
After checking [resource requirements](#checkpoint-resources), start the run.

```bash
uv run nemotron rerank run \
  artifact_root="$RERANK_RUN" sdg.source_directory.path=./documents
```

The pipeline sends the mined training file to fine-tuning and the original
generation manifest and retrieval view to evaluation. Compare the base and
fine-tuned scores in `$RERANK_RUN/stage3_eval/eval_results.json`. To
[serve this checkpoint](#serve-rerank-1b), set `EMBED_RUN="$RERANK_RUN"`
so the served evaluation reads the same manifest. Skip the training steps
below if you completed the full pipeline.

### Reuse Prepared Inputs

To stop after mining, add `--to prep` to the run command. Resume at fine-tuning
with the paths from that run. Preview the handoff, then remove `-d` to execute.

```bash
uv run nemotron rerank run --from finetune -d \
  artifact_root="$RERANK_RUN" \
  finetune.train_data_path="$RERANK_RUN/stage1_prep/train_mined.automodel_unrolled.json" \
  eval.sdg_input_path="$RERANK_RUN/stage0_sdg/generation_result.json" \
  eval.retrieval_view=mixed
```

The following sections show how to use data prepared by a separate embedding
run, customize the model, and evaluate and deploy individual checkpoints.

## 1. Prepare Training Data

Provide an AutoModel training JSON with a corpus reference, one positive per
unrolled query row, and at least three negatives. To reuse data from
an embedding run, follow the
[multimodal embedding walkthrough](../embed/multimodal.md)
through Stage 1. By default, `embed prep -c nemotron-3.5` mines hard negatives
with base Embed 8B. The reranker learns to score the resulting query–document
pairs. Keep the complete prepared corpus with the training JSON so its
relative corpus references resolve.

For a learning-rate sweep, [mine once](../embed/multimodal.md#3-generate-and-prepare-training-data)
and pass the same `train_data_path` to each run. You can choose the miner
and the Stage 3 retriever independently.

## 2. Fine-Tune the Reranker

Start the default 1B run in a fresh reranker `artifact_root`, separate from
the prepared embedding data. Use a different root for each model size and
learning rate to avoid resuming another run's checkpoint. Pass the same root
to training, evaluation, and deployment for a given run. Supply input data
paths separately.

For a prepared run at `./output/embed/multimodal-first-run`, inspect the
configuration before training:

```bash
export EMBED_RUN=./output/embed/multimodal-first-run
export RERANK_RUN=./output/rerank/multimodal-first-run

uv run nemotron rerank finetune -c nemotron-3.5 -d \
  artifact_root="$RERANK_RUN" \
  train_data_path="$EMBED_RUN/stage1_data_prep/train_mined.automodel_unrolled.json"
```

Confirm the input and output paths, then start training and check the final
checkpoint:

```bash
uv run nemotron rerank finetune -c nemotron-3.5 \
  artifact_root="$RERANK_RUN" \
  train_data_path="$EMBED_RUN/stage1_data_prep/train_mined.automodel_unrolled.json"
test -f "$RERANK_RUN/stage2_finetune/checkpoints/LATEST/model/consolidated/config.json"
```

The default artifact root is `./output/rerank/nemotron-3.5`. Explicit
`checkpoint_dir`, `finetuned_model_path`, `output_dir`, and `model_dir` overrides
take priority over paths derived from `artifact_root`.

The profile pins the model revision and uses a multimodal processor,
bidirectional attention, average pooling, and model score temperature `0.05`.
It preserves the released scoring head and uses native NeMo Automodel
cross-encoder training. The processor uses a 4,096-token limit and a 1,120-pixel
image longest edge. Keep the configured scaled dot product attention (`sdpa`)
backend for image inputs. The `0.05` temperature scales logits during training.
Consolidated checkpoints export the learned head without temperature scaling,
so local evaluation and vLLM return raw relevance logits.

Checkpoints include a consolidated model under `LATEST/model/consolidated`.
A completed training run establishes checkpoint creation. Evaluate the trained
reranker with representative, independently labeled query–document pairs before
using it in a retrieval application.

### Choose a Learning Rate and Model Size

The 1B profile uses `learning_rate=5e-6`, one epoch, a global batch of 8,
a local batch of 1, 100 warmup steps, and linear decay. Each training row
contains one positive and three negatives. The default `optimizer_backend=auto`
selects FusedAdam when Transformer Engine is available. To use FlashAdamW
consistently across runs, set `optimizer_backend=flash_adamw`.

### Fine-Tune Rerank 8B

For a new 8B run, start with `learning_rate=5e-7`. Change the model ID and
revision together. Checkpoints can change, so use the
[latest Rerank 8B revision](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16/commits/main).
A revision such as `a83e1ff1cc02745110586d723807b0ee0e09c422` is only an
example. Resolve the current commit once and save it with your run settings
for evaluation, base-model serving, and any later resume.

```bash
export RERANK_8B_MODEL=nvidia/Nemotron-3.5-Rerank-8B-BF16
export RERANK_8B_RUN=./output/rerank/8b-lr5e-7
RERANK_8B_REVISION=$(uv run python -c '
import os
from huggingface_hub import model_info
print(model_info(os.environ["RERANK_8B_MODEL"], revision="main").sha)
')
echo "${RERANK_8B_REVISION:?Check the revision lookup before continuing}"

uv run nemotron rerank finetune -c nemotron-3.5 -d \
  artifact_root="$RERANK_8B_RUN" \
  train_data_path="$EMBED_RUN/stage1_data_prep/train_mined.automodel_unrolled.json" \
  base_model="$RERANK_8B_MODEL" model_revision="$RERANK_8B_REVISION" \
  learning_rate=5e-7
```

Check the preview and remove `-d` to train. Budget about 80 GiB per full
8B checkpoint with FlashAdamW and 32-bit master weights.

## 3. Evaluate Both Checkpoints

Compare the default 1B base and fine-tuned checkpoints on a fixed evaluation
set. Select the same retrieval view used for training.

```bash
uv run nemotron rerank eval -c nemotron-3.5 \
  artifact_root="$RERANK_RUN" \
  sdg_input_path="$EMBED_RUN/stage0_sdg/generation_result.json" \
  retrieval_view=mixed
```

Evaluation resolves the selected bundle's BEIR directory and image root. It
retrieves candidates with Nemotron 3.5 Embed, then scores them with each reranker.
The `$RERANK_RUN/stage3_eval` directory contains `eval_results.json`,
`first_stage_results.json`, `base_rankings.json`, and `finetuned_rankings.json`.
Higher reranker scores indicate greater predicted relevance.

For independently labeled evaluation data, omit `sdg_input_path` and
`retrieval_view`. Set `eval_data_path` to a BEIR directory containing
`corpus.jsonl`, `queries.jsonl`, and `qrels/test.tsv`. Set `image_root` to the root
for relative `image_path` values in the corpus. Synthetic holdout metrics describe
the generated query task; use independent labels for broader quality claims.

### Select Evaluation Candidates

Stage 3 retrieves the top 50 documents per query and reports metrics at
1, 5, 10, and 50. With `retrieval_model=auto`, the base and fine-tuned
checkpoints share the same candidates for a given reranker size.

| Reranker | Default evaluation retriever | Candidates per query |
| --- | --- | ---: |
| Rerank 1B | Base Embed 1B | 50 |
| Rerank 8B | Base Embed 8B | 50 |

For local evaluation, `base_model` selects the size, including when evaluating
only a fine-tuned checkpoint. For vLLM-only evaluation, `vllm_model` selects
the size. For the optional 8B run, evaluate with the model ID and revision
used for training. This saves the candidates for the 8B serving example.

```bash
uv run nemotron rerank eval -c nemotron-3.5 \
  artifact_root="$RERANK_8B_RUN" \
  base_model="$RERANK_8B_MODEL" model_revision="$RERANK_8B_REVISION" \
  sdg_input_path="$EMBED_RUN/stage0_sdg/generation_result.json" \
  retrieval_view=mixed
```

Set `retrieval_model` explicitly for a custom reranker ID, a local base model
path, or a different pairing. For example, add
`retrieval_model=nvidia/Nemotron-3.5-Embed-8B-BF16` to the 1B command to
retrieve with Embed 8B. Stage 1 still mines with base Embed 8B by default
for both sizes. If you change `top_k`, keep every value in `k_values` at
or below that depth.

### Compare Learning Rates on Fixed Candidates

Use a fresh `artifact_root` for each learning rate. After the first evaluation,
pass `first_stage_results_path="$RERANK_RUN/stage3_eval/first_stage_results.json"`
from that run to each subsequent evaluation. This skips retrieval and uses the
saved candidates even if the reranker size changes. Keep the query set, retrieval
view, `top_k`, and `k_values` fixed. Compare held-out NDCG@10 and Recall@5 across runs.

## 4. Deploy and Check Served Scores

After local evaluation finishes, start the server with Docker. Select an available
host GPU with `gpus`. The examples use device `0`. `CUDA_VISIBLE_DEVICES` in your
shell does not select the container's GPU.

### Serve Rerank 1B

```bash
uv run nemotron rerank deploy -c nemotron-3.5 \
  artifact_root="$RERANK_RUN" \
  gpus='device=0' detach=true
curl --fail http://localhost:8000/health
```

Reuse the saved candidates to evaluate the served model on exactly the same
query–document pairs:

```bash
uv run nemotron rerank eval -c nemotron-3.5 \
  artifact_root="$RERANK_RUN" \
  sdg_input_path="$EMBED_RUN/stage0_sdg/generation_result.json" \
  retrieval_view=mixed \
  first_stage_results_path="$RERANK_RUN/stage3_eval/first_stage_results.json" \
  eval_base=false eval_finetuned=false eval_vllm=true \
  vllm_url=http://localhost:8000 \
  output_dir="$RERANK_RUN/stage3_eval_served"
```

The endpoint evaluation uses `/classify` with structured text and image messages
and requests raw logits. Compare `stage3_eval_served/eval_results.json` and
`stage3_eval_served/vllm_rankings.json` under `$RERANK_RUN` with the local evaluation
outputs. Keep the candidate depth, token limits, and image settings fixed. The profiles use a
4,096-token limit; shorten longer inputs before comparing local and served scores.

Stop the example server when you finish:

```bash
docker stop nemotron-3.5-rerank
docker rm nemotron-3.5-rerank
```

### Serve Rerank 8B

After [fine-tuning Rerank 8B](#fine-tune-rerank-8b) and running local 8B
evaluation, make sure GPU 0 and port 8000 are free. The 8B artifact root
selects the consolidated checkpoint. Set `vllm_model` to the name clients
will request. The local checkpoint supplies the weights and processor.

```bash
uv run nemotron rerank deploy -c nemotron-3.5 \
  artifact_root="$RERANK_8B_RUN" vllm_model="$RERANK_8B_MODEL" \
  container_name=nemotron-3.5-rerank-8b gpus='device=0' detach=true
curl --fail http://localhost:8000/health
```

Reuse the 8B run's candidates and compare `stage3_eval_served/vllm_rankings.json`
with `stage3_eval/finetuned_rankings.json` under `$RERANK_8B_RUN`.

```bash
uv run nemotron rerank eval -c nemotron-3.5 \
  artifact_root="$RERANK_8B_RUN" \
  sdg_input_path="$EMBED_RUN/stage0_sdg/generation_result.json" \
  retrieval_view=mixed \
  first_stage_results_path="$RERANK_8B_RUN/stage3_eval/first_stage_results.json" \
  eval_base=false eval_finetuned=false eval_vllm=true \
  vllm_model="$RERANK_8B_MODEL" vllm_url=http://localhost:8000 \
  output_dir="$RERANK_8B_RUN/stage3_eval_served"

docker stop nemotron-3.5-rerank-8b
docker rm nemotron-3.5-rerank-8b
```

To serve the public **base** 8B model, set `model_dir=null` and pass the
same Hub revision used for local evaluation. Stop the previous server first.

```bash
uv run nemotron rerank deploy -c nemotron-3.5 \
  model_dir=null vllm_model="$RERANK_8B_MODEL" \
  model_revision="$RERANK_8B_REVISION" \
  container_name=nemotron-3.5-rerank-8b-base gpus='device=0' detach=true
curl --fail http://localhost:8000/health
```

For the base comparison, run the endpoint evaluation above with
`output_dir="$RERANK_8B_RUN/stage3_eval_served_base"` and compare against
`stage3_eval/base_rankings.json`. Stop and remove `nemotron-3.5-rerank-8b-base`
when finished.
