# Fine-Tune Multimodal Rerankers

Use the `nemotron-3.5` profile with `rerank finetune`, `rerank eval`, and
`rerank deploy` for
[Nemotron 3.5 Rerank 1B BF16](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-1B-BF16).
Prepare data through the embedding workflow described below. Run the rerank
stages explicitly and deploy the consolidated checkpoint directly with vLLM.
Skip Stage 4 export for this model.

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

## 1. Prepare Training Data

Provide an AutoModel training JSON with a corpus reference, one positive per
unrolled query row, and at least three negatives. To generate this input from
a directory of text and image files or explicit source records, follow the
[multimodal embedding walkthrough](../embed/multimodal.md)
through Stage 1. By default, `embed prep -c nemotron-3.5` mines hard negatives
with base Embed 8B. The reranker learns to score the resulting query–document
pairs. Keep the complete prepared corpus with the training JSON so its
relative corpus references resolve.

For a learning-rate sweep, [mine once](../embed/multimodal.md#3-generate-and-prepare-training-data)
and pass the same `train_data_path` to each run. You can choose the miner
and the Stage 3 retriever independently.

## 2. Fine-Tune the Reranker

Select the prepared embedding run and a separate directory for reranker
artifacts. When switching from 8B to 1B, start a fresh `artifact_root` to avoid
resuming an 8B checkpoint. Pass that root to training, evaluation, and
deployment. It selects the checkpoint and evaluation output paths. Supply the
input data paths separately.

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

For [Rerank 8B](https://huggingface.co/nvidia/Nemotron-3.5-Rerank-8B-BF16),
start with `learning_rate=5e-7`. Change the model ID and revision together.
Preview the configuration with a fresh checkpoint directory:

```bash
uv run nemotron rerank finetune -c nemotron-3.5 -d \
  artifact_root=./output/rerank/8b-lr5e-7 \
  train_data_path="$EMBED_RUN/stage1_data_prep/train_mined.automodel_unrolled.json" \
  base_model=nvidia/Nemotron-3.5-Rerank-8B-BF16 \
  model_revision=39aa01525864f736e63f1d5742fc4cf59e754abd \
  learning_rate=5e-7
```

Use the same `artifact_root`, `base_model`, and `model_revision` for local
evaluation. For serving and endpoint evaluation, set
`vllm_model=nvidia/Nemotron-3.5-Rerank-8B-BF16`. Pass the 8B revision when
serving the base model. Budget about 80 GiB per full 8B checkpoint with
FlashAdamW and 32-bit master weights.

## 3. Evaluate Both Checkpoints

Compare the base and fine-tuned checkpoints on a fixed evaluation set. For the
prepared embedding run above, select the same retrieval view used for training:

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
the size. To preview the 8B run above, use the same model ID and revision.

```bash
uv run nemotron rerank eval -c nemotron-3.5 -d \
  artifact_root=./output/rerank/8b-lr5e-7 \
  base_model=nvidia/Nemotron-3.5-Rerank-8B-BF16 \
  model_revision=39aa01525864f736e63f1d5742fc4cf59e754abd \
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
host GPU with `gpus`; the example uses device `0`. `CUDA_VISIBLE_DEVICES` in your
shell does not select the container's GPU.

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
```
