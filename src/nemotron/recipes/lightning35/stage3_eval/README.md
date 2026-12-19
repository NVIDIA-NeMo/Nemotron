# Stage 3: Evaluation (NeMo Gym)

Evaluate trained Nemotron 3.5 Lightning models using [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym).

> **Note**: NeMo Evaluator is deprecated for the instruct-model benchmark suite in
> favor of NeMo Gym. Base-model tasks (lm-evaluation-harness short-context suite,
> RULER long context) are not Gym environments and still run via
> nemo-evaluator-launcher.

## Overview

This stage reproduces the Gym-native flow used for the published Lightning
evaluation results (see Gym `nemotron_recipes/lightning-3.5/reproducibility.md`):

1. Serve the HF checkpoint with vLLM in-job, using the Lightning family
   serving settings (`nemotron_v3` reasoning parser, `qwen3_coder` tool
   parser, fp32 Mamba SSM cache, optional MTP speculative decoding).
2. Wait for the OpenAI-compatible endpoint to become healthy.
3. For each configured benchmark, run `gym eval prepare` followed by
   `gym eval run --model-type vllm_model` against the endpoint.
4. Collect each benchmark's `*_aggregate_metrics.json` into `summary.json`.

The config supports `${art:model,path}` to automatically resolve model
artifacts from W&B lineage.

| Component | Description |
|-----------|-------------|
| `eval.py` | Recipe script: vLLM serving + Gym benchmark driver |
| `config/default.yaml` | Serving settings and Gym benchmark suite |

## Quick Start

```bash
# Evaluate the RL stage output (default: run.model=lightning35-rl-model:latest)
uv run nemotron lightning35 eval --run YOUR-CLUSTER

# Evaluate a specific model artifact
uv run nemotron lightning35 eval --run YOUR-CLUSTER run.model=lightning35-rl-model:v2

# Filter specific benchmarks
uv run nemotron lightning35 eval --run YOUR-CLUSTER -t gpqa -t scicode

# Smoke run: 5 rows per benchmark
uv run nemotron lightning35 eval --run YOUR-CLUSTER gym.limit=5

# Preview the compiled config without submitting
uv run nemotron lightning35 eval --dry-run
```

## Evaluate after SFT

To run pretraining, SFT, and Gym evaluation as one sequential Slurm experiment:

```bash
uv run nemotron lightning35 pipe --batch MY-CLUSTER --with-eval -t gpqa -t scicode
```

Set the Slurm profile's `remote_job_dir` to a filesystem shared by the compute
nodes. The pipeline creates a private checkpoint directory below it and mounts
that directory into the SFT and evaluation containers. An explicit directory
name in the SFT recipe is preserved so later stages can resolve its model artifact.
To use a path that your site already mounts into both containers, set
`checkpoint.save=/shared/checkpoints`.
Evaluation reads the iteration recorded
by that run's Megatron checkpoint tracker. It uses the iteration's HF sidecar
when available, or exports that iteration once before starting vLLM. The
temporary export uses the evaluation output filesystem and needs space for one
full copy of the HF model while the evaluation runs. The worker reads the HF reference from
the SFT run config. Mount a local reference at the same path in the evaluation
container. For a pinned Hub reference, cache the config and tokenizer from that
revision on offline workers.

Use `--eval-model /shared/models/my-hf-checkpoint` to evaluate an existing
full HF checkpoint after SFT. The `eval.` prefix applies an override only to
evaluation, including `eval.gym.limit=5` for a smoke test and
`eval.run.env.container_image=/shared/images/lightning-gym.sqsh` for a prepared
cluster image. The evaluation image needs vLLM, NeMo Gym, and Megatron-Bridge's
`AutoBridge.from_auto_config` for conversion from a native SFT checkpoint.
Add `--dry-run` to inspect the three configurations.

## Benchmark suite

The published Lightning instruct evaluation uses the Gym-native reference
suite: GPQA Diamond, HLE, AA-LCR, AA-Omniscience, SciCode, BrowseComp, Tau3,
CritPt, GDPval, and PinchBench.

`config/default.yaml` enables `gpqa` by default (the only turnkey
benchmark; needs `HF_TOKEN` for the gated dataset). SciCode additionally
needs its ~1GB `test_data.h5`; the remaining benchmarks require judge
models or external API keys — add them to `gym.benchmarks` (with
per-benchmark `overrides`) once those assets are configured. The
reference-standard `++` overrides from Gym's published scripts are applied
to every run via `gym.common_overrides`.

## Outputs

Results land under `gym.output_dir` (default
`/nemo_run/lightning35-eval-results`):

```text
<benchmark>.jsonl                     # verified rollouts
<benchmark>_materialized_inputs.jsonl
<benchmark>_aggregate_metrics.json    # per-benchmark scores
vllm_serve.log                        # serving log
summary.json                          # stage-level roll-up
```

## Forking the execution

The vLLM command line, health check, and Gym invocation all live in
`eval.py` (`build_vllm_command`, `wait_for_endpoint`, `run_benchmark`).
Submission logic lives in `src/nemotron/cli/commands/lightning35/eval.py`.
Fork either file to change the behavior.
