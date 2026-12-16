# Fine-Tune Rerankers on Text Data

<a id="reranking-model-fine-tuning-recipe"></a>
<a id="fine-tune-text-rerankers"></a>

Fine-tune a reranker on your domain's text data. The command examples in this
guide use the Llama Nemotron profile (`-c llama`). For all supplied profiles,
refer to [Nemotron Reranking Fine-Tuning](index.md).

| Model | Profile | Recipe Scope |
| --- | --- | --- |
| Llama Nemotron Rerank 1B v2 | `llama` | Text data generation, preparation, training, evaluation, export, and NIM deployment |
| Nemotron 3.5 Rerank 8B BF16 | `nemotron-3.5` | [Training, evaluation, and vLLM deployment for text, images, or paired documents](multimodal.md) |

For a first run, [check the prerequisites](#prerequisites),
[install the CLI](#installation), and [prepare your corpus](#preparing-your-corpus).
Then follow the [quick start](#quick-start).

## Passage and pair limits

Llama Rerank shares [text preparation](../embed/text.md#sequence-length)
with Llama Embed. Stage 0 uses the mining embedder to budget 512 tokens per
passage. Training and evaluation allow 1,024 tokens for the formatted pair.
Two 512-token inputs plus the template can exceed that limit. For 1,024-token
passages, raise mining `passage_max_length` and size both `rerank_max_length`
and evaluation `max_length` for the full pair. TensorRT export stays off by
default. When enabled, set `trt_max_seq_len` (default 1,024) for the full
query, passage, template and special tokens. Stage 5 uses that same limit
for the [deployed TensorRT model](#deploy).

## Overview

The six-stage text pipeline fine-tunes NVIDIA's
[Llama Nemotron Rerank 1B v2](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2)
on your domain data and serves it through NIM. A reranker scores the candidate
documents returned by a first-stage retriever. Measure retrieval quality before
and after training to determine whether adaptation improves your task.

Omitting `-c` selects `nemotron-3.5`. Use `-c llama` for every stage in this
guide, including commands that previously omitted `-c`. Update older commands from
`-c default` to `-c llama` and direct file references from `default.yaml` to `llama.yaml`.

<a id="fine-tune-nemotron-35-rerank-8b-on-image-documents"></a>
<a id="fine-tune-nemotron-3-5-rerank-8b-on-image-documents"></a>
<a id="evaluate-and-deploy-the-multimodal-reranker"></a>

For `nemotron-3.5`, follow the [Nemotron 3.5 workflow](multimodal.md), including
[checkpoint evaluation](multimodal.md#3-evaluate-both-checkpoints) and
[served-score comparison](multimodal.md#4-deploy-and-check-served-scores).
Images are optional in that workflow.

### Why Fine-Tune Reranking Models?

In a typical retrieval pipeline, a fast embedding model retrieves a broad set of candidate documents, then a cross-encoder reranker re-scores each query–document pair to improve ranking quality. Fine-tuning the reranker adapts it to:

- Understand domain-specific relevance signals and terminology
- Better discriminate between subtly relevant and irrelevant documents
- Improve precision at the top of the ranked list (nDCG@k) on your specific corpus

### Embedding vs. Reranking

| Aspect | Embedding Model | Reranking Model |
|--------|----------------|-----------------|
| **Architecture** | Bi-encoder (encodes query and document separately) | Cross-encoder (encodes query and document together) |
| **Speed** | Fast (single encoding per document, offline indexable) | Slower (joint encoding per query–document pair) |
| **Accuracy** | Good for broad recall | Higher precision at top ranks |
| **Role** | First-stage retrieval | Second-stage re-ranking |

The two models are complementary — use the embedding model to cast a wide net, then the reranker to sort the catch.

## Training Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           YOUR DOCUMENT CORPUS                              │
│                    (Text files: .txt, .md, etc.)                            │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│           STAGE 0: SYNTHETIC DATA GENERATION (retrieval SDG plugin)          │
│  ┌─────────────────┐    ┌─────────────────┐    ┌──────────────────────────┐ │
│  │ Document Chunks │ →  │  LLM Generation │ →  │ Q&A Pairs + Evaluations  │ │
│  │                 │    │  (NVIDIA API)   │    │                          │ │
│  └─────────────────┘    └─────────────────┘    └──────────────────────────┘ │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 1: TRAINING DATA PREPARATION                       │
│  ┌─────────────────┐    ┌─────────────────┐    ┌──────────────────────────┐ │
│  │ Train/Val/Test  │ →  │  Hard Negative  │ →  │   Multi-hop Unrolling    │ │
│  │     Split       │    │     Mining      │    │                          │ │
│  └─────────────────┘    └─────────────────┘    └──────────────────────────┘ │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│              STAGE 2: MODEL FINE-TUNING (Cross-Encoder, Automodel)          │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │  Classification Loss: Query+Passage → Relevance Score                  ││
│  └─────────────────────────────────────────────────────────────────────────┘│
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                     STAGE 3: EVALUATION (BEIR + Reranking)                  │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │   Dense Retrieval → Re-rank → Measure nDCG@k Improvement               ││
│  └─────────────────────────────────────────────────────────────────────────┘│
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 4: EXPORT (ONNX/TensorRT)                          │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │     Export Model to ONNX and TensorRT for Optimized Inference           ││
│  └─────────────────────────────────────────────────────────────────────────┘│
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        STAGE 5: DEPLOY (NIM)                                │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │     Launch NIM Container with Custom Model for Ranking API              ││
│  └─────────────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────────────┘
```

| Stage | Command | Description | Output |
|-------|---------|-------------|--------|
| Stage 0: SDG | `nemotron rerank sdg` | Validate corpus, generate synthetic Q&A pairs from documents | Q&A pairs with quality scores |
| Stage 1: Data Prep | `nemotron rerank prep` | Convert, mine hard negatives, unroll | Training-ready data |
| Stage 2: Finetune | `nemotron rerank finetune` | Fine-tune cross-encoder reranking model | Model checkpoint |
| Stage 3: Eval | `nemotron rerank eval` | Evaluate reranking improvement over first-stage retrieval | Metrics comparison |
| Stage 4: Export | `nemotron rerank export` | Export to ONNX/TensorRT | Optimized inference models |
| Stage 5: Deploy | `nemotron rerank deploy` | Deploy NIM ranking service | Running inference service |

## Installation

### 1. Install uv Package Manager

Use the [uv](https://docs.astral.sh/uv/) package manager to install the CLI.
Each pipeline stage manages its own isolated environment.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Clone and Install Nemotron

```bash
# Clone the repository
git clone https://github.com/NVIDIA-NeMo/Nemotron.git
cd Nemotron

# Install the CLI; each stage installs its isolated dependencies when launched.
uv sync --python 3.12
```

### 3. Get Your NVIDIA API Key

The SDG stage (Stage 0) uses NVIDIA's hosted LLM APIs for synthetic data generation.

1. Sign up at [build.nvidia.com](https://build.nvidia.com)
2. Create an API key
3. Set the environment variable:

```bash
export NVIDIA_API_KEY=nvapi-your_key_here
```

### 4. Configure Execution Profiles (Optional)

For Docker or Slurm execution, create `env.toml` in the **repository root directory**.

**Minimal configuration (local execution only):**
```toml
[wandb]
project = "my-reranking-project"
entity = "my-username"
```

**Full configuration with Docker and Slurm support:**
See the [Execution Profiles](#execution-profiles) section below.

## Preparing Your Corpus

### Supported Formats

- Any text files, default: .txt, .md, .text, and files with no extension
- Documents should be UTF-8 encoded
- Files are processed recursively from the corpus directory

### Corpus Size Recommendations

| Corpus Size | Documents | Expected Results |
|-------------|-----------|------------------|
| **Minimum** | 50-100 docs (~50K tokens) | Basic domain adaptation |
| **Recommended** | 500+ docs | Good domain coverage |
| **Optimal** | 1000+ docs | Best performance |

### Document Organization

Organize your documents in a directory structure:

```bash
data/corpus/
├── doc1.txt
├── doc2.md
└── subdirectory/
    └── doc3.txt
```

All files matching the `file_extensions` config (default: `.txt,.md,.text,` plus extensionless files) will be processed recursively.

## Prerequisites

### Hardware Requirements

- **GPU**: NVIDIA GPU with at least 80GB VRAM (e.g., A100, H100)
  - Stage 0 uses NVIDIA API (no GPU required)
  - Stages 1-5: Require GPU for model inference and training
- **CPU**: Modern multi-core processor (16+ cores recommended)
- **Memory**: 128GB+ RAM recommended
- **Storage**: ~50GB free disk space for outputs, models, and containers

### Software Requirements

- **Python**: 3.12 or later
- **uv**: Package manager (refer to [Installation](#installation))
- **NVIDIA API Key**: Required for synthetic data generation
- **NGC API Key**: Required for authenticated NIM deployment
- **NVIDIA GPU Drivers**: Latest drivers for your GPU
- **Docker** (optional): For containerized execution or NIM deployment
- **Slurm** (optional): For cluster execution

<a id="expected-runtime--resources"></a>
<a id="expected-runtime-resources"></a>

### Expected Runtime and Resources

| Stage | GPU VRAM | CPU | Notes |
|-------|----------|-----|-------|
| Stage 0 (SDG) | N/A | 8+ cores | Uses API (no local GPU); runtime varies by dataset size |
| Stage 1 (Data Prep) | 40GB | 16+ cores | Hard negative mining on GPU; runtime varies by dataset size |
| Stage 2 (Finetune) | 80GB | 16+ cores | Runtime varies by dataset size and epochs |
| Stage 3 (Eval) | 40GB | 8+ cores | Dense retrieval + reranking; runtime varies by dataset size |
| Stage 4 (Export) | 40GB | 8+ cores | TensorRT export requires NGC container |
| Stage 5 (Deploy) | 40GB | 4+ cores | NIM container initialization |

### LLM API Usage (Stage 0)

Stage 0 uses LLM APIs for synthetic data generation. By default, it uses NVIDIA's hosted LLMs:

- **Default provider**: NVIDIA API (free tier available at [build.nvidia.com](https://build.nvidia.com))
- **Default model**: `nvidia/nemotron-3-nano-30b-a3b` (fast, reliable for structured generation)
- **Usage**: ~4 API calls per document (artifact extraction, QA generation, dedup, quality eval)
- **Cost**: Free tier has rate limits; contact NVIDIA for production usage

## Quick Start

### Local Execution

```bash
# Set environment (important for CUDA compatibility)
export LD_LIBRARY_PATH=""
export NVIDIA_API_KEY=nvapi-your_key_here
export NGC_API_KEY=ngc-your_key_here

# Stage 0: Generate synthetic Q&A pairs from your documents
nemotron rerank sdg -c llama corpus_dir=/path/to/your/docs

# Stage 1: Prepare training data (convert, mine hard negatives, unroll)
nemotron rerank prep -c llama

# Stage 2: Fine-tune the cross-encoder reranking model
nemotron rerank finetune -c llama

# Stage 3: Evaluate base vs fine-tuned reranker
nemotron rerank eval -c llama

# Stage 4: Export to ONNX/TensorRT for NIM deployment
nemotron rerank export -c llama

# Optional Stage 5: Deploy NeMo Retriever Reranking NIM with the Stage 4 ONNX export.
# Deploy mounts ./output/rerank/stage4_export/onnx by default; set model_dir to
# the tensorrt directory if you exported a TensorRT engine.
nemotron rerank deploy -c llama detach=true

# Optional: Verify NIM accuracy matches checkpoint
nemotron rerank eval -c llama eval_nim=true eval_base=false
```

### Preview Commands (Dry Run)

```bash
# See what would be executed without running
nemotron rerank finetune -c llama --dry-run
```

## Pipeline Flexibility

Stages are designed to run sequentially, but you can start from any stage if you have the required inputs:

| Start From | Requirement | Use Case |
|------------|-------------|----------|
| **Stage 0** | Document corpus | Full pipeline from scratch |
| **Stage 1** | Q&A pairs (JSON) | Skip SDG if you have labeled data or use [NVIDIA's pre-generated dataset](#using-nvidias-pre-generated-dataset) |
| **Stage 2** | Training data (Automodel format) | Skip data prep if data is ready |
| **Stage 3** | Model checkpoint | Evaluate existing checkpoint |
| **Stage 4** | Model checkpoint | Export existing model |
| **Stage 5** | Reranking NIM image; ONNX or TensorRT export directory | Deploy the ranking API |

See individual stage configs for input format requirements.

### Using NVIDIA's Pre-Generated Dataset

NVIDIA provides a ready-to-use synthetic retrieval dataset on Hugging Face: [Retrieval-Synthetic-NVDocs-v1](https://huggingface.co/datasets/nvidia/Retrieval-Synthetic-NVDocs-v1). This dataset was generated from NVIDIA's publicly available content using the same SDG pipeline (Stage 0) in this recipe, and contains ~15K documents with 105K+ question-answer pairs across multiple reasoning types.

If you want to fine-tune a reranking model on NVIDIA-related content, you can **skip Stage 0 entirely** and start directly from Stage 1:

```bash
# Download the pre-generated dataset
python -c "
from datasets import load_dataset
ds = load_dataset('nvidia/Retrieval-Synthetic-NVDocs-v1', split='train')
ds.to_json('./output/rerank/stage0_sdg/nv_docs_sdg.jsonl')
"

# Start from Stage 1 (data preparation) using the downloaded data
nemotron rerank prep -c llama sdg_input_path=./output/rerank/stage0_sdg/nv_docs_sdg.jsonl

# Continue with the rest of the pipeline
nemotron rerank finetune -c llama
nemotron rerank eval -c llama
```

After each successful non-preview run, Stage 0 writes `generation_result.json`
next to the exported JSONL file. This manifest identifies the exact output from
the run, including a timestamped file from a repeated `resume=never` invocation.
By default, Stage 1 resolves the manifest before preparing the data. To select
another input, set `sdg_input_path` to a data file or an existing SDG output
directory.

## Execution Modes

The rerank recipe supports multiple execution modes for flexibility between local development and production cluster runs.

### Local Execution (Default)

Run directly on your local machine with GPU:

```bash
nemotron rerank finetune -c llama
nemotron rerank eval -c llama
```

### Docker Execution

Run inside a Docker container with GPU passthrough using `--run local-docker`:

```bash
# Runs the command inside a Docker container with GPU access
nemotron rerank finetune -c llama --run local-docker

# Stage commands through export can run in Docker; deploy is a local-only Docker wrapper.
nemotron rerank sdg -c llama --run local-docker
nemotron rerank prep -c llama --run local-docker
nemotron rerank eval -c llama --run local-docker
```

> **Note**: Requires `local-docker` profile in `env.toml` (see [Execution Profiles](#execution-profiles) below)

### Slurm Batch Execution

Submit jobs to a Slurm cluster for production workloads:

```bash
# Attached execution (waits for completion, streams logs via SSH)
nemotron rerank finetune -c llama --run my-cluster

# Detached execution (submits job and exits immediately)
nemotron rerank finetune -c llama --batch my-cluster

# Run the SDG through eval pipeline as one sequential cluster experiment
# Requires remote_job_dir in the execution profile so stages share outputs
nemotron rerank run -c llama --batch my-cluster --from sdg --to eval

# Or submit stages individually
nemotron rerank sdg -c llama --batch my-cluster
nemotron rerank prep -c llama --batch my-cluster
nemotron rerank finetune -c llama --batch my-cluster
nemotron rerank eval -c llama --batch my-cluster
```

### Execution Profiles

Execution profiles are defined in `env.toml` in the **repository root directory**.

**Example `env.toml` for local and cluster execution:**

```toml
# Weights & Biases configuration (optional but recommended)
[wandb]
project = "my-reranking-project"
entity = "my-team"

# Local Docker execution profile
[local-docker]
executor = "docker"
container_image = "nvcr.io/nvidia/nemo-automodel:26.04"
runtime = "nvidia"  # Enable GPU passthrough
ipc_mode = "host"
shm_size = "16g"
mounts = [
    "./data:/workspace/data",
    "./output:/workspace/output"
]

# Slurm cluster execution profile
[my-cluster]
executor = "slurm"
account = "my-account"
partition = "interactive"
batch_partition = "batch"
container_image = "nvcr.io/nvidia/nemo-automodel:26.04"
tunnel = "ssh"
host = "cluster.example.com"
user = "username"
remote_job_dir = "/shared/path/to/jobs"
mounts = ["/shared:/shared"]
```

### Runtime Overrides

Override execution settings on the command line:

```bash
# Use more GPUs
nemotron rerank finetune -c llama --run my-cluster run.env.gpus_per_node=4

# Use different partition
nemotron rerank finetune -c llama --batch my-cluster run.env.partition=batch

# Override time limit
nemotron rerank finetune -c llama --batch my-cluster run.env.time=08:00:00
```

### Remote Job Inspection

Use dry runs to inspect commands and generated job configuration before submitting cluster work:

```bash
nemotron rerank finetune -c llama --run my-cluster --dry-run
nemotron rerank eval -c llama --batch my-cluster --dry-run
```

Rerank cluster execution requires a profile with `remote_job_dir` or `env_vars.NEMO_RUN_DIR` for multi-stage `rerank run` pipelines so stage outputs share the same run directory. Local Docker execution does not require `remote_job_dir`; it uses the Docker work directory and declared mounts. `deploy` is local-only, and `--stage` is rejected for rerank commands until staged-file execution is implemented.

## Configuration

Each stage has a `config/` directory with YAML configuration files.

| File | Purpose |
|------|---------|
| `llama.yaml` | Production-ready configuration |

### Key Configuration Options

The default config points at a small pinned sample corpus. For your own corpus, override the Stage 0 paths:

**Stage 0: SDG**
```yaml
corpus_id: my_corpus           # Identifier for your corpus
corpus_dir: ./data/corpus      # Path to your documents
file_extensions: ".txt,.md,.text,"  # File types to process, including extensionless files
output_dir: ./output/rerank/stage0_sdg  # Path to save the generated data
artifact_extraction_model: nvidia/nemotron-3-nano-30b-a3b  # LLM for document artifacts extraction
qa_generation_model: nvidia/nemotron-3-nano-30b-a3b        # LLM for QA generation
quality_judge_model: nvidia/nemotron-3-nano-30b-a3b        # LLM for QA quality evaluation
```

**Stage 1: Data Prep**
```yaml
base_model: nvidia/llama-nemotron-embed-1b-v2  # Embedding model for hard negative mining
quality_threshold: 7.0         # Minimum Q&A quality score (0-10)
hard_negatives_to_mine: 5      # Number of hard negatives per query
query_max_length: 512          # Max query tokens
passage_max_length: 512        # Max passage tokens
train_ratio: 0.8               # Training data split (80%)
val_ratio: 0                   # Validation split (0% — maximizes train/test for small data)
test_ratio: 0.2                # Test split (20%)
```

**Stage 2: Finetune**
```yaml
base_model: nvidia/llama-nemotron-rerank-1b-v2
num_epochs: 3
global_batch_size: 128
learning_rate: 3.0e-6
lr_warmup_steps: 100
lr_decay_style: cosine
weight_decay: 0.01
optimizer_backend: auto           # FusedAdam in the container, FlashAdamW locally without TE
flash_adamw_master_weight_bits: 32 # Effective master-weight precision for FlashAdamW
rerank_max_length: 1024         # Max tokens for concatenated query+passage
prompt_template: "question:{query} \n \n passage:{passage}"
train_n_passages: 5            # 1 positive + 4 hard negatives
num_labels: 1
temperature: 1.0
```

> **Warning — Overfitting risk**: The default `num_epochs: 3` is set for the small example dataset shipped with this recipe, where fewer epochs may not produce a visible training signal. For most real-world datasets, **1–2 epochs is sufficient** and 3 epochs carries a high risk of overfitting. Lower this value when working with your own data (e.g., `nemotron rerank finetune -c llama num_epochs=1`).

**Stage 3: Eval**
```yaml
base_model: nvidia/llama-nemotron-rerank-1b-v2   # Base reranker for comparison
retrieval_model: nvidia/llama-nemotron-embed-1b-v2  # First-stage retriever
k_values: [1, 5, 10, 100]     # K values for nDCG@k, Recall@k
top_k: 100                    # Number of first-stage candidates to re-rank
max_length: 1024               # Max sequence length
eval_base: true                # Evaluate base reranker
eval_finetuned: true           # Evaluate fine-tuned reranker
eval_nim: false                # Evaluate NIM endpoint
```

**Stage 4: Export**
```yaml
model_path: ./output/rerank/stage2_finetune/checkpoints/LATEST/model/consolidated
export_to_trt: false           # Export to TensorRT (requires nemo:25.07+ container)
quant_cfg: null                # Quantization: null, "fp8", "int8_sq"
calibration_query: what information is relevant to this query?
prompt_template: "question:{query} \n \n passage:{passage}"
trt_opt_batch: 16              # Optimal batch size for TRT
trt_opt_seq_len: 256           # Optimal sequence length for TRT
```

**Stage 5: Deploy**
```yaml
nim_image: nvcr.io/nim/nvidia/llama-nemotron-rerank-1b-v2:1.10.0
model_dir: ./output/rerank/stage4_export/onnx  # ONNX or TensorRT export directory
bind_address: 127.0.0.1        # Host interface for the NIM ranking API
host_port: 8000                # Host port for the NIM ranking API
detach: false                  # Run in background
replace_existing: false        # Require explicit opt-in before replacing a running container
keep_failed_container: false   # Remove unhealthy detached containers after timeout
```

### Overriding Configuration

Override config values on the command line:

```bash
# Override training epochs
nemotron rerank finetune -c llama num_epochs=5

# Override learning rate
nemotron rerank finetune -c llama learning_rate=1e-5

# Override multiple values
nemotron rerank finetune -c llama num_epochs=2 learning_rate=1e-5

# Force specific attention implementation
nemotron rerank finetune -c llama attn_implementation=flash_attention_2
```

## CLI Commands

### Workspace Info

```bash
# Display workflow overview
nemotron rerank info
```

### Data

```bash
# Generate synthetic Q&A pairs from documents
nemotron rerank sdg -c llama corpus_dir=/path/to/docs

# Prepare training data (convert, mine, unroll)
nemotron rerank prep -c llama sdg_input_path=/path/to/generated.jsonl
```

### Training

```bash
# Fine-tune the cross-encoder reranking model
nemotron rerank finetune -c llama train_data_path=/path/to/data
```

### Evaluation

```bash
# Evaluate base and fine-tuned rerankers
nemotron rerank eval -c llama finetuned_model_path=/path/to/checkpoint
```

### Export

```bash
# Export model to ONNX
nemotron rerank export -c llama model_path=/path/to/checkpoint

# Export to ONNX only (skip TensorRT)
nemotron rerank export -c llama export_to_trt=false

# Export a TensorRT engine for formatted pairs of up to 1,024 tokens
nemotron rerank export -c llama export_to_trt=true trt_max_seq_len=1024

# Export with FP8 quantization
nemotron rerank export -c llama quant_cfg=fp8
```

### Deploy

For TensorRT, keep `model.plan`, `tokenizer/` and `nim_profile.json` together.
Stage 5 checks their consistency and points the pinned Retriever NIM at the
tokenizer saved by Stage 4. Re-export older standalone plans or rebuild to
change the length limit. The ranking endpoint rejects overlength pairs with
`truncate=NONE`. Use `truncate=END` to allow truncation.

```bash
# Deploy the Stage 4 ONNX export in background (detached mode)
nemotron rerank deploy -c llama detach=true

# Deploy a TensorRT export instead
nemotron rerank deploy -c llama model_dir=./output/rerank/stage4_export/tensorrt

# Serve the image default model instead of a fine-tuned export
nemotron rerank deploy -c llama model_dir=null

# Replace a recipe-owned container with the same name
nemotron rerank deploy -c llama detach=true replace_existing=true

# Stop the NIM container
docker stop nemotron-rerank-nim
```

### Verify NIM Accuracy

```bash
# Evaluate NIM endpoint against fine-tuned checkpoint
nemotron rerank eval -c llama eval_nim=true eval_base=false

# The output will show if NIM metrics match the checkpoint
# ok       indicates metrics match within tolerance (0.03 for @1, 0.01 for @5+)
# MISMATCH indicates potential accuracy loss beyond ONNX/TensorRT conversion noise
```

### Test the Deployed Service

```bash
curl -X POST http://localhost:8000/v1/ranking \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nvidia/llama-nemotron-rerank-1b-v2",
    "query": {"text": "what is AI?"},
    "passages": [
      {"text": "AI is artificial intelligence"},
      {"text": "The weather is sunny today"}
    ],
    "truncate": "END"
  }'
```

## Output Structure

After running the full pipeline:

```
output/rerank/
├── stage0_sdg/                    # Synthetic Q&A pairs
│   ├── generation_result.json     # Latest successful Stage 0 output manifest
│   ├── *.jsonl                    # Generated datasets (timestamped when needed)
│   └── artifacts/                 # Data Designer checkpoints and provenance
├── stage1_prep/                   # Training-ready data
│   ├── train.json                 # Original training data
│   ├── train_mined.automodel.json # With hard negatives
│   ├── train_mined.automodel_unrolled.json  # Final training file
│   ├── corpus/                    # Document corpus
│   └── eval_beir/                 # BEIR-format evaluation data
├── stage2_finetune/               # Model checkpoints
│   └── checkpoints/
│       └── LATEST/model/consolidated/  # Final model
├── stage3_eval/                   # Evaluation results
│   └── eval_results.json
└── stage4_export/                 # Exported models
    ├── onnx/                      # ONNX model files mounted by deploy by default
    │   └── model.onnx
    └── tensorrt/                  # TensorRT engine (if enabled)
        └── model.plan
```

## Evaluation Metrics

The evaluation stage measures reranking quality using a two-stage approach: first-stage dense retrieval followed by cross-encoder re-ranking. This mirrors how rerankers are used in production.

| Metric | Description | Range |
|--------|-------------|-------|
| **nDCG@k** | Normalized Discounted Cumulative Gain (ranking quality) | 0.0-1.0 |
| **Recall@k** | Fraction of relevant documents in top-k results | 0.0-1.0 |
| **Precision@k** | Fraction of retrieved documents that are relevant | 0.0-1.0 |
| **MAP@k** | Mean Average Precision | 0.0-1.0 |

Higher scores indicate better re-ranking performance. The key metric to watch is **nDCG@10**, which captures how well the reranker promotes relevant documents to the top of the list.


## Key Components

| Component | Purpose | Repository |
|-----------|---------|------------|
| Data Designer retrieval SDG plugin | Generate synthetic question-and-answer pairs and convert them to training data | [Plugin source](https://github.com/NVIDIA-NeMo/DataDesignerPlugins/tree/main/plugins/data-designer-retrieval-sdg) |
| Automodel | Cross-encoder model training framework | [GitHub](https://github.com/NVIDIA-NeMo/Automodel) |
| BEIR | Evaluation framework for information retrieval | [GitHub](https://github.com/beir-cellar/beir) |
| NeMo Export-Deploy | ONNX/TensorRT export for optimized inference | [GitHub](https://github.com/NVIDIA-NeMo/Export-Deploy) |
| NVIDIA NIM | Production inference microservice with ranking API | [Developer Site](https://developer.nvidia.com/nim) |

## Base Model

| Property | Value |
|----------|-------|
| Model | nvidia/llama-nemotron-rerank-1b-v2 |
| Parameters | ~1B |
| Architecture | Cross-encoder (sequence classification) |
| Max Sequence Length | 1,024 (formatted query and passage) |
| Pooling | Average |
| HuggingFace | [Model Card](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2) |

## Further Reading

- [NeMo Data Designer Documentation](https://github.com/NVIDIA-NeMo/DataDesigner) - Synthetic data generation framework
- [Automodel Documentation](https://github.com/NVIDIA-NeMo/Automodel) - Model training framework
- [BEIR Benchmark](https://github.com/beir-cellar/beir) - Information retrieval evaluation
- [NVIDIA NIM Documentation](https://developer.nvidia.com/nim) - Production inference microservices
- [Llama-Nemotron-Rerank-1B-v2 Model Card](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2) - Base model details
- [Retrieval-Synthetic-NVDocs-v1 Dataset](https://huggingface.co/datasets/nvidia/Retrieval-Synthetic-NVDocs-v1) - Pre-generated synthetic retrieval dataset

## Support

For issues, questions, or contributions:
- **Issues**: [GitHub Issues](https://github.com/NVIDIA-NeMo/Nemotron/issues)
- **Discussions**: [GitHub Discussions](https://github.com/NVIDIA-NeMo/Nemotron/discussions)
- **Documentation**: [Nemotron Documentation](https://docs.nvidia.com/nemotron/latest/)
