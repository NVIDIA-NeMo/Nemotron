# Nemotron Reranking Fine-Tuning

Adapt a reranker to order the documents returned by a first-stage retriever.
Use this workflow when relevant documents reach the candidate set but rank
below less relevant results. If candidate recall is low, start with
[Nemotron Embedding Fine-Tuning](../embed/index.md).

## Quick Start

Start with **Nemotron 3.5 Rerank 1B**, the default for text, images, and paired
documents. After [setup](multimodal.md#prerequisites), preview the local
pipeline with a directory of documents.

```bash
uv run nemotron rerank run -d sdg.source_directory.path=./documents
```

The preview shows synthetic data generation (SDG), preparation, fine-tuning,
and evaluation. Follow the [Nemotron 3.5 walkthrough](multimodal.md#quick-start)
to run the pipeline and check the results. If you already have prepared inputs,
[begin with fine-tuning](multimodal.md#reuse-prepared-inputs).

## Choose Your Workflow

| Model | Profile | Input | Start Here |
| --- | --- | --- | --- |
| Nemotron 3.5 Rerank 1B (default) or [8B](multimodal.md#fine-tune-rerank-8b) | `nemotron-3.5` | Text, images, or paired documents | [Nemotron 3.5 workflow](multimodal.md) |
| Llama Nemotron Rerank 1B v2 | `llama` | Text | [Legacy Llama workflow](text.md) |

## Plan and Verify a Run

- [Plan checkpoint resources](multimodal.md#checkpoint-resources) before full
  1B fine-tuning.
- [Prepare multimodal data](multimodal.md#1-prepare-training-data), retaining
  the complete source bundle and corpus references.
- [Evaluate base and fine-tuned checkpoints](multimodal.md#3-evaluate-both-checkpoints)
  on a fixed candidate set.
- Deploy [Rerank 1B](multimodal.md#serve-rerank-1b) or [Rerank 8B](multimodal.md#serve-rerank-8b)
  and compare served scores on the saved candidates.
- [Inspect shared data contracts](../embed/data-reference.md) and
  [configure multimodal generation](../embed/sdg-reference.md).

## Legacy Llama Workflow

For existing text QA pipelines that use `sdg.num_pairs` or require ONNX/TensorRT
export and NIM deployment, select `-c llama`. See the [Llama quick start](text.md#legacy-llama-quick-start),
[evaluation metrics](text.md#evaluation-metrics), and [NIM verification](text.md#verify-nim-accuracy).

```{toctree}
:hidden:

Nemotron 3.5 Workflow <multimodal>
Legacy Llama Workflow <text>
```
