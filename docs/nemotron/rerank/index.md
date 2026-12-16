# Nemotron Reranking Fine-Tuning

Adapt a reranker to order the documents returned by a first-stage retriever.
Use this workflow when relevant documents reach the candidate set but rank
below less relevant results. If candidate recall is low, start with
[Nemotron Embedding Fine-Tuning](../embed/index.md).

## Choose Your Workflow

The two profiles use different data preparation and deployment paths:

| Model | Profile | Input | Start Here |
| --- | --- | --- | --- |
| Nemotron 3.5 Rerank 1B (default) or [8B](multimodal.md#fine-tune-rerank-8b) | `nemotron-3.5` | Text-only, image-only, or paired documents prepared by the embedding recipe | [Nemotron 3.5 workflow](multimodal.md) |
| Llama Nemotron Rerank 1B v2 | `llama` | Text | [Fine-tune rerankers on text data](text.md) |

Omitting `-c` selects `nemotron-3.5`. Prepare data with the embedding workflow,
then preview training and evaluation with `nemotron rerank run -d`. Pass the
prepared data paths and use a separate reranker `artifact_root`. Run
`nemotron rerank deploy` separately to serve the checkpoint through vLLM.
Nemotron 3.5 has no export stage.

The Llama workflow (`-c llama`) includes text generation, preparation, training,
evaluation, ONNX/TensorRT export, and NIM deployment.

## Plan and Verify a Run

For the text QA workflow, start with the [quick start](text.md#quick-start),
then inspect [evaluation metrics](text.md#evaluation-metrics) and
[served-model accuracy](text.md#verify-nim-accuracy).

For the Nemotron 3.5 workflow, use these task guides:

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

```{toctree}
:hidden:

Multimodal Workflow <multimodal>
Text Data Workflow <text>
```
