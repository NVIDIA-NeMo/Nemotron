# Nemotron Embedding Fine-Tuning

Adapt an embedding model to retrieve relevant documents from your domain.
Choose a model below, prepare its training data, and compare the base and
fine-tuned checkpoints on a fixed evaluation set.

Start here when relevant documents are missing from the candidate set. If
candidate recall is already acceptable but the top results are ordered poorly,
refer to [Nemotron Reranking Fine-Tuning](../rerank/index.md).

## Choose Your Workflow

The profile determines the data format, training environment, and deployment path.

| Model | Profile | Input | Start Here |
| --- | --- | --- | --- |
| Nemotron 3.5 Embed 1B (default) or [8B](multimodal.md#fine-tune-embed-8b) | `nemotron-3.5` | Text-only, image-only, or paired documents | [Nemotron 3.5 workflow](multimodal.md) |
| Nemotron 3 Embed 1B | `nemotron-3` | Text | [Fine-tune embeddings on text data](text.md) |
| Llama Nemotron Embed 1B v2 | `llama` | Text | [Llama profile selection](text.md#choose-a-model-profile) |

Omitting `-c` selects `nemotron-3.5`. Preview SDG through evaluation with
`nemotron embed run -d`. Use `-c nemotron-3` to keep the previous default.

Keep the selected profile and `artifact_root` consistent across stages.
Nemotron 3.5 preparation, training, and checkpoint evaluation run locally.
Its consolidated checkpoint deploys directly through vLLM; it has no Stage 4
export profile. The text guide documents its profiles' execution and export paths.

## Prepare Data and Configure Generation

Use these references when you need to change the walkthrough's inputs or defaults:

- [Data contracts](data-reference.md): directory input, explicit source records,
  retrieval views, portable bundles, and artifact handoffs.
- [Multimodal synthetic data generation](sdg-reference.md): generator and judge
  models, credentials, context planning, and execution limits.

## Evaluate and Use the Result

Complete the base-versus-fine-tuned comparison before serving a checkpoint.
Synthetic holdout labels measure the generated task; independently authored
queries and labels support broader quality claims.

For the text QA workflow, refer to [evaluation metrics](text.md#evaluation-metrics),
[deployment commands](text.md#cli-commands), and [troubleshooting](text.md#troubleshooting).

For the Nemotron 3.5 workflow, use these task guides:

- [Evaluate independent data](multimodal.md#evaluate-independent-data).
- Serve a [1B checkpoint](multimodal.md#serve-embed-1b) or [8B checkpoint](multimodal.md#serve-embed-8b).
- [Verify the workflow](multimodal.md#run-a-basic-verification) with a small fixture.
- [Troubleshoot a multimodal run](multimodal.md#troubleshoot-a-run).
- [Train a reranker from prepared embedding data](../rerank/multimodal.md).

```{toctree}
:hidden:

Multimodal Workflow <multimodal>
Text Data Workflow <text>
Data Reference <data-reference>
SDG Reference <sdg-reference>
```
