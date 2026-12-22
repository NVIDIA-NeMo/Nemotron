# Nemotron Reranking Recipes

This directory contains the `nemotron rerank` implementation and stage configs.
The [Nemotron Reranking Fine-Tuning guide](../../../../docs/nemotron/rerank/index.md)
is maintained in `docs/` and covers model selection, prerequisites, execution,
evaluation, and deployment.

- [Nemotron 3.5 quick start for text and images](../../../../docs/nemotron/rerank/multimodal.md#quick-start)
- [Legacy Llama workflow](../../../../docs/nemotron/rerank/text.md)
- [Shared data contracts](../../../../docs/nemotron/embed/data-reference.md)

The CLI defaults to `nemotron-3.5`. Use `-c llama` for the legacy workflow. Keep that profile and `artifact_root`
consistent throughout the workflow. Each `stage*/config/` directory contains
its supported profiles; the [CLI implementation](../../cli/commands/rerank/)
defines stage and execution-mode support.
