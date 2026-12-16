# Nemotron 3.5 Decision cookbooks

Nemotron 3.5 Decision is an 8B model that makes structured decisions. You send it a state (text or JSON) and one or
more questions, each with the options to choose from. For each question it returns its choice and a probability for
every option, in one forward pass and without generating text.

A question can be a choice among up to 256 options, a yes/no question, or a score on a rubric. One request can ask up
to 512 questions, and each read can take up to 128K tokens.

It comes as [BF16][bf16] for NVIDIA Ampere GPUs and newer, and as [NVFP4][nvfp4] for NVIDIA Blackwell GPUs. See the [model card][bf16] for more details.

| Cookbook | What it shows |
|---|---|
| [Tool selection](tool-selection/README.md) | Pick the five tools that fit a request out of 200, then let Nemotron 3.5 Lightning suggest the call. |
| [Routing](routing/README.md) | Let Decision pick which model answers each request: Lightning, or Super with thinking off or on. |
| [Control thinking length](stop-overthinking/README.md) | Let Nemotron 3.5 Decision choose when Nemotron 3.5 Super stops thinking and answers, as NeMo Helix middleware, measured with NeMo Gym on GPQA-Diamond. |

[bf16]: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16
[nvfp4]: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4
