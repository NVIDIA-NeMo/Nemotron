# Tool selection with Nemotron 3.5 Decision

Give your agent only the tools it needs: **NVIDIA Nemotron 3.5 Decision** picks the five tools that best fit a request
out of 200, and **NVIDIA Nemotron 3.5 Lightning** suggests the call using only those five.

## What's inside

- **[tool_selection.ipynb](tool_selection.ipynb)**: give your agent only the tools it needs. Decision scores all 200
  example tools for a request and keeps the five best; NVIDIA Nemotron 3.5 Lightning gets only those five and
  suggests the tool call.
- **[tools.json](tools.json)**: the 200 example tool definitions used by the notebook, in the OpenAI function-calling
  format, covering calendar, email, finance, travel and other everyday company services.

## What you need

- Jupyter with a Python 3 kernel.
- Both models running, in one of two ways (the notebook covers both):
  - **Already deployed:** fill in each server's address, model name and, if needed, API key.
  - **Start them yourself:** an NVIDIA GPU (or two) and Docker with GPU support. The notebook starts each model with
    the vLLM command from its model card.

## Models

| Model | Versions |
|---|---|
| NVIDIA Nemotron 3.5 Decision 8B | [BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16), [NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4) (Blackwell GPUs) |
| NVIDIA Nemotron 3.5 Lightning 30B-A3B | [NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4), [BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) |

