# Route requests with Nemotron 3.5 Decision

Pick which model answers each request: **NVIDIA Nemotron 3.5 Decision** reads the request and picks between
**NVIDIA Nemotron 3.5 Lightning**, **NVIDIA Nemotron 3.5 Super** with thinking off, and Super with thinking on.

## What's inside

- **[routing.ipynb](routing.ipynb)**: describes the three routes, routes one request end to end, then shows which route
  each of the requests gets.
- **[requests.json](requests.json)**: 15 example requests, from small talk to math and debugging.

## What you need

- Jupyter with a Python 3 kernel.
- Lightning, Super and Decision, already running on servers you can reach. Their model cards show how to serve them.

## Models

| Model | Version |
|---|---|
| NVIDIA Nemotron 3.5 Decision 8B | [BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) |
| NVIDIA Nemotron 3.5 Lightning 30B-A3B | [BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) |
| NVIDIA Nemotron 3.5 Super VL 120B-A12B | [BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) |
