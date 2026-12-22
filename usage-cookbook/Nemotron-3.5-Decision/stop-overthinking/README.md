# Control thinking length with Nemotron 3.5 Decision in NeMo Helix

Reasoning models can keep thinking after their answer has settled. We put **NVIDIA Nemotron 3.5 Decision** in a NeMo
Helix virtual model's inference middleware to decide when to ask **NVIDIA Nemotron 3.5 Super** to answer, then run NeMo
Gym's stock GPQA-Diamond recipe with and without Nemotron 3.5 Decision.

## What is NeMo Helix

[NeMo Helix](https://github.com/NVIDIA-NeMo/nemo-helix) is where you take an agent to production. It puts the NeMo
libraries behind one CLI, Python SDK and web UI, so you can build agents, add guardrails, evaluate them on benchmarks
and tune them from one place. Helix serves your models through one gateway, and you can add your own logic to that
gateway as a plugin. You write it once, and every agent and app that calls the model gets it.

## What is NeMo Gym

[NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) is a library for evaluating and training models and agents in
environments. It comes with popular benchmarks, and the environments you evaluate with can also train a model with RL.
It also has recipes that reproduce Nemotron 3.5 Super's published scores. We run its GPQA-Diamond recipe unchanged for
both runs.

## How this sample works

In this example the plugin is the stop rule. While Nemotron 3.5 Super thinks, the plugin asks Nemotron 3.5 Decision
every few thousand tokens whether the answer has settled. Once it has, the plugin ends the thinking and asks Nemotron 3.5
Super for the answer. We add Nemotron 3.5 Super to Helix twice, once without Nemotron 3.5 Decision and once with it,
and point NeMo Gym at each in turn. Gym runs its stock recipe both times and never knows the plugin is there.

![The plugin's steps for one question, from NeMo Gym through NeMo Helix to the two models and back](how-it-works.png)

## What's inside

- **[stop_overthinking.ipynb](stop_overthinking.ipynb)**: runs the comparison.
- **[nemo-decision-stop/](nemo-decision-stop)**: the `decision-stop` middleware, a small Python package that NeMo Helix
  loads as a plugin. The notebook explains how it's built.
- **[SKILL.md](SKILL.md)**: a runbook for a coding agent that runs the notebook for you.

## What you need

- Linux (or WSL2) with `git`, and Jupyter with a pip-enabled Python 3.12 or newer kernel. The notebook installs NeMo Helix, NeMo Gym and their Pythons with uv.
- Nemotron 3.5 Super and Nemotron 3.5 Decision running, in one of two ways (the notebook covers both):
  - **Already deployed** (your own servers or a hosted endpoint): fill in each server's address, model name and, if
    needed, API key. No GPUs needed on your side.
  - **Start them yourself:** Docker with GPU support and five NVIDIA GPUs. Nemotron 3.5 Super takes four H100 (80 GB)
    GPUs, because its BF16 weights alone are about 240 GB and its
    [model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) serves it on 4× H100.
    Nemotron 3.5 Decision takes the fifth.
- A Hugging Face account with access to the [GPQA dataset](https://huggingface.co/datasets/Idavidrein/gpqa), its token exported as `HF_TOKEN`.

By default the notebook runs all 198 GPQA-Diamond questions eight times each, with and without Nemotron 3.5 Decision.
With the models already running, that takes about 7½ hours from a fresh start. For a quick check on the first 10
questions, set `LIMIT = 80` in Step 5; that takes about 1½ hours.

## Models

| Model                                  | Version                                                                           |
| -------------------------------------- | --------------------------------------------------------------------------------- |
| NVIDIA Nemotron 3.5 Decision 8B        | [BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)        |
| NVIDIA Nemotron 3.5 Super VL 120B-A12B | [BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) |
