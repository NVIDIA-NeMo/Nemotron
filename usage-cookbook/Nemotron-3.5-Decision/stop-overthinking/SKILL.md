---
name: nemotron-3-5-decision-stop-overthinking
description: >-
  Run the "Control thinking length with Nemotron 3.5 Decision in NeMo Helix" cookbook end-to-end for the user: install
  NeMo Helix with the decision-stop middleware, create two virtual models (Nemotron 3.5 Super with and without Nemotron 3.5 Decision), run NeMo
  Gym's stock GPQA-Diamond recipe for Nemotron 3.5 Super against each, and compare accuracy and tokens. Use when the user wants to run
  this cookbook, put Nemotron 3.5 Decision inside a Helix virtual model, or evaluate a Helix virtual model with Gym.
---

# Nemotron 3.5 Decision in NeMo Helix — runbook for a coding agent

This skill helps you run the notebook in this directory (`stop_overthinking.ipynb`) on the user's behalf. It needs
no GPU itself: Nemotron 3.5 Super and Nemotron 3.5 Decision run on servers the user has, or on five GPUs the notebook starts with Docker (Option B).

## What the cookbook does

| Step | What happens | Takes |
| --- | --- | --- |
| 1. Models | Point at running Nemotron 3.5 Super and Nemotron 3.5 Decision servers (Option A), or start both with Docker (Option B) | seconds, or ~30 min to load |
| 2. Helix | Makes `helix-env`, installs `nemo-helix[all]` 0.12.0 and the `decision-stop` plugin, starts three Helix services on port 8080 (data in `helix-data/`) | ~10 min |
| 3. Virtual models | Creates `super-baseline` and `super-decision`; both answer through the plugin | seconds |
| 4. Gym | Clones NeMo Gym and makes its environment (Python 3.13.14 via uv) | ~10 min |
| 5. Run | Gym's recipe `nemotron_recipes/super-3.5/run.sh gpqa` once per virtual model | default, all 198 × 8: ~3.5 h per arm at 10 in flight; `LIMIT = 80`: ~45–75 min for both arms |
| 6. Compare | Accuracy and Nemotron 3.5 Super tokens per answer, paired by question with 95% intervals | seconds |

## Information to gather from the user

Ask in one batch, before running anything:

- **Option A or B.** For A: Nemotron 3.5 Super's and Nemotron 3.5 Decision's OpenAI-compatible base URLs (ending in `/v1`), the model names each
  lists at `/v1/models`, API keys if any, and whether Nemotron 3.5 Super's server caps one request's output (a hosted Nemotron 3.5 Super often caps
  at 131,072; put it in `max_tokens`). For B: five NVIDIA GPUs (four of at least 80 GB for Nemotron 3.5 Super), Docker with GPU support.
- **A Hugging Face token** with the GPQA dataset terms accepted (`Idavidrein/gpqa` is gated), exported as `HF_TOKEN`
  before Jupyter starts (Gym ignores `hf auth login`; the imports cell checks it). Never print it.
- **`LIMIT`:** the default, `None`, runs the full protocol (198 × 8). 80 is a quick look (10 questions × 8).
- Whether port 8080 is free on the host (Helix listens there; otherwise change `PORT` in Step 2).

## How to run it

1. Run the notebook in a Jupyter kernel with Python 3.12 or newer, from this directory (Step 2 installs the plugin from
   `nemo-decision-stop/` next to the notebook). With Option A, fill in its cell and skip the Option B cells and the
   Docker stop cell. Set `HF_TOKEN` in the environment and choose `LIMIT`.
2. Step 5 is one long blocking cell. Its full output goes to `Gym/gym-<arm>.log`; don't stream that log into context.
3. If Nemotron 3.5 Super is reachable only through a proxy, export `DECISION_STOP_SUPER_PROXY` (for example `socks5h://host:port`)
   before Jupyter starts; it applies to Nemotron 3.5 Super's requests only.

## Verifying success per step

- **Step 2:** the cell returns only once `helix-platform.log` shows `Loaded inference middleware plugin 'decision-stop'`.
- **Step 3:** the cell finishes without an error. It hides the CLI's output, which echoes API keys; never print the
  virtual models' config.
- **Step 4:** `Gym/.venv/bin/gym --version` works.
- **Step 5:** each arm prints its `pass@1[avg-of-8]/accuracy` line and writes `Gym/results/<arm>/evaluator_rollouts.jsonl` with `LIMIT` rows
  (or 1,584 for the full run), each with a `reward` and `response.usage.output_tokens`.
- **Step 6:** the asserts pass (same questions, eight answers each, in both arms) and the paired change prints.

Report accuracy and tokens per answer for both arms, the paired change with its intervals, and wall-clock times.

## Things already handled — do not change them

- **The stop rule is fixed.** Checkpoints, the 750-character tail, the threshold 0.622459352016449, two in a row, the
  65,536-token ceiling and the close text are the measured rule in `nemo-decision-stop/src/nemo_decision_stop/stop_rule.py`.
  Do not tune them.
- **The plugin answers each request itself** (`ImmediateResponse`), so the virtual models need no model entity and must
  have no response middleware.
- **Gym's `run.sh` checks the fresh clone out at the commit behind Nemotron 3.5 Super's published score and re-syncs `Gym/.venv`**
  (Step 4's `uv sync` creates that venv, which `run.sh` needs to start). Run the two arms one after the other, never in
  parallel.
- **`max_in_flight` is 10** (requests to Nemotron 3.5 Super at once); Gym also runs 10 at a time (`PARALLEL=10`).

## Expected friction

- **The first Helix start takes a minute or two** while services migrate their database; `Waiting for service to be
  ready` lines are normal.
- **To rerun, use a fresh copy of the shipped folder.** The run's `helix-env/`, `helix-data/` (the virtual models and
  their API keys) and `Gym/` live inside it, and Step 4's clone fails if `Gym/` exists. Stop the old Helix first.
- **A 401 or 403 from Nemotron 3.5 Super** shows up as Gym failures in Step 5; check the URL, key and model name in Option A first.

## What success looks like

With the default `LIMIT = None`, our December 2026 run gave Nemotron 3.5 Super alone 90.03% at 14,117 tokens per answer and with Nemotron 3.5 Decision 89.71% at
12,895: −0.32 points (−1.70 to +1.07) and −8.7% tokens (−12.5% to −4.7%), paired by question. A short `LIMIT` run gives
wide intervals; judge it by the checks above, not by the change.
