# Teach Nemotron to File a Support Request

### End-to-End Tutorial: Two-Stage SFT → Online RL for Vision-Language Browser Agents

How do you post-train a **120B vision-language model** to inspect live browser screenshots, follow multi-rule routing and priority policies, and submit exact web forms—while keeping **thinking turned off (`enable_thinking: false`)** for fast, interactive latency?

This hands-on tutorial walks step by step through a complete **two-stage post-training pipeline** on **Nemotron 3.5 Super VL (120B-A12B BF16)** using **NeMo RL**, **NeMo Gym**, and **real Chromium**:

1. **Stage 1 · Offline LoRA SFT Warm-Start:** Generate isolated browser demonstrations, verify zero data leakage, and fine-tune a rank-16 LoRA adapter using **token-parity loss masking** so the agent learns clean clicks, form mechanics, and the full action space.
2. **Stage 2 · Online RL (Dr. GRPO + ICE-POP):** Initialize online reinforcement learning directly from the Stage-1 LoRA adapter (`lora_cfg.restore_from`) and optimize multi-rule decision accuracy against a deterministic server-side verifier.
3. **Locked Held-Out Evaluation:** Compare the unmodified base model, the Stage-1 SFT adapter, and the Stage-2 SFT + RL adapter head-to-head on unseen customer accounts under identical greedy decoding (`temp = 0.0`).

[Open the Jupyter notebook](nemotron_super_vl_brev.ipynb)

---

## How the Two-Stage Pipeline Works

![Two-stage post-training workflow: Stage 1 offline LoRA SFT hands a warm-start adapter into Stage 2 online NeMo Gym + NeMo RL.](illustrations/workflow.png)

Why use **two stages** instead of jumping straight into online RL?

- **Online RL can only reinforce behaviors the policy actually tries.** On complex multi-rule browser tasks, an unmodified non-thinking VLM rarely completes all rules in a single rollout and often collapses onto a single default option (for example, clicking `Normal` priority on every ticket). Without positive completions across the full action space, RL receives very little gradient signal.
- **Stage 1 (Offline LoRA SFT) unlocks clean UI mechanics and exploration.** By training on verified demonstrations from strictly disjoint customer accounts—and supervising *only* the exact assistant `<tool_call>` tokens while masking prompts and screenshots to `0`—the model learns clean navigation, zero click loops, and all priority levels in ~25 minutes on 8× H100.
- **Stage 2 (Online Dr. GRPO + ICE-POP RL) refines judgment on live rewards.** Starting from the SFT LoRA adapter (`policy.automodel_cfg.lora_cfg.restore_from`) with a fresh RL optimizer, NeMo Gym executes 8 live Chromium rollouts per prompt. **Dr. GRPO** (leave-one-out baseline, unnormalized rewards) produces clean zero-mean advantages, while token-level **ICE-POP `[0.5, 5.0]`** filters sparse MoE logprob outliers between vLLM inference and AutoModel gradient updates without discarding entire episodes.

---

## The Browser Task & Verifier Design

Each episode opens a fresh local Chromium session for a fictional support workspace with five customer sites and multiple open tickets. The agent sees only `960×640` screenshots and public UI feedback (`active_tab`, `actions_remaining`, and no-op warnings); ground-truth answers remain strictly server-side.

To solve a multi-rule triage task, the agent must compose three steps:

1. **Read the Routing Policy:** Check the shift cutoff (`14:00` local time), the `2×2` priority matrix (workaround availability × affected seats), and the required subject format (`SITE/CASE`).

![Routing policy showing shift contacts, priority rules, and required subject format.](illustrations/routing-policy.png)

2. **Filter & Break Ties in the Queue:** Filter to open, unlinked cases of the requested category, pick the earliest due date, and break ties by selecting the case with the most affected seats.

![Access queue showing tied deadlines and affected seats for tie-breaking.](illustrations/access-queue.png)

3. **Fill, Select Priority & Save:** Type the exact shift contact, verbatim case note, and formatted subject, explicitly click the required priority radio button (no option is pre-selected), save the request, and call `finish`.

![Saved request showing exact contact, case note, subject, and explicit priority.](illustrations/saved-request.png)

### Action-Aware Training Reward vs. Binary Evaluation

During RL training, the verifier computes an **action-aware, right-case-gated reward** (`shaped_v5`) that preserves a wide margin (`+0.30`) between exact completions and partial credit while preventing reward hacking:

| Outcome at end of episode | Training reward | Held-out evaluation |
|---|---:|---:|
| Exact request saved cleanly (`<= par` actions, 0 invalid, 0 no-ops) | **+1.00** | **1** |
| Exact request saved with extra actions, invalid actions, or no-ops | **+0.75 – +0.99** | **1** |
| Right customer **and** right case, partial field match (e.g., wrong priority) | **up to +0.45** | `0` |
| Wrong customer or **wrong case** (even if other fields match) | **0.00** | `0` |
| No saved request, duplicate save, click loop, or action limit | **-0.20 – 0.00** | `0` |

Held-out splits (`development`, `validation`, `test`) **always** use strict binary exact verification (`0` or `1`) read directly from the saved browser records.

---

## What to Expect at Each Stage

Running the notebook end-to-end on 8× H100 produces three clear milestones:

### Stage 1 · Offline SFT Loss

Training rank-16 LoRA for 3 epochs (`180` steps, batch size `8`, cosine LR `5e-5 → 5e-6`, ~25 minutes) on `480` isolated Chromium demonstrations steadily lowers held-out validation loss from **`0.191` to `0.128` (`-33%`)** with no overfitting:

![Stage 1 supervised fine-tuning loss curve across 3 epochs showing validation loss dropping from 0.191 to 0.128.](illustrations/sft-loss-curve.png)

### Stage 2 · Online RL Exploration Lift

Initializing online Dr. GRPO + ICE-POP RL from the Stage-1 adapter (`lora_cfg.restore_from`) gives the policy far more successful browser trajectories to learn from across identical training prompts—doubling overall exact rollouts (**`21.8% → 43.1%`**) and lifting full multi-rule triage rollouts **`12×`** (**`0.8% → 9.4%`**):

![Stage 2 online RL rollout success rate on identical prompts: SFT warm-start lifts exact completion from 21.8% to 43.1% overall and 0.8% to 9.4% on full triage.](illustrations/rl-rollout-lift.png)

### Held-Out Results on Unseen Customers

Evaluating the unmodified model, the validation-selected SFT adapter, and the validation-selected SFT + RL adapter once on 20 unseen tasks (`10` lookup + `10` multi-rule triage, `temp = 0.0`, `max_actions = 24`) shows how the two stages complement each other:

![Held-out task completion across 20 unseen tasks: Original 10/20 (50%), After SFT 11/20 (55%), After SFT + RL 12/20 (60%).](illustrations/heldout-progression.png)

![Multi-rule triage sub-skill accuracy across 10 unseen tickets showing gains from Original to After SFT to After SFT + RL.](illustrations/triage-subskills.png)

| Held-Out Evaluation (20 unseen tasks, `temp = 0.0`) | Original | After SFT | After SFT + RL |
|---|---:|---:|---:|
| **Exact tasks solved** | `10/20` (`50%`) | `11/20` (`55%`) | **`12/20` (`60%`)** |
| Lookup exact (max 10) | `10/10` | `9/10` | `9/10` |
| **Multi-rule triage exact (max 10)** | `0/10` | `2/10` | **`3/10`** |
| Triage sub-skills (`Case / Subject / Contact / Priority`) | `1 / 1 / 4 / 3` | `8 / 8 / 4 / 3` | **`9 / 9 / 7 / 4`** |
| No-op click rate / Action-limit timeouts | `6.7%` / `1` | **`0.0%` / `0`** | **`0.0%` / `0`** |
| p95 task latency | `124.9 s` | **`69.0 s`** | **`70.3 s`** |

- **SFT** drives the initial jump in UI mechanics—lifting case selection and subject formatting from `1/10 → 8/10`, eliminating no-op click loops (`6.7% → 0.0%`), cutting p95 latency by `44%`, and unlocking `Urgent` and `Low` priority clicks.
- **Online RL** builds directly on top of SFT with zero regressions—lifting shift-boundary contact routing from `4/10 → 7/10`, raising case and subject accuracy to `9/10`, and lifting priority accuracy to `4/10`.

### Before & After in Real Chromium

**Breaking click loops & solving `Urgent` triage (`support-4508-1`):** The unmodified model burned all 24 actions (15 no-ops) on a blank form; after SFT + RL, the agent solves the exact `Urgent` ticket (`SO18/A775`) in 14 clean actions.

| Original (`no_request` · 24 actions · 15 no-ops) | After SFT + RL (`EXACT SUCCESS` · 14 actions · 0 no-ops) |
|---|---|
| ![Original model blank form on support-4508-1 after 24 actions and 15 no-ops.](illustrations/test-4508-1-original.png) | ![After SFT + RL saved exact Urgent request SO18/A775 on support-4508-1 in 14 actions.](illustrations/test-4508-1-sftrl.png) |

**What online RL adds on top of SFT (`support-4501-0`):** SFT alone chose the wrong case, wrong shift contact, and `Normal` priority; online RL corrected all three simultaneously (`NO31/B469 · Low`) in 13 actions.

| After SFT (wrong case, contact & priority) | After SFT + RL (`EXACT SUCCESS` · `Low` triage) |
|---|---|
| ![After SFT wrong case B794 and Normal priority on support-4501-0.](illustrations/test-4501-0-sft.png) | ![After SFT + RL exact Low triage request NO31/B469 on support-4501-0.](illustrations/test-4501-0-sftrl.png) |

---

## Quickstart

| Goal | Requirements |
|---|---|
| Read the full walkthrough offline | Open [nemotron_super_vl_brev.ipynb](nemotron_super_vl_brev.ipynb) directly (all charts, diagrams, screenshots, and Step-0 sandbox outputs are pre-rendered inline). |
| Run **Step 0 (No-GPU Sandbox)** locally | Python 3.11+ (`pandas`) — auto-generates the synthetic dataset on first run, inspects a task, runs the reward lab, and verifies 0% split overlap in <2 seconds. |
| Run the full SFT → RL pipeline on GPUs | An 8× NVIDIA H100 80 GB VM (driver R580+, ~432 GiB free disk, Docker Buildx). |

### 1. Copy the tutorial folder to your 8× H100 VM

```bash
INSTANCE=my-brev-vm
scp -r use-case-examples/support-workflow-cua "$INSTANCE:~/nemotron-run/tutorial"
ssh "$INSTANCE"
```

### 2. Build the container and start JupyterLab

```bash
cd ~/nemotron-run/tutorial &&
  bash scripts/build_brev.sh &&
  TUTORIAL_HARDWARE_PROFILE=sfcompute-h100 bash scripts/start_brev.sh
```

### 3. Download the pinned BF16 model and install the browser agent

```bash
docker exec -w /workspace/tutorial support-workflow-tutorial \
  /opt/tutorial-venv/bin/python scripts/prepare_workspace.py
```

### 4. Open the notebook over an SSH tunnel

```bash
ssh -N -L 8889:localhost:8889 my-brev-vm
```

Open `http://localhost:8889/lab/tree/nemotron_super_vl_brev.ipynb` and select the **Support workflow tutorial** kernel.

### 5. Copy results back and stop your VM

```bash
scp -r my-brev-vm:~/nemotron-run/tutorial/artifacts/full-flow/support-cua-run-01 ./results
```

Once your exported LoRA adapters and `report/` CSVs are saved locally, stop or delete your cloud GPU VM (stopping Docker alone does not stop VM billing).

---

## Adapting This Pattern to Your Own Browser App

Once you've walked through this tutorial, four practical tips carry directly over to production web-agent workflows:

1. **Swap in your own app and deterministic verifier:** Replace [support_workflow/triage.html](support_workflow/triage.html) and `verify_records()` in [support_workflow/browser.py](support_workflow/browser.py) with your target web UI and backend state check. Keep ground-truth scoring strictly server-side so the policy cannot read verifier hints from the DOM.
2. **Randomize synthetic formatting in SFT data:** When generating offline demonstrations ([scripts/sft_tasks.py](scripts/sft_tasks.py)), randomize string/ID lengths (e.g., 3–5 digit IDs rather than fixed 5-digit IDs) so the SFT adapter doesn't overfit to a single synthetic length pattern.
3. **Balance rare decision boundaries:** Include dense contrast examples right around every threshold in your business rules (for example, `39` vs. `40` seats and `13:59` vs. `14:00` cutoffs) across all output classes so neither SFT nor RL over-triggers on one label.
4. **Scale RL steps once SFT warm-start is clean:** After verifying positive rollout lift on a short warm-started RL run, increase `rl_steps` (e.g., 25–50+ updates) or tune the learning rate (`5e-6` to `2e-5`) while keeping validation-only checkpoint selection locked.
