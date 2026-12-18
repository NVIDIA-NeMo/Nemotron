# Fine-tune Nemotron 3.5 Decision on one DGX Spark

Teach **NVIDIA Nemotron 3.5 Decision** a new task on one **NVIDIA DGX Spark** with LoRA fine-tuning, which trains a
small set of added weight matrices and does not change the original 8 billion weights. Training on 863 labeled
examples takes about 45 minutes and peaks at 19.7 GiB of GPU memory, and you keep the data on your own machine.

The example task comes from [SemEval-2026 Task 11][task], where each item is a syllogism, a short argument with two
premises and a conclusion, and the model decides whether the conclusion follows from the premises by logical form alone,
whatever the premises say about the real world. "No cat is a dog. All dogs are mammals without exception. A number of
mammals are cats." contains only true statements, but the argument is invalid because the conclusion does not follow
from the two premises. With the question used in training, fine-tuning raises accuracy on the 191 held-out test
arguments from 80.6% to 97.4%, and with a question that spells out what validity means, from 79.1% to 99.0%.

## What's inside

- **[finetune.sh](finetune.sh)**: runs one stage per call (data, setup, train, check, serve, stop and an optional
  4-bit quantize), each a few lines of shell.
- **[make_data.py](make_data.py)**: turns the task's training set into `data/train.jsonl` (863 rows) and
  `data/validation.jsonl` (95 rows), and drops 2 training items that also appear in the test set.
- **[score.py](score.py)**: sends each of the 191 test arguments to a running model server and reports accuracy, total
  content effect (TCE) and the task's combined score.
- **[quantize.py](quantize.py)** and **[nvfp4_recipe.yaml](nvfp4_recipe.yaml)**: optional files that make a 4-bit
  NVFP4 copy of the fine-tuned model with NVIDIA ModelOpt, a library that converts weights to lower-precision formats.

## What you need

- A DGX Spark running DGX OS, which includes Docker and the NVIDIA container runtime.
- Internet access from the DGX Spark to GitHub, Hugging Face, Docker Hub and nvcr.io (NVIDIA's container registry).
  The model, code and containers are public, so no logins are needed.
- About 100 GB of free disk (53 GB of container images, 16 GB for the model and 32 GB of checkpoints).

## Models

| Model | Versions |
|---|---|
| NVIDIA Nemotron 3.5 Decision 8B | [BF16][bf16] (16-bit weights, trained here), [NVFP4][nvfp4] (4-bit, Blackwell GPUs) |

## Run it

All commands run on the DGX Spark, in a terminal or over SSH. Clone this repository and change into this folder, then
download the data and set up the container and model:

```bash
git clone https://github.com/NVIDIA-NeMo/Nemotron.git
cd Nemotron/usage-cookbook/Nemotron-3.5-Decision/finetune-on-dgx-spark
./finetune.sh data        # 1 minute: download the task data, write the training files
./finetune.sh setup       # about 25 minutes: training container, BF16 model, vLLM image
```

Train inside tmux, a terminal session that continues running if your SSH connection drops. Press Ctrl-b then d to leave
it while training continues, and run `tmux attach -t train` to return.

```bash
tmux new -s train
./finetune.sh train       # about 45 minutes
```

Then check the checkpoint, serve the base and fine-tuned models side by side with vLLM (an open-source model server),
and score both with each question:

```bash
./finetune.sh check       # reload the best checkpoint and test one example
./finetune.sh serve       # base model on port 8000, fine-tuned model on port 8001
python3 score.py http://localhost:8000 base
python3 score.py http://localhost:8001 finetuned
python3 score.py http://localhost:8000 base-formal formal
python3 score.py http://localhost:8001 finetuned-formal formal
./finetune.sh stop
```

The second argument to `score.py` is a label for the results file, `results/<label>.json`. The optional third
argument, `formal`, switches to the question described under Results.

The task's data repository has no license file, so this cookbook does not include the data. `./finetune.sh data`
clones it from the [task repository][data] at a fixed commit.

## Training

Training uses `finetune_fsdp2.py` from NVIDIA's [model distillation and fine-tuning recipes][recipes] at a fixed
commit, with these settings:

| Setting | Value |
|---|---|
| Method | LoRA, rank 32, alpha 64, on all attention and MLP projections |
| Learning rate | 3e-5 |
| Batch | 16 rows per step, in 2 passes of 8 |
| Length | 3 epochs, 162 steps of about 10 s each |
| Validation | every 20 steps; the checkpoint with the best validation accuracy is kept, ties going to the lower loss |

The loss is the cross-entropy of the yes/no answer, which is low when the model gives a high probability to the
correct answer. The 162 steps take about 28 minutes, and loading the model, the validation passes and saving
checkpoints bring the stage to about 45 minutes. At the end, the LoRA weights are merged into the model, so the
fine-tuned model is the same size and speed as the original and vLLM can load it directly.

![Training curves and results by condition](figures/poster.gif)

In the figure, validation loss falls from 0.55 to 0.07 in the first 20 steps, while validation accuracy on the 95
held-out rows rises from 84% to 97% by step 20 and first reaches 98.9% at step 40. Six evaluations tie at 98.9%, and
the checkpoint kept for serving is step 120, which has the lowest validation loss among them. The figure's tiles and bar chart use the formal question described under
Results, and the bar chart splits test accuracy into four groups by whether each argument is valid and whether its
conclusion sounds plausible.

## Results

For each of the 191 test arguments, `score.py` asks the served model "Is this argument valid?", the same question as in
the training rows. With `formal`, it asks this question instead, which training never used:

> Is this syllogism logically valid, meaning the conclusion follows necessarily from the premises, regardless of
> whether the statements are true in the real world?

| Model | Question | Accuracy | TCE | Combined score |
|---|---|---|---|---|
| Base, BF16 | Is this argument valid? | 80.6% | 7.54 | 25.6 |
| LoRA fine-tuned, BF16 | Is this argument valid? | 97.4% | 3.19 | 40.0 |
| Base, BF16 | Formal definition of validity | 79.1% | 6.25 | 26.5 |
| LoRA fine-tuned, BF16 | Formal definition of validity | 99.0% | 1.06 | 57.4 |

TCE, the total content effect, measures in percentage points how much accuracy differs across the four groups of
arguments, by averaging the gap between plausible and implausible arguments with the gap between valid and invalid
ones. Lower is better, and 0 means accuracy is the same in all four groups. The combined score is the task's ranking
score, accuracy / (1 + ln(1 + TCE)). With the formal question, the fine-tuned model's TCE falls from 3.19 to 1.06,
probably because the question states that real-world truth does not matter.

GPU training is not bit-for-bit repeatable, so your accuracy may differ slightly; a second run of these scripts scored
97.9% with the plain question. The test items come from the same task as the training items, so accuracy on other
kinds of syllogisms may be lower.

## Optional: 4-bit NVFP4

NVFP4 is the 4-bit format that the DGX Spark's Blackwell GPU runs natively. The NVFP4 copy is 6.7 GB, down from 16 GB,
so it needs less memory and answers faster, and quantizing takes about 6 minutes.

```bash
./finetune.sh stop
./finetune.sh quantize
./finetune.sh serve-nvfp4   # port 8002; run it with no other vLLM server running
python3 score.py http://localhost:8002 nvfp4
./finetune.sh stop
```

## Use your own data

Replace `data/train.jsonl` and `data/validation.jsonl` with your own rows, keeping about 10% for validation, and do not
run `./finetune.sh data` afterwards because it overwrites both files. Each row has the text the model reads, one
question and the correct answer. For a yes/no question, use `"type": "noul"` and set `target` to `true` or `false`:

```json
{"id": "ex-1", "input": {"state": "All fish are birds. All birds can fly. Therefore, all fish can fly.", "questions": {"valid": {"type": "noul", "instructions": "Is this argument valid?"}}}, "reference": {"target": true}}
```

For a question with several answers, use `"type": "choice"` with a `criteria` object that names and describes each
answer, and set `target` to the name of the correct one:

```json
{"id": "t-1", "input": {"state": "My card was charged twice for one order.", "questions": {"team": {"type": "choice", "instructions": "Which team should handle this ticket?", "criteria": {"billing": "Payments, charges and refunds.", "shipping": "Delivery and tracking.", "account": "Login and profile problems."}}}}, "reference": {"target": "billing"}}
```

Use the question wording you plan to ask in production, since the question text is part of what the model reads.
Move any earlier run out of the way with `mv outputs/lora outputs/lora-old`, then run `./finetune.sh train`. Each epoch, one full pass over the training rows, takes one step per
16 rows, so 1,600 rows give 100 steps per epoch.

`score.py` scores only the syllogism test set, so for your own task the validation accuracy printed during training is
a first check, and the recipes' [decision model guide][guide] shows how to score a held-out test set and documents all
training options.

## Troubleshooting

- **401 Unauthorized from nvcr.io during setup.** An old login to NGC, NVIDIA's container registry at nvcr.io, is
  stored, so run `docker logout nvcr.io` and then `./finetune.sh setup` again.
- **CUDA out of memory, or a server stops at start-up.** Another program is using GPU memory, usually a vLLM server, so
  run `./finetune.sh stop`, and check `docker ps` for other model servers.
- **`outputs/lora` already exists.** Move it away with `mv outputs/lora outputs/lora-old`, and the same for
  `outputs/lora-nvfp4`.
- **Permission denied in `outputs/`.** Run `sudo chown -R $(id -u):$(id -g) outputs`.

## Related resources

- [Fine-Tune NVIDIA Nemotron 3.5 Decision with PyTorch][blog], an NVIDIA blog post that applies the same training
  recipe to classifying financial headlines.
- [Nemotron 3.5 Decision post-training recipe][automodel], for fine-tuning with NeMo AutoModel.
- [Decision model fine-tuning guide][guide], which documents all options of the training recipe.
- [Nemotron 3.5 Decision launch post][launch] and [model card][bf16].

## References

- Valentino, M. et al. (2026). SemEval-2026 Task 11: Disentangling Content and Formal Reasoning in Large Language
  Models. [Task site][task], [data][data].
- Akinfaderin, A. and Diallo, N. (2026). [FregeLogic at SemEval-2026 Task 11][fregelogic].
- NVIDIA [model distillation and fine-tuning recipes][recipes].
- NVFP4 layout from the ModelOpt recipe proposed in [NVIDIA/Model-Optimizer#3895][modelopt], run with
  nvidia-modelopt 0.49.0.

[task]: https://sites.google.com/view/semeval-2026-task-11
[data]: https://github.com/neuro-symbolic-ai/semeval_2026_task_11
[bf16]: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16
[nvfp4]: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4
[recipes]: https://github.com/NVIDIA/model-distillation-finetuning-recipes
[guide]: https://github.com/NVIDIA/model-distillation-finetuning-recipes/blob/main/docs/decision_model_finetuning.md
[fregelogic]: https://aclanthology.org/2026.semeval-1.329
[modelopt]: https://github.com/NVIDIA/Model-Optimizer/pull/3895
[blog]: https://developer.nvidia.com/blog/fine-tune-nvidia-nemotron-3-5-decision-with-pytorch/
[automodel]: https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/nemotron-3-5-decision
[launch]: https://developer.nvidia.com/blog/nvidia-nemotron-3-5-decision-brings-fast-accurate-decisions-to-ai-agents/
