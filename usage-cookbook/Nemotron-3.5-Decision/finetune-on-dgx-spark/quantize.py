# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quantize the fine-tuned decision model to NVFP4 (4-bit) with NVIDIA ModelOpt.

Usage (inside the quantization container; ./finetune.sh quantize runs it for you):
    python quantize.py <bf16-model-folder> <train.jsonl> <recipe.yaml> <output-folder> [rows]

1. Loads the BF16 checkpoint.
2. Applies the layout in nvfp4_recipe.yaml: NVFP4 on most layers, FP8 on the sensitive ones.
3. Calibrates: runs `rows` training rows (default 512) through the model with the model's
   own decision call, so the prompt and the attention are the ones the server uses.
4. Exports a Hugging Face checkpoint that vLLM can load directly.
"""

import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import modelopt.torch.quantization as mtq
import torch
from modelopt.recipe import load_recipe
from modelopt.torch.export import export_hf_checkpoint
from transformers import AutoModel

EXAMPLE = "No cat is a dog. All dogs are mammals without exception. A number of mammals are cats."
QUESTION = {"valid": {"type": "noul", "instructions": "Is this argument valid?"}}
# small files the server needs next to the weights
SIDECARS = [
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "decision.json",
    "decision_template.jinja",
]


def p_yes(model, state, questions=QUESTION):
    return model.system_one(state=state, questions=questions)["answers"]["valid"]["noul"]


def main():
    src, data, recipe_path, out = map(Path, sys.argv[1:5])
    n_rows = int(sys.argv[5]) if len(sys.argv) > 5 else 512
    if out.exists():
        sys.exit(f"{out} already exists; move it away to quantize again")
    t_start = time.time()

    model = AutoModel.from_pretrained(src, trust_remote_code=True, dtype=torch.bfloat16)
    model = model.cuda().eval()
    print(f"loaded {src} in {time.time() - t_start:.0f} s")
    print(f"example before quantization: p(valid) = {p_yes(model, EXAMPLE):.4f}")

    rows = [json.loads(line) for line in open(data)][:n_rows]

    def calibrate(m):
        for i, row in enumerate(rows):
            m.system_one(state=row["input"]["state"], questions=row["input"]["questions"])
            if (i + 1) % 128 == 0:
                print(f"  calibrated {i + 1}/{len(rows)} rows", flush=True)

    recipe = load_recipe(recipe_path)
    t0 = time.time()
    mtq.quantize(model, recipe.quantize.model_dump(), calibrate)
    print(f"quantized and calibrated on {len(rows)} rows in {time.time() - t0:.0f} s")
    print(f"example after quantization:  p(valid) = {p_yes(model, EXAMPLE):.4f}")

    t0 = time.time()
    export_hf_checkpoint(model, export_dir=str(out))
    for name in SIDECARS:
        if (src / name).exists() and not (out / name).exists():
            shutil.copy(src / name, out / name)
    (out / "SHA256SUMS").unlink(missing_ok=True)  # copied from the BF16 folder; lists the BF16 files
    print(f"exported to {out} in {time.time() - t0:.0f} s")

    layers = json.loads((out / "config.json").read_text())["quantization_config"]["quantized_layers"]
    formats = Counter(v["quant_algo"] for v in layers.values())
    size = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e9
    print(
        f"layers: {dict(formats)}; weights {size:.1f} GB; "
        f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB; "
        f"total {time.time() - t_start:.0f} s"
    )


if __name__ == "__main__":
    main()
