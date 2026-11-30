"""Native NeMo RL VLM LoRA SFT warm-start trainer for Nemotron 3.5 Super VL (v6).

Uses the exact same AutomodelPolicyWorker + EP=8 + FSDP2 + HybridEP + LoRA +
packed-pixels stack as v5 GRPO RL (zero patches to /opt/nemo-rl), training on
our strictly disjoint 480-episode Chromium trajectory dataset with 100%-thinking-off
token-level alignment matching live vLLM rollouts bit-for-bit.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
from typing import Any

from PIL import Image
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recipe

from omegaconf import OmegaConf

from nemo_rl.algorithms.sft import MasterConfig, setup, sft_train
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data.multimodal_utils import extract_multimodal_model_inputs
from nemo_rl.distributed.virtual_cluster import init_ray
from nemo_rl.telemetry.setup import init_telemetry_driver, shutdown_telemetry
from nemo_rl.utils.config import load_config, register_omegaconf_resolvers
from nemo_rl.utils.logger import get_next_experiment_dir
from nemo_rl.utils.outdated_config_checks import check_outdated_config


def _render_thinking_off_rl_parity_text(processor, messages: list[dict], tools: list[dict]) -> str:
    """Render Nemotron 3.5 Super VL chat template matching live vLLM RL token layout bit-for-bit."""
    rendered = processor.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
        truncate_history_thinking=False,
    )
    # Match live vLLM thinking-off generation boundaries exactly:
    # prompt ends with `<|im_start|>assistant\n<think></think>`, and the model
    # generates `<tool_call>\n<function=computer>...\n</function>\n</tool_call><|im_end|>`.
    rendered = rendered.replace("<think></think>\n<tool_call>", "<think></think><tool_call>")
    rendered = rendered.replace("</tool_call>\n<|im_end|>", "</tool_call><|im_end|>")
    return rendered


def _split_assistant_tool_spans(
    token_ids: torch.Tensor,
    *,
    think_id: int,
    end_think_id: int,
    tool_call_id: int,
    im_end_id: int,
    expected_turns: int,
    row_id: str,
) -> list[tuple[int, int]]:
    """Find exact [start, end_exclusive) spans for every assistant `<tool_call>...<|im_end|>` turn."""
    seq = token_ids.tolist()
    n = len(seq)
    spans: list[tuple[int, int]] = []
    i = 0
    while i <= n - 3:
        if seq[i] == think_id and seq[i + 1] == end_think_id and seq[i + 2] == tool_call_id:
            start = i + 2  # begin loss mask strictly on `<tool_call>`
            j = start + 1
            while j < n and seq[j] != im_end_id:
                j += 1
            if j >= n:
                raise ValueError(f"Missing <|im_end|> after <tool_call> in {row_id} at idx {start}")
            end = j + 1  # include `<|im_end|>` so policy learns clean EOS stop
            spans.append((start, end))
            i = end
        else:
            i += 1
    if len(spans) != expected_turns:
        raise ValueError(
            f"Expected {expected_turns} assistant tool spans in {row_id}, found {len(spans)} "
            f"(ids: think={think_id}, /think={end_think_id}, tool_call={tool_call_id}, im_end={im_end_id})"
        )
    return spans


class SupportV6SFTDataset(Dataset):
    """On-the-fly multimodal VLM SFT dataset emitting NeMo RL DatumSpec dicts."""

    def __init__(
        self,
        jsonl_path: Path,
        data_root: Path,
        processor: Any,
        *,
        max_seq_length: int = 24576,
    ) -> None:
        self.data_root = Path(data_root)
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_seq_length = int(max_seq_length)
        # Required by nemo_rl.algorithms.sft._uses_direct_megatron_sft_packing
        self.task_data_processors: dict[str, Any] = {}
        self.rows = [
            json.loads(line)
            for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # Resolve exact Nemotron 3.5 Super VL atomic special token IDs.
        self.think_id = self._single_token_id("<think>")
        self.end_think_id = self._single_token_id("</think>")
        self.tool_call_id = self._single_token_id("<tool_call>")
        self.im_end_id = self._single_token_id("<|im_end|>")

    def _single_token_id(self, tok: str) -> int:
        tid = self.tokenizer.convert_tokens_to_ids(tok)
        if not isinstance(tid, int) or tid < 0:
            encoded = self.tokenizer.encode(tok, add_special_tokens=False)
            if len(encoded) != 1:
                raise ValueError(f"Expected single token ID for {tok!r}, got {encoded}")
            tid = encoded[0]
        return int(tid)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        row_id = str(row["id"])
        full_text = _render_thinking_off_rl_parity_text(self.processor, row["messages"], row["tools"])
        pil_images = []
        for rel in row["images"]:
            with Image.open(self.data_root / rel) as im:
                pil_images.append(im.convert("RGB"))

        encoded = self.processor(
            text=full_text,
            images=pil_images,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"][0]
        seq_len = int(input_ids.numel())
        if seq_len > self.max_seq_length:
            raise ValueError(f"Sample {row_id} length {seq_len} exceeds max_seq_length={self.max_seq_length}")

        mm_inputs = extract_multimodal_model_inputs(self.processor, encoded)
        spans = _split_assistant_tool_spans(
            input_ids,
            think_id=self.think_id,
            end_think_id=self.end_think_id,
            tool_call_id=self.tool_call_id,
            im_end_id=self.im_end_id,
            expected_turns=int(row["action_count"]),
            row_id=row_id,
        )

        # Build alternating user (masked 0) / assistant (masked 1) message_log chunks.
        # Attach all PackedTensor multimodal inputs to chunk 0; message_log_to_flat_messages
        # concatenates token_ids back identically while preserving all multimodal leaves.
        message_log: list[dict[str, Any]] = []
        cursor = 0
        for start, end in spans:
            if start > cursor:
                entry: dict[str, Any] = {
                    "role": "user",
                    "content": "",
                    "token_ids": input_ids[cursor:start],
                }
                if not message_log:
                    entry.update(mm_inputs)
                message_log.append(entry)
            message_log.append({
                "role": "assistant",
                "content": "",
                "token_ids": input_ids[start:end],
            })
            cursor = end
        if cursor < seq_len:
            message_log.append({
                "role": "user",
                "content": "",
                "token_ids": input_ids[cursor:seq_len],
            })

        return {
            "message_log": message_log,
            "length": seq_len,
            "loss_multiplier": 1.0,
            "extra_env_info": {"id": row_id, "tier": row["tier"], "priority": row["expected_priority"]},
            "idx": idx,
            "task_name": "support_workflow_sft_v6",
        }


def build_sft_config(
    *,
    rl_root: Path,
    model_path: Path,
    out_dir: Path,
    epochs: int,
    lr: float,
    batch_size: int,
    save_period: int,
    num_train_samples: int,
    num_val_samples: int,
) -> dict[str, Any]:
    """Overlay proven 8xH100 Nemotron 3.5 Super VL Automodel LoRA settings onto sft.yaml."""
    base_sft = rl_root / "examples/configs/sft.yaml"
    if not base_sft.is_file():
        raise FileNotFoundError(f"Missing NeMo RL base SFT config: {base_sft}")

    hw_policy = copy.deepcopy(recipe.hardware_profile_config()["policy"])
    # Remove GRPO/vLLM generation settings not used by standalone SFT.
    hw_policy.pop("generation", None)
    hw_policy.pop("logprob_batch_size", None)
    hw_policy["model_name"] = str(model_path)
    hw_policy["tokenizer"] = {
        "name": str(model_path),
        "chat_template": "default",
        "chat_template_kwargs": {"enable_thinking": False, "truncate_history_thinking": False},
    }
    hw_policy["train_global_batch_size"] = int(batch_size)
    hw_policy["train_micro_batch_size"] = 1
    hw_policy["max_total_sequence_length"] = 24576
    hw_policy["make_sequence_length_divisible_by"] = 64
    hw_policy["max_grad_norm"] = 1.0
    hw_policy["offload_optimizer_for_logprob"] = False
    hw_policy["offload_optimizer_for_refit"] = False
    hw_policy["offload_policy_before_refit"] = False
    hw_policy["optimizer"]["kwargs"]["lr"] = float(lr)
    hw_policy["optimizer"]["kwargs"]["weight_decay"] = 0.01

    steps_per_epoch = max(1, num_train_samples // batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = min(10, max(1, total_steps // 12))
    cosine_steps = max(1, total_steps - warmup_steps)
    hw_policy["scheduler"] = [
        {
            "name": "torch.optim.lr_scheduler.LinearLR",
            "kwargs": {"start_factor": 0.1, "end_factor": 1.0, "total_iters": warmup_steps},
        },
        {
            "name": "torch.optim.lr_scheduler.CosineAnnealingLR",
            "kwargs": {"T_max": cosine_steps, "eta_min": float(lr) * 0.1},
        },
        {"milestones": [warmup_steps]},
    ]

    val_batches = max(1, (num_val_samples + batch_size - 1) // batch_size)

    return {
        "defaults": str(base_sft),
        "cluster": {"num_nodes": 1, "gpus_per_node": 8, "segment_size": None},
        "sft": {
            "max_num_epochs": int(epochs),
            "max_num_steps": int(total_steps),
            "val_period": int(save_period),
            "val_batches": int(val_batches),
            "val_global_batch_size": int(batch_size),
            "val_micro_batch_size": 1,
            "val_at_start": True,
            "val_at_end": True,
            "seed": 42,
            "only_unmask_final": False,
            "defer_async_checkpoint_finalize": False,
        },
        "checkpointing": {
            "enabled": True,
            "checkpoint_dir": str(out_dir / "checkpoints"),
            "metric_name": "val:val_loss",
            "higher_is_better": False,
            "keep_top_k": None,
            "save_period": int(save_period),
            "save_optimizer": False,
            "checkpoint_must_save_by": None,
        },
        "policy": hw_policy,
        "data": {
            "backend": "hf",
            "max_input_seq_length": 24576,
            "add_bos": False,
            "add_eos": False,
            "add_generation_prompt": False,
            "shuffle": True,
            "num_workers": 0,
            "train": {"dataset_name": "support_workflow_sft_v6"},
            "validation": {"dataset_name": "support_workflow_sft_v6"},
            "default": {"prompt_file": None, "system_prompt_file": None},
        },
        "logger": {
            "log_dir": str(out_dir / "logs"),
            "wandb_enabled": False,
            "tensorboard_enabled": True,
            "mlflow_enabled": False,
            "swanlab_enabled": False,
            "monitor_gpus": False,
        },
    }


def _collect_saved_checkpoints(ckpt_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for cp in sorted(ckpt_dir.glob("step_*"), key=lambda p: int(p.name[5:]) if p.name[5:].isdigit() else -1):
        if not cp.name.removeprefix("step_").isdigit():
            continue
        info_path = cp / "training_info.json"
        if not info_path.is_file():
            continue
        info = json.loads(info_path.read_text())
        adapter_dir = None
        for cand in (cp / "policy/weights/model", cp / "policy/weights", cp / "model", cp):
            if (cand / "adapter_model.safetensors").is_file() and (cand / "adapter_config.json").is_file():
                adapter_dir = cand
                break
        if adapter_dir is None:
            continue
        rows.append({
            "step": int(cp.name[5:]),
            "val_loss": info.get("val:val_loss"),
            "total_valid_tokens": info.get("total_valid_tokens"),
            "checkpoint": str(cp.resolve()),
            "adapter": str(adapter_dir.resolve()),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-data-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--rl-root", type=Path, default=Path("/opt/nemo-rl"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--save-period", type=int, default=30)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_jsonl = args.sft_data_dir / "sft_train.jsonl"
    val_jsonl = args.sft_data_dir / "sft_val.jsonl"
    n_train = sum(1 for l in train_jsonl.read_text().splitlines() if l.strip())
    n_val = sum(1 for l in val_jsonl.read_text().splitlines() if l.strip())

    cfg_dict = build_sft_config(
        rl_root=args.rl_root,
        model_path=args.model_path,
        out_dir=args.out_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        save_period=args.save_period,
        num_train_samples=n_train,
        num_val_samples=n_val,
    )
    cfg_path = args.out_dir / "sft-config.yaml"
    cfg_path.write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    register_omegaconf_resolvers()
    loaded = load_config(str(cfg_path))
    resolved = OmegaConf.to_container(loaded, resolve=True)
    # Prevent sft.yaml AdamW-only defaults (foreach/fused) from leaking into FusedAdam kwargs.
    resolved["policy"]["optimizer"] = copy.deepcopy(cfg_dict["policy"]["optimizer"])
    resolved["policy"]["scheduler"] = copy.deepcopy(cfg_dict["policy"]["scheduler"])
    check_outdated_config(resolved)
    master_config = MasterConfig.model_validate(resolved)
    master_config.logger.log_dir = get_next_experiment_dir(master_config.logger.log_dir)
    print(f"NeMo RL SFT MasterConfig validated cleanly! log_dir={master_config.logger.log_dir}", flush=True)

    # Load AutoProcessor & build datasets; run immediate sanity check on sample 0 before Ray boot!
    processor = get_tokenizer(master_config.policy["tokenizer"], get_processor=True)
    train_dataset = SupportV6SFTDataset(train_jsonl, args.sft_data_dir, processor, max_seq_length=24576)
    val_dataset = SupportV6SFTDataset(val_jsonl, args.sft_data_dir, processor, max_seq_length=24576)

    sample0 = train_dataset[0]
    asst_chunks = [m for m in sample0["message_log"] if m["role"] == "assistant"]
    asst_toks = sum(len(m["token_ids"]) for m in asst_chunks)
    mm_keys = [k for k in sample0["message_log"][0] if k not in ("role", "content", "token_ids")]
    print(
        f"SFT sample[0] verified: id={sample0['extra_env_info']['id']}, seq_len={sample0['length']}, "
        f"assistant_turns={len(asst_chunks)}, supervised_tokens={asst_toks}, mm_keys={mm_keys}",
        flush=True,
    )
    print(
        f"SFT sample[0] Turn-1 target decoded: {processor.tokenizer.decode(asst_chunks[0]['token_ids'], skip_special_tokens=False)!r}",
        flush=True,
    )

    init_telemetry_driver(master_config, algorithm="sft")
    try:
        init_ray()
        (
            policy,
            cluster,
            train_dataloader,
            val_dataloader,
            loss_fn,
            logger,
            checkpointer,
            sft_save_state,
            master_config,
        ) = setup(master_config, processor, train_dataset, val_dataset)

        with checkpointer:
            sft_train(
                policy,
                train_dataloader,
                val_dataloader,
                processor.tokenizer,
                loss_fn,
                master_config,
                logger,
                checkpointer,
                sft_save_state,
            )
    finally:
        shutdown_telemetry()

    checkpoints = _collect_saved_checkpoints(args.out_dir / "checkpoints")
    summary = {
        "n_train": n_train,
        "n_val": n_val,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "checkpoints": checkpoints,
    }
    (args.out_dir / "sft-run-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SFT summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
