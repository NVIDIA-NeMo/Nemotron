# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind a Llama TensorRT plan to the tokenizer used by the Retriever NIM."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Literal

_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
_PROFILE = "nim_profile.json"
_Role = Literal["embed", "rerank"]


def _checksums(directory: Path) -> dict[str, str]:
    files = ["model.plan", *(f"tokenizer/{name}" for name in _TOKENIZER_FILES)]
    result = {}
    for name in files:
        with (directory / name).open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def package_trt_tokenizer(checkpoint: Path, directory: Path, max_length: int, *, role: _Role) -> None:
    """Copy the original tokenizer format for NIM, independent of the exporter's Transformers version."""
    target = directory / "tokenizer"
    if target.resolve() == checkpoint.resolve():
        raise ValueError("Choose a TensorRT output directory separate from the checkpoint")
    target.mkdir(exist_ok=True)
    config = json.loads((checkpoint / "tokenizer_config.json").read_text())
    config["model_max_length"] = max_length
    (target / "tokenizer_config.json").write_text(json.dumps(config, indent=2) + "\n")
    shutil.copyfile(checkpoint / "tokenizer.json", target / "tokenizer.json")
    special = checkpoint / "special_tokens_map.json"
    if special.is_file():
        shutil.copyfile(special, target / special.name)
    else:
        # Transformers 5 stores special token definitions in tokenizer_config.json.
        tokens = {
            key: value for key, value in config.items() if key.endswith("_token") or key == "additional_special_tokens"
        }
        (target / special.name).write_text(json.dumps(tokens, indent=2) + "\n")
    profile = {"role": role, "max_length": max_length, "sha256": _checksums(directory)}
    (directory / _PROFILE).write_text(json.dumps(profile, indent=2) + "\n")


def is_trt_export(directory: Path) -> bool:
    """Recognize partially copied bundles as well as standalone plans that need re-export."""
    return (
        (directory / _PROFILE).exists()
        or any(directory.glob("*.plan"))
        or (directory.is_file() and directory.suffix == ".plan")
    )


def trt_nim_args(directory: Path, mount: str, *, role: _Role, max_length: int | None = None) -> list[str]:
    """Check the complete export before replacing an existing service."""
    try:
        profile = json.loads((directory / _PROFILE).read_text())
        config = json.loads((directory / "tokenizer/tokenizer_config.json").read_text())
        limit = config["model_max_length"]
        if type(limit) is not int or limit <= 0 or profile["max_length"] != limit or profile["role"] != role:
            raise ValueError("inconsistent role or sequence length")
        if profile["sha256"] != _checksums(directory):
            raise ValueError("engine or tokenizer checksum mismatch")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(
            f"Invalid {role} TensorRT export in {directory}. Re-run Stage 4 with export_to_trt=true. {error}"
        ) from error
    if max_length is not None and max_length != limit:
        raise ValueError(f"max_seq_len={max_length} conflicts with the exported trt_max_seq_len={limit}")
    # Embedding NIM 1.10.1 pads the batch to a multiple of 64 before its length check.
    if role == "embed" and limit % 64:
        raise ValueError("Embedding NIM requires trt_max_seq_len to be a multiple of 64. Re-export with that limit.")
    # NIM treats every file under NIM_CUSTOM_MODEL as part of the engine.
    helper = Path(__file__).with_name("start_trt_nim.py").resolve()
    return [
        "-v",
        f"{directory.resolve()}/model.plan:{mount}/model.plan:ro",
        "-v",
        f"{directory.resolve()}/tokenizer:/opt/recipe-tokenizer:ro",
        "-v",
        f"{helper}:/opt/start_trt_nim.py:ro",
    ]
