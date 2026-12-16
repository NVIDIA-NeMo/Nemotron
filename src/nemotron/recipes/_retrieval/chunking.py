# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pass Stage 0 preparation metadata to consumers without scanning their corpora."""

from __future__ import annotations

import json
import warnings
from pathlib import Path


def read_preparation(path: Path | None) -> dict:
    """Read only a named metadata file. Legacy datasets have no preparation metadata."""
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        warnings.warn(f"Cannot read chunk metadata from {path}: {error}", stacklevel=2)
        return {}
    if not isinstance(data, dict) or not isinstance(data.get("source_preparation"), dict):
        return {}
    return {key: data[key] for key in ("source_preparation", "chunk_statistics") if key in data}


def preparation_for(data_path: Path, *, manifest: Path | None = None) -> dict:
    """Resolve the Stage 0 manifest or the metadata next to a Stage 1 output."""
    if manifest is not None and manifest.name == "generation_result.json":
        return read_preparation(manifest)
    if not data_path.name:
        return {}
    return read_preparation(data_path.with_name(data_path.name + ".chunking.json"))


def record_preparation(data_path: Path, metadata: dict) -> None:
    """Keep metadata next to generated outputs, clearing stale settings on reuse."""
    if data_path.exists():
        sidecar = data_path.with_name(data_path.name + ".chunking.json")
        if metadata or sidecar.exists():
            sidecar.write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def warn_chunk_limits(
    metadata: dict,
    *,
    stage: str,
    tokenizer: str,
    setting: str,
    limit: int,
    pair: bool = False,
    model_setting: str = "base_model",
) -> None:
    """Warn about possible truncation, without loading models or tokenizing data."""
    policy = metadata.get("source_preparation", {})
    maximum = policy.get("max_tokens_per_chunk")
    if not isinstance(maximum, int):
        return
    if maximum > limit or (pair and maximum == limit):
        extra = " The combined limit must also accommodate the query and template." if pair else ""
        warnings.warn(
            f"{stage}: Stage 0 max_tokens_per_chunk={maximum} may cause truncation with {setting}={limit}.{extra}",
            stacklevel=2,
        )
    recorded = policy.get("tokenizer")
    if recorded and recorded != tokenizer:
        warnings.warn(
            f"{stage}: Stage 0 tokenizer={recorded!r} differs from {model_setting}={tokenizer!r}. "
            "The configured tokenizer sources may count tokens differently.",
            stacklevel=2,
        )
