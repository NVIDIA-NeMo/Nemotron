# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve recipe profiles before invoking the retrieval SDG plugin."""

from __future__ import annotations

import os
from typing import Any

TEXT_MINER = "nvidia/Nemotron-3-Embed-1B-BF16"
MULTIMODAL_MINER = "nvidia/Nemotron-3.5-Embed-1B-BF16"
CHUNK_FIELDS = (
    "chunk_strategy",
    "sentences_per_chunk",
    "max_tokens_per_chunk",
    "tokenizer",
    "reserved_tokens",
    "split_oversized_sentences",
    "passage_prefix",
)


def resolve_chunk_settings(values: dict[str, Any]) -> dict[str, Any]:
    """Fill only absent fields after YAML and command-line overrides have merged."""
    values = dict(values)
    directory = values.get("sdg_workflow") == "multimodal"
    if directory and not isinstance(values.get("source_directory"), dict):
        return values  # Explicit source records already have their own boundaries.
    options = dict(values["source_directory"]) if directory else values
    legacy = options.pop("text_chunking", None)
    strategy = options.get("chunk_strategy")
    if legacy and legacy not in ("sentences", "none"):
        raise ValueError("text_chunking must be sentences or none")
    if legacy and strategy and strategy != legacy:
        raise ValueError("text_chunking conflicts with chunk_strategy")

    # An old sentence count must never acquire a hidden 512-token limit.
    if not strategy:
        old_style = options.get("sentences_per_chunk") is not None and "max_tokens_per_chunk" not in options
        uncapped = "max_tokens_per_chunk" in options and options["max_tokens_per_chunk"] is None
        strategy = legacy or ("sentences" if old_style or uncapped else "hierarchical")
    options["chunk_strategy"] = strategy
    default_max = 1024 if directory else (512 if strategy == "hierarchical" else None)
    options.setdefault("max_tokens_per_chunk", default_max)
    if strategy == "hierarchical" and options["max_tokens_per_chunk"] is None:
        raise ValueError("hierarchical chunking requires max_tokens_per_chunk")
    default_sentences = (
        5 if strategy == "sentences" and not directory and options["max_tokens_per_chunk"] is None else None
    )
    options.setdefault("sentences_per_chunk", default_sentences)
    options.setdefault("reserved_tokens", 0)
    options.setdefault("split_oversized_sentences", strategy == "hierarchical")
    options.setdefault("passage_prefix", None if directory else "passage: ")
    if options.get("tokenizer", "auto") == "auto":
        default_miner = os.getenv("NEMOTRON_3_5_EMBED_MODEL", MULTIMODAL_MINER) if directory else TEXT_MINER
        options["tokenizer"] = values.get("mining_model") or default_miner
    if directory:
        values["source_directory"] = options
    return values


def describe_chunking(values: dict[str, Any]) -> str:
    """Describe the resolved policy without loading tokenizers in the base CLI."""
    resolved = resolve_chunk_settings(values)
    if resolved.get("sdg_workflow") == "multimodal":
        if not resolved.get("source_directory"):
            return "Explicit records retain their boundaries."
        resolved = resolved["source_directory"]
    settings = " ".join(f"{key}={resolved[key]!r}" for key in CHUNK_FIELDS)
    if resolved.get("passage_prefix") is None and resolved.get("max_tokens_per_chunk"):
        settings += " (inherits checkpoint prompts.document)"
    return settings
