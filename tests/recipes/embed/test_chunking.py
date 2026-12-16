# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline profile, migration and metadata contracts for retrieval preparation."""

import json
import warnings
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nemo_runspec.config.pydantic_loader import load_config
from nemotron.cli.bin.nemotron import app
from nemotron.recipes._retrieval.chunking import preparation_for, record_preparation, warn_chunk_limits
from nemotron.recipes.embed.sdg_manifest import write_generation_manifest
from nemotron.recipes.embed.stage0_sdg.data_prep import SDGConfig

RECIPES = Path(__file__).resolve().parents[3] / "src/nemotron/recipes"
LLAMA = "nvidia/llama-nemotron-embed-1b-v2"
NEMOTRON = "nvidia/Nemotron-3-Embed-1B-BF16"
NATIVE = "nvidia/Nemotron-3.5-Embed-1B-BF16"


@pytest.mark.parametrize(
    ("recipe", "profile", "tokenizer"),
    [
        ("embed", "nemotron-3", NEMOTRON),
        ("embed", "llama", LLAMA),
        ("rerank", "llama", LLAMA),
        ("embed", "nemotron-3.5", NATIVE),
    ],
)
def test_profile_and_dry_run(recipe, profile, tokenizer, monkeypatch):
    monkeypatch.delenv("NEMOTRON_3_5_EMBED_MODEL", raising=False)
    native = profile == "nemotron-3.5"
    overrides = ["source_directory.path=docs"] if native else []
    cfg = load_config(RECIPES / recipe / "stage0_sdg/config" / f"{profile}.yaml", overrides, SDGConfig)
    policy = cfg.source_directory if native else cfg
    assert policy.tokenizer == tokenizer
    assert policy.max_tokens_per_chunk == (1024 if native else 512)
    assert policy.chunk_strategy == "hierarchical" and policy.sentences_per_chunk is None
    assert policy.split_oversized_sentences and policy.reserved_tokens == 0
    assert policy.passage_prefix == (None if native else "passage: ")
    result = CliRunner().invoke(app, [recipe, "sdg", "-c", profile, "-d", *overrides])
    assert result.exit_code == 0, result.output
    assert "chunk_strategy='hierarchical'" in result.output
    assert f"max_tokens_per_chunk={policy.max_tokens_per_chunk}" in result.output
    assert tokenizer in result.output


def test_legacy_sentence_override_before_defaults():
    path = RECIPES / "embed/stage0_sdg/config/nemotron-3.yaml"
    for overrides in (
        ["sentences_per_chunk=5"],
        [
            "chunk_strategy=sentences",
            "sentences_per_chunk=5",
            "max_tokens_per_chunk=null",
            "split_oversized_sentences=false",
        ],
    ):
        cfg = load_config(path, overrides, SDGConfig)
        assert cfg.chunk_strategy == "sentences" and cfg.sentences_per_chunk == 5
        assert cfg.max_tokens_per_chunk is None and not cfg.split_oversized_sentences
    cfg = SDGConfig(chunk_strategy="hierarchical", sentences_per_chunk=5)
    assert cfg.max_tokens_per_chunk == 512 and cfg.sentences_per_chunk == 5


def test_alias_and_explicit_tokenizer(tmp_path):
    assert SDGConfig(mining_model="custom/model").tokenizer == "custom/model"
    assert SDGConfig(mining_model="custom/model", tokenizer=str(tmp_path)).tokenizer == str(tmp_path)
    cfg = SDGConfig(sdg_workflow="multimodal", source_directory=dict(path=tmp_path, text_chunking="none"))
    assert cfg.source_directory.chunk_strategy == "none"
    assert cfg.source_directory.max_tokens_per_chunk == 1024 and not cfg.source_directory.split_oversized_sentences
    with pytest.raises(ValueError, match="conflicts"):
        SDGConfig(chunk_strategy="hierarchical", text_chunking="sentences")
    with pytest.raises(ValueError, match="requires max_tokens"):
        SDGConfig(chunk_strategy="hierarchical", max_tokens_per_chunk=None)


def test_handoff_warns_from_metadata_only(tmp_path):
    output = tmp_path / "sdg.jsonl"
    output.write_text("unreadable as JSON")
    metadata = {
        "source_preparation": {"tokenizer": NEMOTRON, "max_tokens_per_chunk": 1024},
        "chunk_statistics": {"measured_chunks": 5},
    }
    manifest = write_generation_manifest(
        output_dir=tmp_path, output_path=output, dataset_name="test", preparation=metadata
    )
    assert preparation_for(output, manifest=manifest) == metadata
    for path in [tmp_path / "train.json", tmp_path / "eval_beir"]:
        if path.suffix:
            path.touch()
        else:
            path.mkdir()
        record_preparation(path, metadata)
        assert preparation_for(path) == metadata
        record_preparation(path, {})
        assert preparation_for(path) == {}
    with pytest.warns(UserWarning, match="Stage 1 mining.*passage_max_length=512"):
        warn_chunk_limits(
            metadata, stage="Stage 1 mining", tokenizer=NEMOTRON, setting="passage_max_length", limit=512
        )
    with pytest.warns(UserWarning, match="Stage 2 embed training.*tokenizer=.*base_model="):
        warn_chunk_limits(
            metadata, stage="Stage 2 embed training", tokenizer=LLAMA, setting="passage_max_length", limit=1024
        )
    with pytest.warns(UserWarning, match="Stage 3 rerank evaluation.*query and template"):
        warn_chunk_limits(
            metadata,
            stage="Stage 3 rerank evaluation",
            tokenizer=NEMOTRON,
            setting="max_length",
            limit=1024,
            pair=True,
        )
    manifest.write_text(json.dumps({"schema_version": 1}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for data in [preparation_for(output, manifest=manifest), metadata]:
            warn_chunk_limits(
                data, stage="Stage 3 embed evaluation", tokenizer=NEMOTRON, setting="max_length", limit=1024
            )


def test_pair_and_export_limits():
    import yaml

    for recipe, profile, limit in (("embed", "llama", 512), ("embed", "nemotron-3", 512), ("rerank", "llama", 1024)):
        config = yaml.safe_load((RECIPES / recipe / f"stage4_export/config/{profile}.yaml").read_text())
        assert config["trt_max_seq_len"] == limit
        assert config["export_to_trt"] is False
    for stage, key in (("stage2_finetune", "rerank_max_length"), ("stage3_eval", "max_length")):
        config = yaml.safe_load((RECIPES / "rerank" / stage / "config/llama.yaml").read_text())
        assert config[key] == 1024
