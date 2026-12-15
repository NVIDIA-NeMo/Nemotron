#!/usr/bin/env python3
# /// script
# [tool.runspec]
# schema = "1"
# docs = "https://raw.githubusercontent.com/NVIDIA-NeMo/Nemotron/main/docs/runspec/v1/spec.md"
# name = "embed/prep"
# image = "nvcr.io/nvidia/pytorch:25.12-py3"
# setup = "PyTorch pre-installed. Stage dependencies resolved via UV at runtime."
#
# [tool.runspec.run]
# launch = "direct"
#
# [tool.runspec.config]
# dir = "./config"
# default = "nemotron-3.5"
#
# [tool.runspec.resources]
# nodes = 1
# gpus_per_node = 1
# ///

# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Data Preparation for embedding fine-tuning.

Prepares training data from SDG output:
1. Convert to BEIR format (train/val/test split)
2. Mine hard negatives using base embedding model
3. Unroll multi-hop positives

Usage:
    # With the Nemotron 3 config
    nemotron embed prep -c nemotron-3

    # With custom config
    nemotron embed prep -c /path/to/config.yaml

    # With CLI overrides
    nemotron embed prep -c nemotron-3 sdg_input_path=/path/to/sdg
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlparse

from pydantic import ConfigDict, Field, model_validator

from nemo_runspec.config.pydantic_loader import RecipeSettings, load_config, parse_config_and_overrides

if TYPE_CHECKING:
    from data_designer_retrieval_sdg import ConversionResult

STAGE_PATH = Path(__file__).parent
DEFAULT_CONFIG_PATH = STAGE_PATH / "config" / "nemotron-3.5.yaml"

# Use NEMO_RUN_DIR for output when running via nemo-run
_OUTPUT_BASE = Path(os.environ.get("NEMO_RUN_DIR", "."))


class DataPrepConfig(RecipeSettings):
    """Data Preparation configuration.

    Converts SDG output to training format, mines hard negatives,
    and unrolls multi-hop positives.
    """

    model_config = ConfigDict(extra="forbid")

    artifact_root: Path = Field(
        default_factory=lambda: _OUTPUT_BASE / "output/embed/nemotron-3-1b",
        description="Root directory for this model profile's pipeline artifacts.",
    )

    corpus_id: str = Field(default="nv_pp_random", description="Corpus identifier (used for output naming).")
    sdg_input_path: Path | None = Field(
        default_factory=lambda data: data["artifact_root"] / "stage0_sdg/generation_result.json",
        description="Stage 0 generation-result manifest, exact SDG output file, or explicit legacy input path.",
    )
    train_input_file: Path | None = Field(
        default=None, description="Path to pre-converted training file (skips SDG conversion)."
    )
    retrieval_view: Literal["text", "image", "image_and_text", "mixed"] | None = Field(
        default=None,
        description=(
            "Select a portable Stage 0 view, preserving its splits and quality decisions; skips legacy conversion."
        ),
    )
    output_dir: Path = Field(
        default_factory=lambda data: data["artifact_root"] / "stage1_data_prep",
        description="Output directory for prepared training data.",
    )
    artifact_recipe: Literal["embed", "rerank"] = Field(
        default="embed",
        description="Recipe namespace for the saved data artifact.",
    )

    # Model for hard negative mining
    base_model: str = Field(
        default="nvidia/Nemotron-3-Embed-1B-BF16", description="Base embedding model for hard negative mining."
    )
    model_family: Literal["text", "nemotron_3_5"] = Field(
        default="text", description="Native mining processor family; match the fine-tuning model family."
    )
    image_longest_edge: int | None = Field(
        default=1284, gt=0, description="Longest image edge for native multimodal mining; match fine-tuning."
    )
    use_text_in_document: bool = Field(
        default=True, description="Include source text in native multimodal document inputs."
    )
    trust_remote_code: bool = Field(
        default=True,
        description="Allow Hugging Face custom model code while loading the embedding model.",
    )
    tokenizer_force_default: bool = Field(
        default=False,
        description="Use AutoModel's Hugging Face tokenizer wrapper instead of model-type registry dispatch.",
    )

    # Quality filtering
    quality_threshold: float = Field(
        default=7.0, ge=0, le=10, description="Minimum quality score for Q&A pairs (0-10 scale)."
    )

    # Train/val/test split ratios
    train_ratio: float = Field(default=0.8, gt=0, lt=1, description="Fraction of data for training.")
    val_ratio: float = Field(default=0.0, ge=0, lt=1, description="Fraction of data for validation.")
    test_ratio: float = Field(default=0.2, ge=0, lt=1, description="Fraction of data for testing.")
    conversion_seed: int = Field(default=42, description="Random seed for deterministic conversion splits.")
    max_pos_docs: int = Field(default=5, gt=0, description="Maximum positive documents per query.")
    use_group_id_in_eval: bool = Field(default=False, description="Use stable group IDs in BEIR evaluation qrels.")
    split_strategy: Literal["random", "dedupped", "cluster"] = Field(
        default="random",
        description="Conversion split strategy.",
    )
    groups_json: list[Path] | None = Field(
        default=None,
        description="Optional deduplication-group files used by dedupped or cluster splitting.",
    )

    @model_validator(mode="after")
    def _check_ratios_sum_to_one(self):
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total}")
        if self.split_strategy != "random" and not self.groups_json:
            raise ValueError(f"groups_json is required when split_strategy={self.split_strategy}")
        return self

    # Hard negative mining settings
    attn_implementation: Literal["sdpa", "flash_attention_2", "eager"] = Field(
        default="sdpa", description="Attention implementation (sdpa, flash_attention_2, eager)."
    )
    hard_negatives_to_mine: int = Field(default=5, gt=0, description="Number of hard negatives to mine per query.")
    hard_neg_margin: float = Field(default=0.95, gt=0, le=1, description="Margin for hard negative selection.")
    mining_batch_size: int = Field(default=128, gt=0, description="Batch size for mining.")
    query_embedding_batch_size: int = Field(
        default=16, gt=0, description="Native mining query-encoding batch size, independent of similarity search."
    )
    document_embedding_batch_size: int = Field(
        default=16, gt=0, description="Native mining document-encoding batch size; bound image encoder memory."
    )
    query_max_length: int = Field(default=512, gt=0, description="Maximum query length for tokenization.")
    passage_max_length: int = Field(default=512, gt=0, description="Maximum passage length for tokenization.")
    query_prefix: str | None = Field(default="query: ", description="Prefix for query inputs during mining.")
    passage_prefix: str | None = Field(default="passage: ", description="Prefix for passage inputs during mining.")
    mining_backend: Literal["automodel", "vllm"] = Field(
        default="automodel", description="Hard-negative mining implementation."
    )
    mining_api_url: str = Field(default="http://127.0.0.1:8000", description="vLLM server URL for mining.")
    mining_api_model: str | None = Field(default=None, description="Served vLLM model name; defaults to base_model.")
    mining_api_truncate: Literal["NONE", "START", "END"] | None = Field(
        default=None,
        description="Optional Cohere truncation policy for vLLM; None preserves the server default.",
    )
    mining_embedding_dimension: int | None = Field(default=None, gt=0, description="Expected endpoint vector size.")
    mining_use_images: bool = Field(
        default=True, description="Include corpus images when mining multimodal documents."
    )

    @model_validator(mode="after")
    def _check_api_truncation(self):
        if (
            self.model_family == "nemotron_3_5"
            and self.mining_backend == "automodel"
            and self.attn_implementation == "flash_attention_2"
        ):
            raise ValueError("Multimodal Flash Attention 2 is unsupported with Transformers 5.18.0; use sdpa or eager")
        if self.mining_api_truncate is not None and self.mining_backend != "vllm":
            raise ValueError("mining_api_truncate requires mining_backend=vllm")
        return self

    @model_validator(mode="after")
    def _check_input_source(self):
        if self.retrieval_view is not None and self.train_input_file is not None:
            raise ValueError("retrieval_view applies to an SDG manifest, not train_input_file")
        if self.sdg_input_path and self.train_input_file:
            raise ValueError(
                "sdg_input_path and train_input_file are mutually exclusive. "
                "Set sdg_input_path to convert from SDG output, or "
                "train_input_file to use a pre-converted training file."
            )
        if not self.sdg_input_path and not self.train_input_file:
            raise ValueError("One of sdg_input_path or train_input_file must be set.")
        return self


def run_convert(cfg: DataPrepConfig) -> ConversionResult:
    """Convert SDG output to training format.

    Returns:
        Plugin result containing generated paths and counts.
    """
    from nemotron.recipes.embed.stage1_data_prep.plugin_adapter import execute_conversion

    print("Converting SDG output to training format...")
    return execute_conversion(cfg)


def _rebase_mined_corpus_path(train_file: Path, output_file: Path) -> None:
    """Keep a mined output's relative corpus reference anchored to its input.

    Args:
        train_file: Input training JSON whose directory owns the original reference.
        output_file: Mined training JSON written into a potentially different directory.
    """
    payload = json.loads(output_file.read_text())
    corpus = payload.get("corpus")
    corpus_path = corpus.get("path") if isinstance(corpus, dict) else None
    if (
        not isinstance(corpus_path, str)
        or not corpus_path
        or Path(corpus_path).is_absolute()
        or urlparse(corpus_path).scheme
    ):
        return

    corpus["path"] = os.path.relpath(train_file.parent / corpus_path, output_file.parent)
    temporary_file = output_file.with_suffix(f"{output_file.suffix}.tmp")
    temporary_file.write_text(json.dumps(payload, indent=2) + "\n")
    temporary_file.replace(output_file)


def _record_native_vl_mining(output_file: Path, cfg: DataPrepConfig) -> None:
    """Record successful native mining without promoting candidates to judgements."""
    payload = json.loads(output_file.read_text())
    for index, record in enumerate(payload["data"]):
        negatives = record.get("neg_doc", [])
        if len(negatives) < cfg.hard_negatives_to_mine:
            raise ValueError(f"Native mining record {index} has too few negatives")
        for negative in negatives:
            score = negative.get("score")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError(f"Native mining record {index} has no finite negative score")
        record["negative_mining_performed"] = True
    payload.setdefault("mining", {}).update(
        {
            "backend": "automodel",
            "model": cfg.base_model,
            "hard_negatives_to_mine": cfg.hard_negatives_to_mine,
            "hard_neg_margin": cfg.hard_neg_margin,
            "relevance_semantics": "retrieval-mined candidates remain unjudged",
        }
    )
    temporary_file = output_file.with_suffix(f"{output_file.suffix}.tmp")
    temporary_file.write_text(json.dumps(payload, indent=2) + "\n")
    temporary_file.replace(output_file)


def run_mining(cfg: DataPrepConfig, train_file: Path) -> Path:
    """Mine hard negatives using base embedding model.

    Returns:
        Path to mined training file.
    """
    mining_script = STAGE_PATH / "scripts" / "mine_hard_negatives.py"
    mining_config = STAGE_PATH / "scripts" / "mining_config.yaml"
    output_file = cfg.output_dir / "train_mined.automodel.json"
    if cfg.mining_backend == "vllm":
        from nemotron.recipes.embed.stage1_data_prep.mining import mine_vllm_hard_negatives

        print("\nMining multimodal hard negatives through vLLM...")
        return mine_vllm_hard_negatives(
            train_file,
            output_file,
            api_url=cfg.mining_api_url,
            model=cfg.mining_api_model or cfg.base_model,
            batch_size=cfg.mining_batch_size,
            hard_negatives_to_mine=cfg.hard_negatives_to_mine,
            hard_neg_margin=cfg.hard_neg_margin,
            expected_dimension=cfg.mining_embedding_dimension,
            use_images=cfg.mining_use_images,
            use_text_in_document=cfg.use_text_in_document,
            api_truncate=cfg.mining_api_truncate,
        )
    cache_dir = cfg.output_dir / "cache_embeddings"

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        "gpu",
        str(mining_script),
        "--config",
        str(mining_config),
        "--mining.model_name_or_path",
        cfg.base_model,
        "--mining.train_qa_file_path",
        str(train_file),
        "--mining.train_file_output_path",
        str(output_file),
        "--mining.cache_embeddings_dir",
        str(cache_dir),
        "--mining.hard_neg_margin",
        str(cfg.hard_neg_margin),
        "--mining.hard_negatives_to_mine",
        str(cfg.hard_negatives_to_mine),
        "--mining.mining_batch_size",
        str(cfg.mining_batch_size),
        "--mining.query_embedding_batch_size",
        str(cfg.query_embedding_batch_size),
        "--mining.document_embedding_batch_size",
        str(cfg.document_embedding_batch_size),
        "--mining.query_max_length",
        str(cfg.query_max_length),
        "--mining.passage_max_length",
        str(cfg.passage_max_length),
        "--mining.attn_implementation",
        cfg.attn_implementation,
        "--mining.trust_remote_code",
        str(cfg.trust_remote_code).lower(),
        "--mining.tokenizer_force_default",
        str(cfg.tokenizer_force_default).lower(),
        "--mining.add_bos_token",
        "true",
        "--mining.add_eos_token",
        "false",
    ]

    for field, value in (("query_prefix", cfg.query_prefix), ("passage_prefix", cfg.passage_prefix)):
        if value is not None:
            cmd.extend([f"--mining.{field}", value])

    if cfg.model_family == "nemotron_3_5":
        multimodal_options: list[tuple[str, str | int | bool | None]] = [
            ("_target_", "nemotron.recipes.embed.mining_encoder.CheckpointMiningEncoderConfig"),
            ("q_max_length", cfg.query_max_length),
            ("p_max_length", cfg.passage_max_length),
            ("query_prefix", None if cfg.query_prefix is None else cfg.query_prefix.removesuffix(" ")),
            ("passage_prefix", None if cfg.passage_prefix is None else cfg.passage_prefix.removesuffix(" ")),
            ("image_longest_edge", cfg.image_longest_edge),
            ("use_images", cfg.mining_use_images),
            ("use_text_in_document", cfg.use_text_in_document),
        ]
        for field, value in multimodal_options:
            if value is not None:
                rendered_value = str(value).lower() if isinstance(value, bool) else str(value)
                cmd.extend([f"--mining.multimodal_encoder.{field}", rendered_value])

    print("\n⛏️  Mining hard negatives...")
    print(f"   Using model: {cfg.base_model}")

    result = subprocess.run(cmd, stdout=None, stderr=subprocess.PIPE, text=True)

    if result.returncode != 0:
        print(f"Error: mining script failed with return code {result.returncode}")
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)

    _rebase_mined_corpus_path(train_file, output_file)
    if cfg.model_family == "nemotron_3_5":
        _record_native_vl_mining(output_file, cfg)
    return output_file


def run_unroll(cfg: DataPrepConfig) -> Path:
    """Unroll multi-hop positives.

    Returns:
        Path to final training file.
    """
    unroll_script = STAGE_PATH / "scripts" / "unroll_pos_docs.py"

    mined_file = cfg.output_dir / "train_mined.automodel.json"

    cmd = [
        sys.executable,
        str(unroll_script),
        str(mined_file),
    ]

    print("\n🔄 Unrolling multi-positive training examples...")

    result = subprocess.run(cmd, stdout=None, stderr=subprocess.PIPE, text=True)

    if result.returncode != 0:
        print(f"Error: unroll script failed with return code {result.returncode}")
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        sys.exit(result.returncode)

    return cfg.output_dir / "train_mined.automodel_unrolled.json"


def run_data_prep(cfg: DataPrepConfig) -> Path:
    """Run full data preparation pipeline.

    Args:
        cfg: Data prep configuration.

    Returns:
        Path to final training data file.
    """
    from nemotron.recipes._retrieval.chunking import preparation_for, record_preparation, warn_chunk_limits

    configured_sdg_input = cfg.sdg_input_path
    evaluation_dir = cfg.output_dir / "eval_beir"
    if configured_sdg_input and cfg.retrieval_view is not None:
        from nemotron.recipes.embed.sdg_manifest import resolve_portable_training_input

        train_input = resolve_portable_training_input(configured_sdg_input, cfg.retrieval_view)
        evaluation_dir = train_input.parents[2] / "synthetic_eval" / cfg.retrieval_view
        cfg = cfg.model_copy(update={"sdg_input_path": None, "train_input_file": train_input})
    elif configured_sdg_input:
        from nemotron.recipes.embed.sdg_manifest import resolve_generation_input

        try:
            resolved_sdg_input = resolve_generation_input(configured_sdg_input)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            print(
                "       Please run stage0_sdg first, or provide an explicit sdg_input_path.",
                file=sys.stderr,
            )
            sys.exit(1)
        cfg = cfg.model_copy(update={"sdg_input_path": resolved_sdg_input})

    print("📋 Data Preparation Pipeline")
    print("=" * 60)
    print(f"Corpus ID:      {cfg.corpus_id}")
    if cfg.sdg_input_path:
        if configured_sdg_input != cfg.sdg_input_path:
            print(f"SDG Handoff:    {configured_sdg_input}")
        print(f"SDG Input:      {cfg.sdg_input_path}")
    else:
        print(f"Train Input:    {cfg.train_input_file}")
    print(f"Output Dir:     {cfg.output_dir}")
    print(f"Base Model:     {cfg.base_model}")
    print("=" * 60)
    print()

    # Step 1: Convert SDG output, or use pre-converted training file
    if cfg.train_input_file:
        if not cfg.train_input_file.exists():
            print(f"Error: train_input_file not found: {cfg.train_input_file}", file=sys.stderr)
            sys.exit(1)
        train_file = cfg.train_input_file
        print(f"⏭️  Skipping conversion (using train_input_file: {train_file})")
    else:
        if not cfg.sdg_input_path.exists():
            print(f"Error: SDG input path not found: {cfg.sdg_input_path}", file=sys.stderr)
            print("       Please run stage0_sdg first, or provide train_input_file.", file=sys.stderr)
            sys.exit(1)
        conversion_result = run_convert(cfg)
        if conversion_result.train_file is None:
            raise RuntimeError("Retrieval SDG conversion did not produce a training file")
        train_file = conversion_result.train_file

    metadata = preparation_for(train_file, manifest=configured_sdg_input)
    api_model = cfg.mining_api_model if cfg.mining_backend == "vllm" else None
    warn_chunk_limits(
        metadata,
        stage="Stage 1 mining",
        tokenizer=api_model or cfg.base_model,
        model_setting="mining_api_model" if api_model else "base_model",
        setting="passage_max_length",
        limit=cfg.passage_max_length,
    )
    # Step 2: Mine hard negatives
    run_mining(cfg, train_file)

    # Step 3: Unroll
    final_file = run_unroll(cfg)
    record_preparation(final_file, metadata)
    if cfg.train_input_file is None:
        # Portable views use their original Stage 0 manifest and remain read-only.
        record_preparation(evaluation_dir, metadata)

    # Check eval set size (defaults for artifact metadata)
    eval_query_count = 0
    train_count = 0
    eval_queries_path = evaluation_dir / "queries.jsonl"
    if eval_queries_path.exists():
        with open(eval_queries_path) as f:
            eval_query_count = sum(1 for _ in f)
        if eval_query_count < 50:
            print(f"\nWarning: Eval set has only {eval_query_count} queries (recommended: 50+).", file=sys.stderr)
            print("         Small eval sets produce noisy metrics. Consider:", file=sys.stderr)
            print("         - Adding more documents to your corpus", file=sys.stderr)
            print("         - Increasing num_pairs in SDG config", file=sys.stderr)
            print(f"         - Increasing test_ratio (currently {cfg.test_ratio})", file=sys.stderr)
        else:
            print(f"\n   Eval queries: {eval_query_count}")

    # Check training set size
    if final_file.exists():
        with open(final_file) as f:
            train_data = json.load(f)
        train_count = len(train_data.get("data", []))
        print(f"   Training examples: {train_count}")
        if train_count < 100:
            print(f"\nWarning: Only {train_count} training examples.", file=sys.stderr)
            print("         Consider adding more documents or increasing num_pairs in SDG config.", file=sys.stderr)

    print("\nData preparation complete!")
    print(f"   Training data: {final_file}")
    print(f"   Eval data:     {evaluation_dir}")

    # Save artifact (registers with artifact registry if kit.init() was called)
    try:
        if cfg.artifact_recipe == "rerank":
            from nemotron.kit.artifacts.rerank import RerankDataArtifact as DataArtifact

            artifact_name = "rerank/data"
        else:
            from nemotron.kit.artifacts.embed import EmbedDataArtifact as DataArtifact

            artifact_name = "embed/data"

        artifact = DataArtifact(
            path=cfg.output_dir,
            training_examples=train_count,
            eval_queries=eval_query_count,
            base_model=cfg.base_model,
            quality_threshold=cfg.quality_threshold,
            hard_negatives_per_query=cfg.hard_negatives_to_mine,
        )
        artifact.save(name=artifact_name)
    except Exception:
        pass  # Artifact save is best-effort — don't break the pipeline

    return final_file


def main(cfg: DataPrepConfig | None = None) -> Path:
    """Entry point for data preparation.

    Args:
        cfg: Config from CLI framework, or None when run directly as script.

    Returns:
        Path to final training data file.
    """
    if cfg is None:
        # Called directly as script - parse config ourselves
        config_path, cli_overrides = parse_config_and_overrides(default_config=DEFAULT_CONFIG_PATH)

        try:
            cfg = load_config(config_path, cli_overrides, DataPrepConfig)
        except FileNotFoundError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    return run_data_prep(cfg)


if __name__ == "__main__":
    main()
