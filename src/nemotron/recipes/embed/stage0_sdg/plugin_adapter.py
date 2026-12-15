"""Translate the Nemotron SDG profile into the public retrieval SDG API."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from nemotron.recipes.embed.stage0_sdg.chunking import CHUNK_FIELDS

if TYPE_CHECKING:
    from data_designer_retrieval_sdg import GenerationPreviewResult, GenerationResult, GenerationRunConfig

    from nemotron.recipes.embed.stage0_sdg.data_prep import SDGConfig

RETRIEVAL_SDG_SCHEMA_VERSION = 1


def build_multimodal_config(cfg: SDGConfig):
    """Translate source records or directory preparation into the public producer."""
    from data_designer_retrieval_sdg.multimodal import ModelSettings, MultimodalSDGConfig
    from data_designer_retrieval_sdg.multimodal.source_models import SplitRatios

    if (cfg.sources_file is None) == (cfg.source_directory is None):
        raise ValueError("multimodal requires exactly one of sources_file or source_directory")
    endpoint = cfg.nvidia_api_base_url or "https://integrate.api.nvidia.com/v1"
    reserved = {
        "sources_file",
        "source_directory",
        "contexts_file",
        "output_dir",
        "dataset_id",
        "generator",
        "judge",
        "concurrency",
        "batch_size",
        "max_units_per_context",
        "seed",
        "ratios",
        "resume",
    }
    if reserved.intersection(cfg.sdg_options):
        raise ValueError(
            f"sdg_options cannot override recipe-owned fields: {sorted(reserved.intersection(cfg.sdg_options))}"
        )
    source_directory = None
    if cfg.source_directory is not None:
        source_directory = cfg.source_directory.model_dump()
        source_directory["path"] = cfg.source_directory.path.resolve()
    return MultimodalSDGConfig(
        sources_file=cfg.sources_file.resolve() if cfg.sources_file is not None else None,
        source_directory=source_directory,
        contexts_file=cfg.contexts_file.resolve() if cfg.contexts_file else None,
        output_dir=cfg.output_dir.resolve() / "multimodal",
        dataset_id=cfg.corpus_id,
        generator=ModelSettings.model_validate(
            {
                "model": cfg.sdg_generator_model,
                "endpoint": endpoint,
                "credential_env": cfg.sdg_credential_env,
                **cfg.sdg_generator_options,
            }
        ),
        # Producer-owned stage overrides can use sdg_options.judges.
        judge=ModelSettings.model_validate(
            {
                "model": cfg.sdg_judge_model,
                "endpoint": endpoint,
                "credential_env": cfg.sdg_credential_env,
                **cfg.sdg_judge_options,
            }
        ),
        concurrency=cfg.max_parallel_requests_for_gen or 8,
        batch_size=cfg.sdg_batch_size,
        max_units_per_context=cfg.sdg_max_units_per_context,
        seed=cfg.export_seed,
        ratios=SplitRatios(
            train=cfg.export_train_ratio,
            validation=cfg.export_validation_ratio,
            evaluation=1 - cfg.export_train_ratio - cfg.export_validation_ratio,
        ),
        resume=cfg.resume != "never",
        **cfg.sdg_options,
    )


def execute_multimodal(cfg: SDGConfig) -> Path:
    """Run public SDG and publish the recipe handoff."""
    import json
    import os

    from data_designer_retrieval_sdg.multimodal import run_multimodal_sdg

    from nemotron.recipes._retrieval.chunking import read_preparation
    from nemotron.recipes.embed.sdg_manifest import write_generation_manifest

    config = build_multimodal_config(cfg)
    if cfg.nvidia_api_key is not None:
        raise ValueError("multimodal accepts credentials through sdg_credential_env only, not inline config")
    for model in (config.generator, *config.active_judges().values()):
        if not os.environ.get(model.credential_env):
            raise ValueError(f"Set the credential environment variable {model.credential_env}")
    handoff = run_multimodal_sdg(config)
    bundle = handoff.parent
    output = bundle / "source_records.jsonl"
    target = cfg.output_dir.resolve() / "generation_result.json"
    if target.exists():
        existing = json.loads(target.read_text())
        if (target.parent / existing["portable_bundle_manifest"]).resolve() != bundle / "run_manifest.json":
            raise ValueError("Existing Stage 0 handoff points to a different run; use a new output directory")
    write_generation_manifest(
        output_dir=cfg.output_dir,
        output_path=output,
        dataset_name=cfg.corpus_id,
        portable_bundle=bundle,
        preparation=read_preparation(config.output_dir / "inputs/source_manifest.json")
        if config.source_directory
        else None,
    )
    print(f"Generic multimodal SDG completed: {target}")
    return output


def build_generation_config(cfg: SDGConfig, corpus_dir: Path) -> tuple[GenerationRunConfig, tuple[str, ...]]:
    """Build the plugin's complete typed generation config from a recipe profile."""
    from data_designer_retrieval_sdg import (
        DocumentChunkerSeedSource,
        GenerationPipelineConfig,
        GenerationRunConfig,
        build_model_providers,
    )

    file_extensions = (
        [extension.strip() for extension in cfg.file_extensions.split(",") if extension.strip()]
        if cfg.file_extensions
        else [".txt", ".md", ".text", ""]
    )
    seed_source = DocumentChunkerSeedSource(
        path=str(corpus_dir),
        file_pattern="*",
        recursive=True,
        file_extensions=file_extensions,
        min_text_length=cfg.min_text_length,
        **cfg.model_dump(include=set(CHUNK_FIELDS)),
        num_sections=cfg.num_sections,
        num_files=cfg.num_files,
        multi_doc=cfg.multi_doc,
        bundle_size=cfg.bundle_size,
        bundle_strategy=cfg.bundle_strategy,
        max_docs_per_bundle=cfg.max_docs_per_bundle,
        multi_doc_manifest=cfg.multi_doc_manifest,
    )
    pipeline = GenerationPipelineConfig(
        max_artifacts_per_type=cfg.max_artifacts_per_type,
        num_pairs=cfg.num_pairs,
        query_counts=cfg.query_counts,
        min_hops=cfg.min_hops,
        max_hops=cfg.max_hops,
        reasoning_counts=cfg.reasoning_counts,
        min_complexity=cfg.min_complexity,
        similarity_threshold=cfg.similarity_threshold,
        max_parallel_requests_for_gen=cfg.max_parallel_requests_for_gen,
        artifact_extraction_model=cfg.artifact_extraction_model,
        artifact_extraction_provider=cfg.artifact_extraction_provider,
        qa_generation_model=cfg.qa_generation_model,
        qa_generation_provider=cfg.qa_generation_provider,
        quality_judge_model=cfg.quality_judge_model,
        quality_judge_provider=cfg.quality_judge_provider,
        embed_model=cfg.embed_model,
        embed_provider=cfg.embed_provider,
    )

    model_providers = None
    environment_variables = ["NVIDIA_API_KEY"]
    if cfg.nvidia_api_base_url:
        model_providers, _ = build_model_providers(
            custom_provider_endpoint=cfg.nvidia_api_base_url,
            custom_provider_name="nvidia",
            custom_provider_type="openai",
            custom_provider_api_key="NVIDIA_API_KEY",
            custom_provider_fields={"endpoint", "name", "provider_type", "api_key"},
        )
        if "nvidia_api_base_url" not in cfg.model_fields_set:
            environment_variables.append("NVIDIA_API_BASE_URL")

    return (
        GenerationRunConfig(
            schema_version=RETRIEVAL_SDG_SCHEMA_VERSION,
            seed_source=seed_source,
            output_dir=cfg.output_dir.resolve(),
            artifact_path=cfg.artifact_path.resolve(),
            dataset_name=cfg.dataset_name or cfg.corpus_id,
            buffer_size=cfg.buffer_size,
            resume=cfg.resume,
            model_providers=model_providers,
            pipeline=pipeline,
            log_level=cfg.log_level,
        ),
        tuple(environment_variables),
    )


def execute_generation(
    cfg: SDGConfig,
    corpus_dir: Path,
) -> GenerationResult | GenerationPreviewResult:
    """Invoke the installed plugin after translating the recipe configuration."""
    from data_designer_retrieval_sdg import preview_generation, run_generation

    config, environment_variables = build_generation_config(cfg, corpus_dir)
    if cfg.preview:
        return preview_generation(config)
    return run_generation(config, environment_variables=environment_variables)
