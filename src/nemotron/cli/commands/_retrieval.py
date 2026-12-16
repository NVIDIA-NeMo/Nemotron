# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profile selection shared by the embed and rerank commands."""

import argparse
from pathlib import Path

import typer
from omegaconf import DictConfig

from nemo_runspec.config import apply_dotlist_overrides, find_config_file, load_config
from nemo_runspec.recipe_config import RecipeConfig
from nemo_runspec.recipe_typer import RecipeMeta

DEFAULT_PROFILE = "nemotron-3.5"


def validate_stage_config(meta: RecipeMeta, config: str | None) -> Path:
    """Resolve against the command's configs, including rerank's shared scripts."""
    stage = meta.name.split("/")[-1]
    profile = config or meta.default_config
    try:
        return find_config_file(profile, Path(meta.config_dir))
    except FileNotFoundError as exc:
        message = str(exc)
        if profile == "nemotron-3.5" and stage == "export":
            message = "Nemotron 3.5 deploys directly. Run deploy separately or use -c llama for export."
        raise typer.BadParameter(f"{stage}: {message}", param_hint="-c/--config") from exc


# These stages select a local VL environment that their remote containers lack.
_LOCAL_35_STAGES = {"embed/prep", "embed/finetune", "embed/eval", "rerank/prep", "rerank/eval"}


def validate_execution_mode(meta: RecipeMeta, options: RecipeConfig, config: DictConfig | None = None) -> None:
    """Reject unsupported execution before looking up an environment or submitting work."""
    if options.mode == "local":
        return
    if meta.name.endswith("/deploy"):
        typer.echo(f"Error: {meta.name} requires local execution. Omit --run and --batch.", err=True)
        raise typer.Exit(1)
    if meta.name not in _LOCAL_35_STAGES or config is None:
        return

    # Script flags take precedence over the YAML and dotlist values.
    family = config.get("model_family")
    if options.passthrough:
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--model_family", "--model-family", default=family)
        args, _ = parser.parse_known_args(options.passthrough)
        family = args.model_family
    if family == "nemotron_3_5":
        stage = meta.name.split("/")[-1]
        raise typer.BadParameter(f"Nemotron 3.5 {stage} requires local execution. Omit --run and --batch.")


def validate_pipeline(
    stages: dict[str, RecipeMeta],
    options: RecipeConfig,
    stage_overrides: dict[str, list[str]],
    global_overrides: list[str],
) -> None:
    """Validate the full stage range before previewing or starting the first stage."""
    paths = {stage: validate_stage_config(meta, options.config) for stage, meta in stages.items()}
    if options.mode == "local":
        return
    for stage, meta in stages.items():
        config = None
        if meta.name in _LOCAL_35_STAGES:
            overrides = global_overrides + stage_overrides.get(stage, [])
            config = apply_dotlist_overrides(load_config(paths[stage]), overrides)
        validate_execution_mode(meta, options, config)
