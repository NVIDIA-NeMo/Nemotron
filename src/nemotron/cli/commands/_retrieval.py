# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Profile selection shared by the embed and rerank commands."""

from pathlib import Path

import typer

from nemo_runspec.config import find_config_file
from nemo_runspec.recipe_typer import RecipeMeta

DEFAULT_PROFILE = "nemotron-3.5"


def validate_stage_config(meta: RecipeMeta, config: str | None) -> None:
    """Resolve against the command's configs, including rerank's shared scripts."""
    stage = meta.name.split("/")[-1]
    profile = config or meta.default_config
    try:
        find_config_file(profile, Path(meta.config_dir))
    except FileNotFoundError as exc:
        message = str(exc)
        if profile == "nemotron-3.5":
            if stage == "export":
                message = "Nemotron 3.5 deploys directly. Run deploy separately or use -c llama for export."
            elif meta.name in {"rerank/sdg", "rerank/prep"}:
                message = f"Use embed {stage} for Nemotron 3.5 data or select -c llama for rerank {stage}."
        raise typer.BadParameter(f"{stage}: {message}", param_hint="-c/--config") from exc
