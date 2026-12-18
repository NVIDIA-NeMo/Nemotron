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

"""Export command implementation.

Exports reranking models to ONNX and TensorRT for optimized inference.
"""

from __future__ import annotations

from pathlib import Path

import typer

from nemo_runspec import parse as parse_runspec
from nemo_runspec.config import (
    build_job_config,
    extract_train_config,
    generate_job_dir,
    parse_config,
    save_configs,
)
from nemo_runspec.display import display_job_config, display_job_submission
from nemo_runspec.env import parse_env
from nemo_runspec.execution import build_env_vars
from nemo_runspec.recipe_config import RecipeConfig, parse_recipe_config
from nemo_runspec.recipe_typer import RecipeMeta
from nemotron.cli.commands._retrieval import DEFAULT_PROFILE, validate_stage_config
from nemotron.recipes.rerank.stage4_export.export import ExportConfig

SCRIPT_PATH = "src/nemotron/recipes/rerank/stage4_export/export.py"
SCRIPT_REMOTE = "src/nemotron/recipes/rerank/stage4_export/run_uv.py"
SPEC = parse_runspec(SCRIPT_PATH)

META = RecipeMeta(
    name=SPEC.name,
    script_path=SCRIPT_PATH,
    config_dir=str(SPEC.config_dir),
    config_model=ExportConfig,
    default_config=DEFAULT_PROFILE,
    input_artifacts={"model": "Fine-tuned reranker checkpoint to export"},
    output_artifacts={"model": "Exported model (ONNX / TensorRT)"},
)


def _execute_export(cfg: RecipeConfig, *, experiment=None):
    """Execute export with visible execution logic."""
    validate_stage_config(META, cfg.config)
    train_config = parse_config(cfg.ctx, SPEC.config_dir, META.default_config)
    env = parse_env(cfg.ctx)

    script_path = SCRIPT_PATH if cfg.mode == "local" else SCRIPT_REMOTE

    job_config = build_job_config(
        train_config,
        cfg.ctx,
        SPEC.name,
        script_path,
        cfg.argv,
        env_profile=env,
    )

    for_remote = cfg.mode != "local"
    display_job_config(job_config, for_remote=for_remote)

    if cfg.dry_run:
        return

    if cfg.stage:
        typer.echo("Error: --stage is not supported for rerank stage commands yet.", err=True)
        raise typer.Exit(1)

    job_dir = generate_job_dir(SPEC.name)
    # Preserve ${oc.env:NEMO_RUN_DIR,.}; recipe scripts resolve it from the executor's
    # environment so remote pipeline stages can share a configured remote_job_dir.
    train_config_for_script = extract_train_config(job_config, for_remote=False)
    job_path, train_path = save_configs(job_config, train_config_for_script, job_dir)

    env_for_executor = job_config.run.env if hasattr(job_config.run, "env") else None
    env_vars = build_env_vars(job_config, env_for_executor)

    display_job_submission(job_path, train_path, env_vars, cfg.mode)

    if cfg.mode == "local":
        _execute_uv_local(train_path, cfg.passthrough, job_config)
    else:
        _execute_remote(
            train_path=train_path,
            env=env_for_executor,
            passthrough=cfg.passthrough,
            attached=cfg.attached,
            env_vars=env_vars,
            force_squash=cfg.force_squash,
            experiment=experiment,
        )


def _execute_uv_local(train_path: Path, passthrough: list[str], job_config) -> None:
    """Execute export locally via UV isolated environment."""
    from nemo_runspec.execution import execute_uv_local_from_spec

    extras = ["tensorrt"] if job_config.get("export_to_trt", False) else []

    execute_uv_local_from_spec(
        spec=SPEC,
        train_path=train_path,
        passthrough=passthrough,
        extras=extras,
    )


def _execute_remote(
    train_path: Path,
    env,
    passthrough: list[str],
    attached: bool,
    env_vars: dict[str, str],
    force_squash: bool,
    experiment=None,
):
    """Execute export via nemo-run with remote backend."""
    try:
        import nemo_run as run
    except ImportError:
        typer.echo("Error: nemo-run is required for --run/--batch execution", err=True)
        raise typer.Exit(1)

    from nemo_runspec.execution import create_executor
    from nemo_runspec.packaging import CodePackager
    from nemo_runspec.run import (
        patch_nemo_run_ray_template_for_cpu,
        patch_nemo_run_rsync_accept_new_host_keys,
    )

    patch_nemo_run_rsync_accept_new_host_keys()
    patch_nemo_run_ray_template_for_cpu()

    packager = CodePackager(
        script_path=str(SCRIPT_REMOTE),
        train_path=str(train_path),
    )

    executor = create_executor(
        env=env,
        env_vars=env_vars,
        packager=packager,
        attached=attached,
        force_squash=force_squash,
        default_image=SPEC.image,
        script_resources=SPEC.resources,
    )

    recipe_name = SPEC.name.replace("/", "-")
    script_args = [*passthrough]

    if experiment is not None:
        return experiment.add(
            run.Script(path="main.py", args=script_args, entrypoint="python"),
            executor=executor,
            name=recipe_name,
        )

    with run.Experiment(recipe_name) as exp:
        exp.add(
            run.Script(path="main.py", args=script_args, entrypoint="python"),
            executor=executor,
            name=recipe_name,
        )
        exp.run(detach=not attached, tail_logs=attached)


def export(ctx: typer.Context) -> None:
    """Export reranking models to ONNX and TensorRT for optimized inference."""
    cfg = parse_recipe_config(ctx)
    _execute_export(cfg)
