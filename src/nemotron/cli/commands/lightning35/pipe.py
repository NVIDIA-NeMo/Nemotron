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

"""Compose pretrain, SFT, and optional Gym evaluation in one nemo-run Experiment.

Requires --run or --batch (remote execution only). Each stage resolves
its own config from its own [tool.runspec] metadata, so the pipe command
only needs pipeline-level options (profile, mode, dry-run).

RL uses Ray and cannot compose with nemo-run Experiments -- run it separately.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any
from uuid import uuid4

import typer
from omegaconf import OmegaConf

from nemo_runspec.recipe_config import RecipeConfig, parse_recipe_config
from nemo_runspec.recipe_typer import RecipeMeta

META = RecipeMeta(
    name="lightning35/pipe",
    script_path="",
    config_dir="",
    default_config="",
    input_artifacts={"data": "Pretrain data artifact (bin/idx blends)"},
    output_artifacts={"model": "Fine-tuned model checkpoint (after SFT)"},
)


def _stage_config(cfg: RecipeConfig, overrides: list[str], passthrough: list[str]) -> RecipeConfig:
    ctx = replace(cfg.ctx, dotlist=overrides, passthrough=passthrough)
    return replace(cfg, ctx=ctx, dotlist=overrides, passthrough=passthrough)


def _eval_stages(
    cfg: RecipeConfig, env: Mapping[str, Any], eval_model: Path | None, eval_overrides: list[str]
) -> tuple[RecipeConfig, RecipeConfig]:
    """Build isolated configs for SFT and its subsequent evaluation."""
    from nemotron.cli.commands.lightning35.eval import SPEC as EVAL_SPEC

    eval_options = OmegaConf.from_dotlist(eval_overrides)
    # A site profile may select a training image without vLLM or Gym.
    image = (
        OmegaConf.select(eval_options, "run.env.container_image")
        or OmegaConf.select(eval_options, "run.env.container")
        or EVAL_SPEC.image
    )
    # A single eval driver starts vLLM on all GPUs assigned to that job.
    overrides = [
        *eval_overrides,
        f"run.env.container_image={json.dumps(image)}",
        "run.model=null",
        "run.env.nodes=1",
        "run.env.ntasks_per_node=1",
    ]
    if eval_model is not None:
        if not eval_model.is_absolute():
            raise typer.BadParameter("--eval-model must be an absolute checkpoint directory on the cluster")
        model_path = eval_model
        checkpoint_format = "hf"
        sft_cfg = cfg
    else:
        from nemo_runspec.config import find_config_file, load_config
        from nemotron.cli.commands.lightning35.sft import SPEC as SFT_SPEC

        # /nemo_run is a different job mount for each stage. Use a private
        # directory on shared storage so concurrent pipelines cannot mix weights.
        cli_options = OmegaConf.from_dotlist(cfg.dotlist)
        checkpoint_root = OmegaConf.select(cli_options, "checkpoint.save")
        remote_job_dir = OmegaConf.select(cli_options, "run.env.remote_job_dir") or env.get("remote_job_dir")
        shared_root = checkpoint_root or remote_job_dir or (env.get("env_vars") or {}).get("NEMO_RUN_DIR")
        if not shared_root or not Path(shared_root).is_absolute() or Path(shared_root).is_relative_to("/nemo_run"):
            raise typer.BadParameter("--with-eval needs an absolute shared checkpoint.save or remote_job_dir")
        # The checkpoint hook uses the directory name as the published model
        # name. Keep it when relocating the checkpoint for this experiment.
        recipe_path = find_config_file(cfg.config or SFT_SPEC.config.default, SFT_SPEC.config_dir)
        recipe = OmegaConf.to_container(load_config(recipe_path), resolve=False)
        configured_save = (recipe.get("checkpoint") or {}).get("save")
        checkpoint_name = Path(configured_save or "sft").name
        if checkpoint_name in ("", "..") or "${" in checkpoint_name:
            checkpoint_name = "sft"
        model_path = Path(shared_root) / "lightning35-pipe" / uuid4().hex / checkpoint_name
        checkpoint_format = "megatron"
        sft_overrides = [*cfg.dotlist, f"checkpoint.save={json.dumps(str(model_path))}"]
        if remote_job_dir and not checkpoint_root:
            # remote_job_dir is a host path. The SFT and eval containers each
            # have their own /nemo_run mount. Share only this run's checkpoint.
            mount = f"run.env.shared_checkpoint_dir={json.dumps(str(model_path))}"
            sft_overrides.append(mount)
            overrides.append(mount)
        sft_cfg = _stage_config(cfg, sft_overrides, cfg.passthrough)
        # The standalone tiny eval uses a Qwen smoke model. The pipeline serves
        # the tiny Lightning SFT model, which uses the Nemotron reasoning format.
        if cfg.config == "tiny" and OmegaConf.select(eval_options, "serving.reasoning_parser") is None:
            overrides.append("serving.reasoning_parser=nemotron_v3")
    overrides.extend(
        [
            f"serving.model_path={json.dumps(str(model_path))}",
            f"serving.checkpoint_format={checkpoint_format}",
        ]
    )
    eval_cfg = _stage_config(cfg, overrides, [])
    # An explicit training YAML is not an evaluation config.
    if cfg.config and Path(cfg.config).is_file():
        eval_cfg.ctx.config = None
    return sft_cfg, eval_cfg


def _execute_pipe(cfg: RecipeConfig, *, with_eval: bool = False, eval_model: Path | None = None) -> None:
    """Compose the requested stages into a sequential experiment."""
    if cfg.mode == "local":
        typer.echo("Error: pipe requires --run or --batch (remote execution)", err=True)
        raise typer.Exit(1)
    eval_overrides = [item.removeprefix("eval.") for item in cfg.dotlist if item.startswith("eval.")]
    if not with_eval and (eval_model is not None or eval_overrides):
        raise typer.BadParameter("--eval-model and eval.* overrides require --with-eval")
    if eval_overrides:
        cfg = _stage_config(cfg, [item for item in cfg.dotlist if not item.startswith("eval.")], cfg.passthrough)

    try:
        import nemo_run as run
    except ImportError:
        typer.echo("Error: nemo-run is required for pipe execution", err=True)
        typer.echo("Install with: pip install nemo-run", err=True)
        raise typer.Exit(1)

    from nemo_runspec.env import parse_env
    from nemo_runspec.execution import get_executor_type
    from nemotron.cli.commands.lightning35.pretrain import _execute_pretrain
    from nemotron.cli.commands.lightning35.sft import _execute_sft

    stages = [(_execute_pretrain, cfg), (_execute_sft, cfg)]
    if with_eval or not cfg.dry_run:
        env = parse_env(cfg.ctx) or {}
        executor_type = get_executor_type(env)
        if executor_type in ("dgxcloud", "lepton") or (with_eval and executor_type != "slurm"):
            typer.echo(
                f"Error: pipe composes stages via a Slurm nemo-run Experiment and does "
                f"not support the '{executor_type}' executor. Run the stages individually.",
                err=True,
            )
            raise typer.Exit(1)
        if with_eval:
            from nemotron.cli.commands.lightning35.eval import _execute_eval

            if cfg.stage:
                raise typer.BadParameter("--stage is not supported with --with-eval")
            for stage_overrides in (cfg.dotlist, eval_overrides):
                requested_executor = OmegaConf.select(
                    OmegaConf.from_dotlist(stage_overrides), "run.env.executor", default=env.get("executor", "local")
                )
                if requested_executor != "slurm":
                    raise typer.BadParameter("--with-eval requires a Slurm executor for every stage")
            sft_cfg, eval_cfg = _eval_stages(cfg, env, eval_model, eval_overrides)
            stages = [(_execute_pretrain, cfg), (_execute_sft, sft_cfg), (_execute_eval, eval_cfg)]

    if cfg.dry_run:
        for execute, stage_cfg in stages:
            execute(stage_cfg)
        return

    with run.Experiment("lightning35-pipe") as exp:
        for execute, stage_cfg in stages:
            execute(stage_cfg, experiment=exp)
        # Slurm uses afterok dependencies for sequential experiments.
        exp.run(sequential=True, detach=not cfg.attached)


def pipe(
    ctx: typer.Context,
    with_eval: Annotated[bool, typer.Option("--with-eval", help="Evaluate the SFT checkpoint with NeMo Gym.")] = False,
    eval_model: Annotated[
        Path | None, typer.Option("--eval-model", help="Evaluate this HF checkpoint on the cluster instead.")
    ] = None,
    tasks: Annotated[list[str] | None, typer.Option("-t", "--task", help="Gym benchmark (repeatable).")] = None,
) -> None:
    """Run pretraining and SFT, optionally followed by Gym evaluation.

    Composes pretrain and SFT stages into a single nemo-run Experiment
    for coordinated remote execution. Each stage uses its own default
    config. RL must be run separately (uses Ray).

    Requires --run or --batch.
    """
    cfg = parse_recipe_config(ctx)
    if tasks:
        cfg = _stage_config(cfg, [*cfg.dotlist, f"eval.gym.benchmarks={json.dumps(tasks)}"], cfg.passthrough)
    _execute_pipe(cfg, with_eval=with_eval, eval_model=eval_model)
