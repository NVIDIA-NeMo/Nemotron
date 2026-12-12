# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
import shlex
import sys
import tarfile
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import nemo_run
import pytest
from omegaconf import OmegaConf
from typer.testing import CliRunner

from nemo_runspec import env
from nemotron.cli.commands.lightning35 import eval as eval_command
from nemotron.cli.commands.lightning35 import pretrain, sft
from nemotron.cli.commands.lightning35._typer_group import lightning35_app
from nemotron.recipes.lightning35.stage3_eval import eval as eval_script


@pytest.fixture
def stages(monkeypatch):
    calls = []
    experiment = MagicMock()
    experiment.__enter__.return_value = experiment
    monkeypatch.setattr(nemo_run, "Experiment", lambda name: experiment)
    monkeypatch.setattr(env, "parse_env", lambda ctx: {"executor": "slurm", "remote_job_dir": "/shared/jobs"})

    def remember(stage):
        def run(cfg, *, experiment=None):
            calls.append((stage, OmegaConf.from_dotlist(cfg.ctx.dotlist), cfg.passthrough, experiment))

        return run

    monkeypatch.setattr(pretrain, "_execute_pretrain", remember("pretrain"))
    monkeypatch.setattr(sft, "_execute_sft", remember("sft"))
    monkeypatch.setattr(eval_command, "_execute_eval", remember("eval"))
    return calls, experiment


def test_pipe_default_and_optional_eval(stages):
    calls, exp = stages
    runner = CliRunner()
    args = ["pipe", "--batch", "cluster", "train.train_iters=20"]
    result = runner.invoke(lightning35_app, args)
    assert result.exit_code == 0, result.output
    assert [call[0] for call in calls] == ["pretrain", "sft"]
    exp.run.assert_called_once_with(sequential=True, detach=True)

    calls.clear()
    exp.reset_mock()
    result = runner.invoke(lightning35_app, [*args, "--with-eval", "-t", "gpqa", "--task", "scicode"])
    assert result.exit_code == 0, result.output
    assert [call[0] for call in calls] == ["pretrain", "sft", "eval"]
    assert all(call[3] is exp for call in calls)
    assert all(call[2] == [] for call in calls)
    exp.run.assert_called_once_with(sequential=True, detach=True)
    pretrain_cfg, sft_cfg, eval_cfg = [call[1] for call in calls]
    assert "checkpoint" not in pretrain_cfg
    assert pretrain_cfg.train.train_iters == sft_cfg.train.train_iters == 20
    assert "gym" not in pretrain_cfg and "gym" not in sft_cfg
    assert "train" not in eval_cfg
    assert eval_cfg.gym.benchmarks == ["gpqa", "scicode"]
    assert eval_cfg.run.model is None
    assert eval_cfg.run.env.ntasks_per_node == 1
    assert eval_cfg.serving.checkpoint_format == "megatron"
    assert eval_cfg.serving.model_path == sft_cfg.checkpoint.save
    assert Path(sft_cfg.checkpoint.save).is_relative_to("/shared/jobs/lightning35-pipe")

    calls.clear()
    exp.reset_mock()
    result = runner.invoke(lightning35_app, [*args, "--with-eval", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert [call[0] for call in calls] == ["pretrain", "sft", "eval"]
    assert all(call[3] is None for call in calls)
    assert calls[-1][1].serving.model_path != sft_cfg.checkpoint.save
    exp.run.assert_not_called()


def test_pipe_explicit_hf_checkpoint(stages):
    calls, _ = stages
    result = CliRunner().invoke(
        lightning35_app, ["pipe", "--batch", "cluster", "--with-eval", "--eval-model", "/shared/hf model"]
    )
    assert result.exit_code == 0, result.output
    assert "checkpoint" not in calls[1][1]
    assert calls[-1][1].serving == {"model_path": "/shared/hf model", "checkpoint_format": "hf"}


@pytest.mark.parametrize("eval_image", [None, "/shared/images/lightning-gym.sqsh"])
def test_pipeline_packages_one_slurm_driver_with_selected_image(monkeypatch, tmp_path, eval_image):
    experiment = MagicMock()
    experiment.__enter__.return_value = experiment
    create_experiment = MagicMock(return_value=experiment)
    monkeypatch.setattr(nemo_run, "Experiment", create_experiment)
    monkeypatch.setattr(pretrain, "_execute_pretrain", lambda *a, **kw: None)
    monkeypatch.setattr(sft, "_execute_sft", lambda *a, **kw: None)
    monkeypatch.setattr(eval_command, "generate_job_dir", lambda name: tmp_path / "eval")
    monkeypatch.setattr(eval_command, "build_env_vars", lambda *a: {})
    profile = tmp_path / "env.toml"
    profile.write_text(
        '[cluster]\nexecutor = "slurm"\ngpus_per_node = 8\nremote_job_dir = "/shared/jobs"\n'
        'container_image = "/shared/images/training.sqsh"\n'
    )
    monkeypatch.setenv("NEMOTRON_ENV_FILE", str(profile))

    args = ["pipe", "--batch", "cluster", "--with-eval", "--eval-model", "/models/sft-hf"]
    if eval_image:
        args.append(f"eval.run.env.container_image={eval_image}")
    result = CliRunner().invoke(lightning35_app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    create_experiment.assert_called_once_with("lightning35-pipe")
    experiment.add.assert_called_once()
    executor = experiment.add.call_args.kwargs["executor"]
    assert isinstance(executor, nemo_run.SlurmExecutor)
    assert executor.container_image == (eval_image or eval_command.SPEC.image)
    assert (executor.nodes, executor.ntasks_per_node, executor.gpus_per_node) == (1, 1, 8)
    assert executor.launcher is None
    assert experiment.add.call_args.kwargs["name"] == "lightning35-eval"
    config = OmegaConf.load(executor.packager.train_path)
    assert config.serving.model_path == "/models/sft-hf"
    assert config.serving.checkpoint_format == "hf"


@pytest.mark.parametrize("override", ["run.env.executor=lepton", "eval.run.env.executor=dgxcloud"])
def test_pipeline_rejects_cloud_override_before_any_stage(stages, override):
    calls, exp = stages
    result = CliRunner().invoke(lightning35_app, ["pipe", "--batch", "cluster", "--with-eval", override])
    assert result.exit_code != 0
    assert "Slurm executor" in result.output
    assert not calls
    exp.run.assert_not_called()


def test_packaged_eval_worker_serves_selected_hf_model(monkeypatch, tmp_path):
    from nemo_runspec.packaging import SelfContainedPackager

    model = tmp_path / "hf"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "nemotron_h"}')
    (model / "model.safetensors").write_bytes(b"weights")
    config = {
        "serving": {"model_path": str(model), "checkpoint_format": "hf"},
        "gym": {"benchmarks": ["gpqa"], "output_dir": str(tmp_path / "out")},
    }
    config_path = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create(config), config_path)
    packager = SelfContainedPackager(script_path=eval_command.SCRIPT_PATH, train_path=str(config_path))
    archive = packager.package(Path(__file__).resolve().parents[3], str(tmp_path), "gym")
    script = tmp_path / "main.py"
    with tarfile.open(archive) as tar:
        script.write_bytes(tar.extractfile("main.py").read())
    main = runpy.run_path(str(script))["main"]
    worker = main.__globals__
    serve = MagicMock()
    benchmark = MagicMock(return_value={"accuracy": 1})
    monkeypatch.setattr(worker["subprocess"], "Popen", serve)
    monkeypatch.setitem(worker, "wait_for_endpoint", MagicMock())
    monkeypatch.setitem(worker, "run_benchmark", benchmark)
    monkeypatch.setattr(sys, "argv", [str(script), "--config", str(config_path)])
    main()
    assert serve.call_args.args[0][:3] == ["vllm", "serve", str(model)]
    assert benchmark.call_args.args == ("gpqa",)
    assert benchmark.call_args.kwargs["model_path"] == str(model)
    assert json.loads((tmp_path / "out" / "summary.json").read_text()) == {"gpqa": {"accuracy": 1}}


@pytest.mark.parametrize(
    ("saved_pattern", "provider_mtp", "unified_mtp", "expected_mtp"),
    [("M*EE", "E*", None, "E*"), ("MEM*", None, None, "*E"), ("M*", "E*", "*E", "*E")],
)
def test_sft_export_preserves_native_layer_order(
    monkeypatch, tmp_path, saved_pattern, provider_mtp, unified_mtp, expected_mtp
):
    from transformers import AutoConfig, NemotronHConfig

    checkpoint = tmp_path / "iter_0000003"
    checkpoint.mkdir()
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("3")
    config = NemotronHConfig(
        hybrid_override_pattern="MEM*", mtp_hybrid_override_pattern="*E", num_nextn_predict_layers=1, hidden_size=512
    )
    bridge = MagicMock(hf_pretrained=config)

    def export(*, megatron_path, hf_path):
        assert Path(megatron_path) == checkpoint
        config.save_pretrained(hf_path)
        (Path(hf_path) / "model.safetensors").write_bytes(b"weights")

    bridge.export_ckpt.side_effect = export
    bridge_module = ModuleType("megatron.bridge")
    bridge_module.AutoBridge = MagicMock()
    bridge_module.AutoBridge.from_auto_config.return_value = bridge
    monkeypatch.setitem(sys.modules, bridge_module.__name__, bridge_module)

    provider = MagicMock(mtp_hybrid_override_pattern=provider_mtp)
    loader = ModuleType("megatron.bridge.training.model_load_save")
    loader.load_model_config = MagicMock(return_value=(provider, None))
    mapper = ModuleType("megatron.bridge.models.nemotronh.nemotron_h_bridge")
    mapped = {"hybrid_override_pattern": saved_pattern, "mtp_hybrid_override_pattern": unified_mtp}
    mapper.NemotronHBridge = MagicMock()
    mapper.NemotronHBridge.megatron_to_hf_config.return_value = mapped
    monkeypatch.setitem(sys.modules, loader.__name__, loader)
    monkeypatch.setitem(sys.modules, mapper.__name__, mapper)

    serving = {"model_path": str(tmp_path), "checkpoint_format": "megatron"}
    with eval_script._serving_checkpoint(serving, tmp_path) as path:
        saved = AutoConfig.from_pretrained(path, local_files_only=True)
    assert saved.hybrid_override_pattern == saved_pattern
    assert saved.num_hidden_layers == len(saved_pattern)
    assert saved.mtp_hybrid_override_pattern == expected_mtp
    assert saved.hidden_size == 512


@pytest.mark.parametrize("reference_kind", ["legacy", "local", "override", "pinned"])
def test_sft_export_uses_completed_iteration_and_cleans_up(monkeypatch, tmp_path, reference_kind):
    root = tmp_path / "sft"
    completed = root / "iter_0000003"
    completed.mkdir(parents=True)
    (root / "iter_0000004").mkdir()
    (root / "latest_checkpointed_iteration.txt").write_text("3\n")
    official = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
    reference = official
    if reference_kind != "legacy":
        local = tmp_path / "reference"
        local.mkdir()
        (local / "config.json").write_text('{"model_type": "nemotron_h"}')
        reference = str(local)
        saved = {"hf_model_id": reference}
        if reference_kind == "pinned":
            saved = {"hf_model_id": official, "hf_model_revision": "a" * 40}
            snapshot = MagicMock(return_value=reference)
            monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
        config = {"model": saved}
        if reference_kind == "override":
            config = {
                "model": {"hf_model_id": official, "hf_model_revision": "a" * 40},
                "checkpoint": {"hf_source_path": reference},
            }
        OmegaConf.save(config, completed / "run_config.yaml")
    bridge_module = ModuleType("megatron.bridge")
    bridge_module.AutoBridge = MagicMock()
    bridge = bridge_module.AutoBridge.from_auto_config.return_value

    def export(*, megatron_path, hf_path):
        assert Path(megatron_path) == completed
        (Path(hf_path) / "config.json").write_text('{"model_type": "nemotron_h"}')
        (Path(hf_path) / "model.safetensors").write_bytes(b"weights")

    bridge.export_ckpt.side_effect = export
    monkeypatch.setitem(sys.modules, "megatron.bridge", bridge_module)
    with eval_script._serving_checkpoint({"model_path": str(root), "checkpoint_format": "megatron"}, tmp_path) as path:
        assert (Path(path) / "model.safetensors").is_file()
    bridge_module.AutoBridge.from_auto_config.assert_called_once_with(
        megatron_path=str(completed),
        hf_model_id=reference,
        trust_remote_code=reference_kind in {"legacy", "pinned"},
    )
    if reference_kind == "pinned":
        from fnmatch import fnmatch

        assert snapshot.call_args.kwargs["repo_id"] == official
        assert snapshot.call_args.kwargs["revision"] == "a" * 40
        patterns = snapshot.call_args.kwargs["allow_patterns"]
        assert all(any(fnmatch(name, pattern) for pattern in patterns) for name in ("config.json", "tokenizer.json"))
        assert not any(fnmatch("model-00001-of-00013.safetensors", pattern) for pattern in patterns)
    assert not Path(path).exists()


def test_explicit_hf_checkpoint_requires_all_shards(tmp_path):
    serving = {"model_path": str(tmp_path), "checkpoint_format": "hf"}
    (tmp_path / "config.json").write_text('{"model_type": "nemotron_h"}')
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "one", "b": "two"}}))
    (tmp_path / "one").write_bytes(b"a")
    with pytest.raises(ValueError, match="complete Hugging Face checkpoint"):
        with eval_script._serving_checkpoint(serving, tmp_path):
            pytest.fail("incomplete export passed validation")
    (tmp_path / "two").write_bytes(b"b")
    with eval_script._serving_checkpoint(serving, tmp_path) as path:
        assert path == str(tmp_path)


@pytest.mark.parametrize(("depth", "repeated", "expected"), [(2, True, 1), (2, False, 2), (0, True, 0)])
@pytest.mark.parametrize("sidecar", [True, False], ids=["hf-sidecar", "dcp-export"])
def test_sft_serves_physical_mtp_depth(monkeypatch, tmp_path, depth, repeated, expected, sidecar):
    root = tmp_path / "sft"
    checkpoint = root / "iter_0000003"
    checkpoint.mkdir(parents=True)
    (root / "latest_checkpointed_iteration.txt").write_text("3\n")
    OmegaConf.save(
        {"model": {"mtp_num_layers": depth, "mtp_use_repeated_layer": repeated}}, checkpoint / "run_config.yaml"
    )
    config = {
        "model_type": "nemotron_h",
        "num_nextn_predict_layers": depth,
        "mtp_layers_block_type": ["attention", "moe"],
    }
    shard = "model-00001-of-00001.safetensors"

    def write_hf(path):
        (path / "config.json").write_text(json.dumps(config))
        (path / shard).write_bytes(b"weights")
        (path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"mtp.layers.0.enorm.weight": shard}})
        )

    saved = checkpoint / "hf"
    if sidecar:
        saved.mkdir()
        write_hf(saved)
    else:
        bridge_module = ModuleType("megatron.bridge")
        bridge_module.AutoBridge = MagicMock()
        bridge = bridge_module.AutoBridge.from_auto_config.return_value
        bridge.export_ckpt.side_effect = lambda *, megatron_path, hf_path: write_hf(Path(hf_path))
        monkeypatch.setitem(sys.modules, "megatron.bridge", bridge_module)

    with eval_script._serving_checkpoint({"model_path": str(root), "checkpoint_format": "megatron"}, tmp_path) as path:
        served = Path(path)
        actual = json.loads((served / "config.json").read_text())
        assert actual == {**config, "num_nextn_predict_layers": expected}
        assert (served / shard).read_bytes() == b"weights"
        if sidecar:
            assert (served / shard).samefile(saved / shard)
            assert json.loads((saved / "config.json").read_text()) == config
    if served != saved:
        assert not served.exists()


@pytest.mark.parametrize("override", [None, "/scratch/site jobs"])
def test_pipe_binds_its_generated_checkpoint_without_replacing_site_setup(tmp_path, monkeypatch, override):
    from nemo_run import Packager

    from nemo_runspec.execution import create_slurm_executor

    profile = tmp_path / "env.toml"
    profile.write_text(
        '[cluster]\nexecutor = "slurm"\nremote_job_dir = "/shared/jobs"\n'
        'mounts = ["/datasets:/data"]\nsetup_lines = "module load site"\n'
    )
    monkeypatch.setenv("NEMOTRON_ENV_FILE", str(profile))
    configs = {}

    def capture(job, **kwargs):
        configs[job.run.recipe.name.split("/")[-1]] = job

    for module in (pretrain, sft, eval_command):
        monkeypatch.setattr(module, "display_job_config", capture)
    args = ["pipe", "--batch", "cluster", "--with-eval", "--dry-run"]
    if override:
        args.append(f"run.env.remote_job_dir={override}")
    result = CliRunner().invoke(lightning35_app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    shared_path = configs["sft"].checkpoint.save
    assert Path(shared_path).is_relative_to(override or "/shared/jobs")
    assert configs["eval"].serving.model_path == shared_path

    for name in ("pretrain", "sft", "eval"):
        executor = create_slurm_executor(configs[name].run.env, {}, Packager())
        assert "/datasets:/data" in executor.container_mounts
        assert "module load site" in executor.setup_lines
        if name == "pretrain":
            assert f"{shared_path}:{shared_path}" not in executor.container_mounts
        else:
            assert f"{shared_path}:{shared_path}" in executor.container_mounts
            assert f"mkdir -p -m 700 -- {shlex.quote(shared_path)}" in executor.setup_lines


def test_explicit_checkpoint_uses_existing_container_path(stages):
    calls, _ = stages
    result = CliRunner().invoke(
        lightning35_app, ["pipe", "--batch", "cluster", "--with-eval", "checkpoint.save=/mnt/site/checkpoints"]
    )
    assert result.exit_code == 0, result.output
    for _, cfg, _, _ in calls:
        assert OmegaConf.select(cfg, "run.env.shared_checkpoint_dir") is None
    assert Path(calls[1][1].checkpoint.save).is_relative_to("/mnt/site/checkpoints")
    assert Path(calls[1][1].checkpoint.save).name == "lightning35-sft-model"
    assert calls[2][1].serving.model_path == calls[1][1].checkpoint.save


@pytest.mark.parametrize("profile", ["default", "tiny", "custom", "worker_env"])
def test_pipeline_preserves_the_sft_artifact_name(stages, tmp_path, profile):
    calls, _ = stages
    if profile in ("custom", "worker_env"):
        config = tmp_path / "custom.yaml"
        parent = "/nemo_run" if profile == "custom" else "${oc.env:WORKER_ONLY_DIR}"
        config.write_text(f"checkpoint:\n  save: {parent}/customer-model\n")
        expected = "customer-model"
    else:
        config = profile
        # Stage 2 consumes the name published by the Stage 1 checkpoint hook.
        rl = sft.SPEC.config_dir.parents[1] / "stage2_rl" / "config" / f"{profile}.yaml"
        expected = OmegaConf.load(rl).run.model.split(":")[0]
    args = ["pipe", "--batch", "cluster", "--with-eval", "--config", str(config)]
    result = CliRunner().invoke(lightning35_app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    saved = Path(calls[1][1].checkpoint.save)
    assert saved.name == expected
    assert calls[2][1].serving.model_path == str(saved)
