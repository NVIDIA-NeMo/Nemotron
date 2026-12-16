"""Fast CLI smoke tests for the rerank recipe."""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from typer.testing import CliRunner

from nemo_runspec.config import load_config
from nemotron.cli.bin.nemotron import app
from nemotron.cli.commands.rerank import finetune as finetune_module

run_module = import_module("nemotron.cli.commands.rerank.run")

runner = CliRunner()
STAGE_COMMANDS = ["sdg", "prep", "finetune", "eval", "export", "deploy"]


def invoke_rerank(monkeypatch, *args):
    argv = ["rerank", *args]
    monkeypatch.setattr(sys, "argv", ["nemotron", *argv])
    return runner.invoke(app, argv)


class TestRerankAppStructure:
    def test_help_succeeds(self):
        result = runner.invoke(app, ["rerank", "--help"])
        assert result.exit_code == 0
        assert "deploy" in result.output
        assert "reranking" in result.output.lower()

    @pytest.mark.parametrize("command", [*STAGE_COMMANDS, "info", "run"])
    def test_command_help_succeeds(self, command):
        result = runner.invoke(app, ["rerank", command, "--help"])
        assert result.exit_code == 0


class TestRerankDryRun:
    @pytest.mark.parametrize("command", STAGE_COMMANDS)
    def test_llama_stage_dry_run(self, command, monkeypatch):
        result = invoke_rerank(monkeypatch, command, "-c", "llama", "-d")
        assert result.exit_code == 0, result.output
        assert f"rerank/{command}" in result.output

    @pytest.mark.parametrize("command", ["finetune", "eval", "deploy"])
    def test_omitted_selector_uses_nemotron_3_5(self, command, monkeypatch):
        module = import_module(run_module.STAGE_MODULES[command])
        captured = []
        monkeypatch.setattr(module, "display_job_config", lambda job, **_: captured.append(job))
        result = invoke_rerank(monkeypatch, command, "-d")
        assert result.exit_code == 0, result.output
        assert module.SPEC.config.default == module.META.default_config == "nemotron-3.5"
        expected = OmegaConf.to_container(load_config(module.SPEC.config_dir / "nemotron-3.5.yaml"), resolve=True)
        if command == "eval":
            # The CLI previews the retriever selected for this reranker size.
            expected["retrieval_model"] = module.EvalConfig.model_validate(
                {key: value for key, value in expected.items() if key != "run"}
            ).retrieval_model
        actual = OmegaConf.to_container(captured[0], resolve=True)
        for key, value in expected.items():
            if key != "run":
                assert actual[key] == value, key

    @pytest.mark.parametrize("command", ["sdg", "prep", "export"])
    def test_unsupported_default_stage(self, command, monkeypatch):
        result = invoke_rerank(monkeypatch, command, "-d")
        assert result.exit_code != 0
        assert "Nemotron 3.5" in result.output

    @pytest.mark.parametrize("command", [*STAGE_COMMANDS, "run"])
    def test_removed_default_profile_is_rejected(self, command, monkeypatch):
        result = invoke_rerank(monkeypatch, command, "-c", "default", "-d")
        assert result.exit_code != 0
        assert "Config 'default' not found" in f"{result.output}\n{result.exception}"

    @pytest.mark.parametrize("selector", [[], ["-c", "nemotron-3.5"]])
    def test_prepared_data_pipeline(self, selector, monkeypatch):
        result = invoke_rerank(monkeypatch, "run", *selector, "-d")
        assert result.exit_code == 0, result.output
        assert "Rerank pipeline: finetune -> eval" in result.output
        assert "Config: nemotron-3.5" in result.output

    def test_default_pipeline_passes_validated_profile_to_execution(self, monkeypatch):
        calls = []

        def capture(stages, options, *_):
            calls.append((stages, options.config))

        monkeypatch.setattr(run_module, "_run_pipeline_local", capture)
        result = invoke_rerank(monkeypatch, "run")
        assert result.exit_code == 0, result.output
        assert calls == [(["finetune", "eval"], "nemotron-3.5")]

    def test_custom_profile_path(self, tmp_path, monkeypatch):
        path = tmp_path / "custom.yaml"
        path.write_text("num_epochs: 1")
        result = invoke_rerank(monkeypatch, "run", "-c", str(path), "--from", "finetune", "--to", "finetune", "-d")
        assert result.exit_code == 0, result.output
        assert f"Config: {path}" in result.output

    @pytest.mark.parametrize("stage", ["sdg", "prep", "export"])
    @pytest.mark.parametrize("flags", [["-d"], [], ["--run", "missing"]])
    def test_reject_missing_stage_before_launch(self, stage, flags, monkeypatch):
        def fail(*args):
            pytest.fail("Unexpected pipeline launch")

        monkeypatch.setattr(run_module, "_run_pipeline_local", fail)
        monkeypatch.setattr(run_module, "_run_pipeline_remote", fail)
        bounds = ["--to", "export"] if stage == "export" else ["--from", stage]
        result = invoke_rerank(monkeypatch, "run", *flags, *bounds)
        assert result.exit_code != 0
        assert f"{stage}:" in result.output

    def test_run_dry_run_accepts_local_deploy(self, monkeypatch):
        result = invoke_rerank(monkeypatch, "run", "-c", "llama", "-d", "--to", "deploy")
        assert result.exit_code == 0, result.output
        assert "sdg -> prep -> finetune -> eval -> export -> deploy" in result.output

    def test_remote_run_rejects_local_only_deploy_before_env_lookup(self, monkeypatch):
        result = invoke_rerank(monkeypatch, "run", "-c", "llama", "--run", "missing", "--dry-run", "--to", "deploy")
        assert result.exit_code == 1
        assert "deploy do not support remote execution" in result.output

    def test_remote_run_rejects_stage_flag_before_submission(self, monkeypatch):
        result = invoke_rerank(
            monkeypatch, "run", "-c", "llama", "--run", "missing", "--stage", "--from", "sdg", "--to", "eval"
        )
        assert result.exit_code == 1
        assert "--stage is not supported for rerank run" in result.output

    def test_local_docker_run_does_not_require_remote_job_dir(self, monkeypatch, tmp_path):
        env_file = tmp_path / "env.toml"
        env_file.write_text('[local-docker]\nexecutor = "docker"\n')
        monkeypatch.setenv("NEMOTRON_ENV_FILE", str(env_file))
        captured = {}

        def fake_run_pipeline_remote(stages, base_options, stage_overrides, global_overrides):
            captured["stages"] = stages
            captured["profile"] = base_options.profile

        monkeypatch.setattr(run_module, "_run_pipeline_remote", fake_run_pipeline_remote)

        result = invoke_rerank(
            monkeypatch, "run", "-c", "llama", "--run", "local-docker", "--from", "prep", "--to", "eval"
        )

        assert result.exit_code == 0, result.output
        assert captured == {"stages": ["prep", "finetune", "eval"], "profile": "local-docker"}

    def test_slurm_multi_stage_run_requires_shared_run_dir(self, monkeypatch, tmp_path):
        env_file = tmp_path / "env.toml"
        env_file.write_text('[cluster]\nexecutor = "slurm"\n')
        monkeypatch.setenv("NEMOTRON_ENV_FILE", str(env_file))

        result = invoke_rerank(monkeypatch, "run", "-c", "llama", "--run", "cluster", "--from", "prep", "--to", "eval")

        assert result.exit_code == 1
        assert "remote_job_dir" in result.output


def test_finetune_local_uses_runspec_gpu_worker_default(monkeypatch):
    captured = {}

    def fake_execute_uv_local_from_spec(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        "nemo_runspec.execution.execute_uv_local_from_spec",
        fake_execute_uv_local_from_spec,
    )

    finetune_module._execute_uv_local(Path("/tmp/train.yaml"), [])

    assert "torchrun_nproc_per_node" not in captured
    assert captured["spec"].resources.gpus_per_node == "gpu"
