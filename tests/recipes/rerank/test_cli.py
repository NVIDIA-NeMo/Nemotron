"""Fast CLI smoke tests for the rerank recipe."""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
from click import unstyle
from omegaconf import OmegaConf
from typer.testing import CliRunner

from nemo_runspec.config import load_config, load_pydantic_config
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

    @pytest.mark.parametrize("command", ["sdg", "prep", "finetune", "eval", "deploy"])
    def test_omitted_selector_uses_nemotron_3_5(self, command, monkeypatch):
        module = import_module(run_module.STAGE_MODULES[command])
        captured = []
        monkeypatch.setattr(module, "display_job_config", lambda job, **_: captured.append(job))
        result = invoke_rerank(monkeypatch, command, "-d")
        assert result.exit_code == 0, result.output
        assert module.SPEC.config.default == module.META.default_config == "nemotron-3.5"
        expected = OmegaConf.to_container(
            load_config(Path(module.META.config_dir) / "nemotron-3.5.yaml"), resolve=True
        )
        if command == "eval":
            # The CLI previews the retriever selected for this reranker size.
            expected["retrieval_model"] = module.EvalConfig.model_validate(
                {key: value for key, value in expected.items() if key != "run"}
            ).retrieval_model
        actual = OmegaConf.to_container(captured[0], resolve=True)
        for key, value in expected.items():
            if key != "run":
                assert actual[key] == value, key

    @pytest.mark.parametrize("size", ["1B", "8B"])
    def test_eval_dry_run_shows_resolved_retriever(self, monkeypatch, size):
        module = import_module(run_module.STAGE_MODULES["eval"])
        captured = []
        monkeypatch.setattr(module, "display_job_config", lambda job, **_: captured.append(job))
        result = invoke_rerank(monkeypatch, "eval", "-d", f"base_model=nvidia/Nemotron-3.5-Rerank-{size}-BF16")
        assert result.exit_code == 0, result.output
        assert captured[0].retrieval_model == f"nvidia/Nemotron-3.5-Embed-{size}-BF16"

    def test_unsupported_default_stage(self, monkeypatch):
        result = invoke_rerank(monkeypatch, "export", "-d")
        assert result.exit_code != 0
        assert "Nemotron 3.5" in result.output

    @pytest.mark.parametrize("command", [*STAGE_COMMANDS, "run"])
    def test_removed_default_profile_is_rejected(self, command, monkeypatch):
        result = invoke_rerank(monkeypatch, command, "-c", "default", "-d")
        assert result.exit_code != 0
        assert "Config 'default' not found" in f"{result.output}\n{result.exception}"

    @pytest.mark.parametrize("selector", [[], ["-c", "nemotron-3.5"]])
    def test_default_pipeline_starts_at_sdg(self, selector, monkeypatch):
        result = invoke_rerank(monkeypatch, "run", *selector, "-d")
        assert result.exit_code == 0, result.output
        assert "Rerank pipeline: sdg -> prep -> finetune -> eval" in result.output
        assert "Config: nemotron-3.5" in result.output

    def test_pipeline_connects_multimodal_data(self, monkeypatch, tmp_path):
        commands = []

        def capture(cmd):
            commands.append(cmd)
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(run_module.subprocess, "run", capture)
        result = invoke_rerank(
            monkeypatch,
            "run",
            f"artifact_root={tmp_path}",
            "sdg.source_directory.path=./docs",
            "sdg.sdg_batch_size=4",
            "prep.retrieval_view=text",
            "prep.hard_negatives_to_mine=6",
        )
        assert result.exit_code == 0, result.output
        assert [cmd[4] for cmd in commands] == ["sdg", "prep", "finetune", "eval"]
        assert all(cmd[5:7] == ["-c", "nemotron-3.5"] for cmd in commands)
        sdg, prep, train, evaluate = commands
        assert "source_directory.path=./docs" in sdg and "sdg_batch_size=4" in sdg
        assert "hard_negatives_to_mine=6" in prep
        manifest = f"sdg_input_path={tmp_path}/stage0_sdg/generation_result.json"
        assert manifest in prep and manifest in evaluate
        assert "retrieval_view=text" in evaluate
        assert f"train_data_path={tmp_path}/stage1_prep/train_mined.automodel_unrolled.json" in train

        # Render each real job, stopping at the isolated execution boundary.
        configs = {}
        for cmd in commands:
            name = cmd[4]
            module = import_module(run_module.STAGE_MODULES[name])
            monkeypatch.setattr(module, "generate_job_dir", lambda recipe: tmp_path / recipe)
            monkeypatch.setattr(module, "_execute_uv_local", lambda *_: None)
            result = invoke_rerank(monkeypatch, *cmd[4:])
            assert result.exit_code == 0, f"{result.output}\n{result.exception}"
            configs[name] = load_pydantic_config(
                tmp_path / "rerank" / name / "train.yaml", [], module.META.config_model
            )
        assert configs["sdg"].sdg_workflow == "multimodal"
        assert configs["prep"].artifact_recipe == "rerank"
        assert configs["prep"].sdg_input_path == configs["sdg"].output_dir / "generation_result.json"
        assert (
            configs["finetune"].train_data_path == configs["prep"].output_dir / "train_mined.automodel_unrolled.json"
        )
        assert configs["eval"].sdg_input_path == configs["prep"].sdg_input_path
        assert configs["eval"].retrieval_view == configs["prep"].retrieval_view == "text"

    def test_pipeline_honors_stage_paths(self, monkeypatch):
        result = invoke_rerank(monkeypatch, "run", "-d", "sdg.output_dir=generated", "prep.output_dir=mined")
        assert result.exit_code == 0, result.output
        assert result.output.count("sdg_input_path=generated/generation_result.json") == 2
        assert "train_data_path=mined/train_mined.automodel_unrolled.json" in result.output

        result = invoke_rerank(
            monkeypatch,
            "run",
            "-d",
            "--from",
            "prep",
            "prep.sdg_input_path=existing.json",
            "finetune.train_data_path=custom.json",
            "eval.eval_data_path=independent",
        )
        assert result.exit_code == 0, result.output
        assert "train_data_path=custom.json" in result.output
        assert "train_mined" not in result.output
        assert "eval: ['eval_data_path=independent']" in result.output

    def test_prepared_data_pipeline(self, monkeypatch):
        result = invoke_rerank(monkeypatch, "run", "-d", "--from", "finetune")
        assert result.exit_code == 0, result.output
        assert "Rerank pipeline: finetune -> eval" in result.output

    @pytest.mark.parametrize(
        "override", ["sdg.num_pairs=42", "sdg.query_counts.multi_hop=1", "prep.quality_threshold=8"]
    )
    def test_text_qa_overrides_require_llama(self, monkeypatch, override):
        result = invoke_rerank(monkeypatch, "run", "-d", override)
        assert result.exit_code != 0
        assert "-c llama" in unstyle(result.output)
        result = invoke_rerank(monkeypatch, "run", "-c", "llama", "-d", override)
        assert result.exit_code == 0, result.output
        assert override.split(".", 1)[1] in result.output

    @pytest.mark.parametrize("profile,extra", [("nemotron-3.5", "vl"), ("llama", "text")])
    def test_prep_uses_matching_environment(self, monkeypatch, tmp_path, profile, extra):
        from nemotron.cli.commands.rerank import prep

        calls = []
        monkeypatch.setattr("nemo_runspec.execution.execute_uv_local_from_spec", lambda **kwargs: calls.append(kwargs))
        config = load_config(prep.RERANK_CONFIG_DIR / f"{profile}.yaml")
        path = tmp_path / "prep.yaml"
        OmegaConf.save(config, path)
        prep._execute_uv_local(path, [])
        assert calls[0]["extras"] == [extra]

    def test_standalone_sdg_rejects_text_qa_overrides(self, monkeypatch):
        result = invoke_rerank(monkeypatch, "sdg", "-d", "num_pairs=42")
        assert result.exit_code != 0
        assert "-c llama" in unstyle(result.output)

    def test_excluded_stage_override_is_rejected(self, monkeypatch):
        result = invoke_rerank(monkeypatch, "run", "--from", "finetune", "-d", "prep.retrieval_view=text")
        assert result.exit_code != 0
        assert "prep.*" in result.output

    def test_remote_run_rejects_local_only_mining_before_generation(self, monkeypatch):
        result = invoke_rerank(monkeypatch, "run", "--run", "missing", "-d")
        assert result.exit_code != 0
        assert "prep requires local execution" in result.output

    def test_custom_profile_path(self, tmp_path, monkeypatch):
        path = tmp_path / "custom.yaml"
        path.write_text("num_epochs: 1")
        result = invoke_rerank(monkeypatch, "run", "-c", str(path), "--from", "finetune", "--to", "finetune", "-d")
        assert result.exit_code == 0, result.output
        assert f"Config: {path}" in result.output

    @pytest.mark.parametrize("flags", [["-d"], [], ["--run", "missing"]])
    def test_reject_missing_stage_before_launch(self, flags, monkeypatch):
        def fail(*args):
            pytest.fail("Unexpected pipeline launch")

        monkeypatch.setattr(run_module, "_run_pipeline_local", fail)
        monkeypatch.setattr(run_module, "_run_pipeline_remote", fail)
        result = invoke_rerank(monkeypatch, "run", *flags, "--to", "export")
        assert result.exit_code != 0
        assert "export:" in result.output

    def test_run_dry_run_accepts_local_deploy(self, monkeypatch):
        result = invoke_rerank(monkeypatch, "run", "-c", "llama", "-d", "--to", "deploy")
        assert result.exit_code == 0, result.output
        assert "sdg -> prep -> finetune -> eval -> export -> deploy" in result.output

    def test_remote_run_rejects_local_only_deploy_before_env_lookup(self, monkeypatch):
        result = invoke_rerank(monkeypatch, "run", "-c", "llama", "--run", "missing", "--dry-run", "--to", "deploy")
        assert result.exit_code == 1
        assert "deploy requires local execution" in result.output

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
