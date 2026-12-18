# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Remote execution checks shared by the embed and rerank CLIs."""

import sys
from importlib import import_module

import pytest
from click import unstyle
from typer.testing import CliRunner

from nemotron.cli.bin.nemotron import app


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["nemotron", *args])
    return CliRunner().invoke(app, list(args))


@pytest.mark.parametrize("mode", ["--run", "--batch"])
@pytest.mark.parametrize(
    "recipe,stage",
    [
        ("embed", "prep"),
        ("embed", "finetune"),
        ("embed", "eval"),
        ("rerank", "prep"),
        ("rerank", "eval"),
        ("embed", "deploy"),
        ("rerank", "deploy"),
    ],
)
def test_local_only_stages_reject_remote_preview(monkeypatch, mode, recipe, stage):
    for command in ([stage], ["run", "--from", stage, "--to", stage]):
        result = invoke(monkeypatch, recipe, *command, mode, "missing", "-d")
        assert result.exit_code != 0
        assert f"{stage} requires local execution" in unstyle(result.output)


@pytest.mark.parametrize("recipe", ["embed", "rerank"])
def test_remote_pipeline_checks_later_stages_before_launch(monkeypatch, recipe):
    module = import_module(f"nemotron.cli.commands.{recipe}.run")
    monkeypatch.setattr(module, "_run_pipeline_remote", lambda *_: pytest.fail("unexpected submission"))
    result = invoke(monkeypatch, recipe, "run", "-c", "nemotron-3.5", "--run", "missing")
    assert result.exit_code != 0
    assert "prep requires local execution" in unstyle(result.output)


@pytest.mark.parametrize("recipe", ["embed", "rerank"])
def test_remote_preview_uses_effective_model_family(monkeypatch, tmp_path, recipe):
    config = tmp_path / "custom.yaml"
    config.write_text("model_family: nemotron_3_5\n")
    for selector in (
        ["-c", str(config)],
        ["-c", "llama", "eval.model_family=nemotron_3_5"],
        ["-c", "llama", "--model-family", "nemotron_3_5"],
    ):
        result = invoke(monkeypatch, recipe, "run", "--from", "eval", "--batch", "cluster", "-d", *selector)
        assert result.exit_code != 0
        assert "eval requires local execution" in unstyle(result.output)


@pytest.mark.parametrize(
    "recipe,selection",
    [
        ("embed", ["--to", "sdg"]),
        ("rerank", ["--from", "finetune", "--to", "finetune"]),
        ("embed", ["-c", "nemotron-3"]),
        ("rerank", ["-c", "llama"]),
    ],
)
def test_remote_preview_accepts_supported_ranges(monkeypatch, recipe, selection):
    result = invoke(monkeypatch, recipe, "run", *selection, "--run", "cluster", "-d")
    assert result.exit_code == 0, result.output
    assert "Dry run" in result.output
