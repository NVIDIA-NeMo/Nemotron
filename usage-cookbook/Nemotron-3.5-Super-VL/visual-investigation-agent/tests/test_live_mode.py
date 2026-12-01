# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live mode validates endpoint capabilities before it starts the investigation."""

import os
import sys

import pytest

import investigator
from evals import run_suite
from investigator import endpoint
from investigator.runs import load_recording
from recorded_model import seed_images


class _DisplayHandle:
    def __init__(self):
        self.updates = []

    def update(self, value):
        self.updates.append(value)


def test_live_entrypoint_validates_then_uses_the_same_run_loader(monkeypatch):
    recording = load_recording("model-switch-visual")
    handle = _DisplayHandle()
    events = []

    monkeypatch.setattr(endpoint, "check", lambda: [
        ("Text", True, "ready"),
        ("Image", True, "read 47"),
        ("Tool call", True, "called echo"),
    ])
    monkeypatch.setattr("IPython.display.display", lambda *args, **kwargs: handle)

    def fake_investigate(scenario, on_step):
        events.append(scenario)
        return recording.folder

    monkeypatch.setattr(investigator, "investigate", fake_investigate)
    live = investigator.run_live(recording.scenario)

    assert events == [recording.scenario]
    assert live.report == recording.report
    assert handle.updates


def test_live_entrypoint_stops_when_capability_validation_fails(monkeypatch):
    monkeypatch.setattr(endpoint, "check", lambda: [
        ("Image", False, "image input unsupported"),
    ])
    monkeypatch.setattr(
        investigator,
        "investigate",
        lambda *args, **kwargs: pytest.fail("investigation started after failed endpoint validation"),
    )

    with pytest.raises(RuntimeError, match="Live endpoint validation failed.*Image"):
        investigator.run_live("model-switch-visual")


def test_batch_runner_loads_cookbook_env(tmp_path, monkeypatch):
    recording = load_recording("model-switch-visual")
    seed_images(recording)
    (tmp_path / ".env").write_text("MODEL_BASE_URL=https://example.invalid/v1\nMODEL_NAME=file-model\n")
    monkeypatch.setattr(run_suite, "ROOT", tmp_path)
    monkeypatch.setattr(os, "environ", {"MODEL_NAME": "shell-model"})
    monkeypatch.setattr(sys, "argv", ["run_suite", "--scenario", recording.scenario, "--trials", "1"])
    calls = []

    def recorded_trial(*args):
        settings = endpoint.settings()
        calls.append((settings["base_url"], settings["model"]))
        return recording.folder

    monkeypatch.setattr(run_suite, "investigate", recorded_trial)
    run_suite.main()
    assert calls == [("https://example.invalid/v1", "shell-model")]
