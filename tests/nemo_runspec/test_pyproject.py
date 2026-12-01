"""Tests for temporary pyproject generation."""

from __future__ import annotations

import shutil
import tomllib
from pathlib import Path

from nemo_runspec._pyproject import _write_temp_pyproject


def test_write_temp_pyproject_preserves_extras_sources_and_indexes() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    stage_dir = repo_root / "src" / "nemotron" / "recipes" / "embed" / "stage4_export"

    with open(stage_dir / "pyproject.toml", "rb") as f:
        data = tomllib.load(f)

    temp_dir = _write_temp_pyproject(data, stage_dir, ["torch", "transformer-engine"])
    try:
        with open(temp_dir / "pyproject.toml", "rb") as f:
            temp = tomllib.load(f)

        optional_deps = temp["project"]["optional-dependencies"]
        assert "tensorrt" in optional_deps

        uv = temp["tool"]["uv"]
        assert uv["sources"]["torch"] == [{"index": "pytorch-cu129", "marker": "sys_platform == 'linux'"}]
        assert uv["sources"]["torchvision"] == [{"index": "pytorch-cu129", "marker": "sys_platform == 'linux'"}]
        assert {index["name"] for index in uv["index"]} >= {"pytorch-cu129"}
        assert "torch" in uv["exclude-dependencies"]
        assert "nvidia-pytriton" in uv["exclude-dependencies"]
        assert "transformer-engine" in uv["exclude-dependencies"]
    finally:
        shutil.rmtree(temp_dir)


def test_write_temp_pyproject_preserves_requirement_markers_and_build_dependencies(tmp_path: Path) -> None:
    requirement = 'packaging; python_version >= "3.11"'
    build_deps = ["setuptools", {"requirement": "torch", "match-runtime": True}]
    data = {
        "project": {
            "name": "stage",
            "version": "1.0",
            "requires-python": ">=3.11",
            "dependencies": [requirement],
            "optional-dependencies": {"test": [requirement]},
        },
        "tool": {"uv": {"extra-build-dependencies": {"mamba-ssm": build_deps}}},
    }

    temp_dir = _write_temp_pyproject(data, tmp_path, [requirement])
    try:
        with (temp_dir / "pyproject.toml").open("rb") as f:
            result = tomllib.load(f)
        assert result["project"] == data["project"]
        assert result["tool"]["uv"]["exclude-dependencies"] == [requirement]
        assert result["tool"]["uv"]["extra-build-dependencies"]["mamba-ssm"] == build_deps
    finally:
        shutil.rmtree(temp_dir)
