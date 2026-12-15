"""Dependency and ownership checks for the pinned retrieval SDG package."""

from __future__ import annotations

import tomllib

from .conftest import REPO_ROOT

EMBED_DIR = REPO_ROOT / "src" / "nemotron" / "recipes" / "embed"
PACKAGE_NAME = "data-designer-retrieval-sdg"
PACKAGE_VERSION = "0.4.0"
PACKAGE_INDEX = "https://nvidia-nemo.github.io/DataDesignerPlugins/simple/"
PACKAGE_GIT = "https://github.com/NVIDIA-NeMo/DataDesignerPlugins.git"
PACKAGE_REV = "dfc874bbbee0e2c19813218c66751ab92b79dc93"
DATA_DESIGNER_VERSION = "0.9.7"
PACKAGE_STAGES = ("stage0_sdg", "stage1_data_prep")


def test_generation_and_conversion_pin_the_same_plugin_commit() -> None:
    for stage_name in PACKAGE_STAGES:
        stage_dir = EMBED_DIR / stage_name
        project = tomllib.loads((stage_dir / "pyproject.toml").read_text())
        lock = tomllib.loads((stage_dir / "uv.lock").read_text())
        extra = "[multimodal]" if stage_name == "stage0_sdg" else ""
        assert f"{PACKAGE_NAME}{extra}=={PACKAGE_VERSION}" in project["project"]["dependencies"]
        assert f"data-designer=={DATA_DESIGNER_VERSION}" in project["project"]["dependencies"]
        uv = project["tool"]["uv"]
        assert uv["sources"][PACKAGE_NAME] == {
            "git": PACKAGE_GIT,
            "rev": PACKAGE_REV,
            "subdirectory": f"plugins/{PACKAGE_NAME}",
        }
        assert {"name": "data-designer-plugins", "url": PACKAGE_INDEX, "explicit": True} in uv["index"]

        package = next(item for item in lock["package"] if item["name"] == PACKAGE_NAME)
        assert package["version"] == PACKAGE_VERSION
        assert package["source"] == {
            "git": f"{PACKAGE_GIT}?subdirectory=plugins%2F{PACKAGE_NAME}&rev={PACKAGE_REV}#{PACKAGE_REV}"
        }

        data_designer = next(item for item in lock["package"] if item["name"] == "data-designer")
        assert data_designer["version"] == DATA_DESIGNER_VERSION


def test_recipe_no_longer_owns_retrieval_sdg_implementations() -> None:
    assert not (EMBED_DIR / "stage0_sdg" / "vendor" / "retriever-sdg").exists()
    assert not (EMBED_DIR / "stage1_data_prep" / "scripts" / "convert_to_retriever_data.py").exists()
