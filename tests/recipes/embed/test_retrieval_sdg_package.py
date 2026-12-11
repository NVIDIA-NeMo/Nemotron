"""Dependency and ownership checks for the released retrieval SDG package."""

from __future__ import annotations

import tomllib

from .conftest import REPO_ROOT

EMBED_DIR = REPO_ROOT / "src" / "nemotron" / "recipes" / "embed"
PACKAGE_NAME = "data-designer-retrieval-sdg"
PACKAGE_VERSION = "0.3.0"
PACKAGE_INDEX = "https://nvidia-nemo.github.io/DataDesignerPlugins/simple/"
PACKAGE_WHEEL_HASH = "sha256:3a11d179b2f6367aec23973ec4f00a2ec4b9371c2d73628eb19e436d6e5f36c6"
PACKAGE_SDIST_HASH = "sha256:8794ce81668c7e3b42eb3691ea44f045eb086b2e9b4c2bd35dc0205f12436b68"
DATA_DESIGNER_VERSION = "0.9.7"
PACKAGE_STAGES = ("stage0_sdg", "stage1_data_prep")


def test_generation_and_conversion_pin_the_same_released_package() -> None:
    for stage_name in PACKAGE_STAGES:
        stage_dir = EMBED_DIR / stage_name
        project = tomllib.loads((stage_dir / "pyproject.toml").read_text())
        lock = tomllib.loads((stage_dir / "uv.lock").read_text())
        extra = "[multimodal]" if stage_name == "stage0_sdg" else ""
        assert f"{PACKAGE_NAME}{extra}=={PACKAGE_VERSION}" in project["project"]["dependencies"]
        assert f"data-designer=={DATA_DESIGNER_VERSION}" in project["project"]["dependencies"]
        uv = project["tool"]["uv"]
        assert uv["sources"][PACKAGE_NAME] == {"index": "data-designer-plugins"}
        assert {"name": "data-designer-plugins", "url": PACKAGE_INDEX, "explicit": True} in uv["index"]

        package = next(item for item in lock["package"] if item["name"] == PACKAGE_NAME)
        assert package["version"] == PACKAGE_VERSION
        assert package["source"] == {"registry": PACKAGE_INDEX}
        assert package["sdist"]["hash"] == PACKAGE_SDIST_HASH
        assert package["wheels"][0]["hash"] == PACKAGE_WHEEL_HASH

        data_designer = next(item for item in lock["package"] if item["name"] == "data-designer")
        assert data_designer["version"] == DATA_DESIGNER_VERSION


def test_recipe_no_longer_owns_retrieval_sdg_implementations() -> None:
    assert not (EMBED_DIR / "stage0_sdg" / "vendor" / "retriever-sdg").exists()
    assert not (EMBED_DIR / "stage1_data_prep" / "scripts" / "convert_to_retriever_data.py").exists()
