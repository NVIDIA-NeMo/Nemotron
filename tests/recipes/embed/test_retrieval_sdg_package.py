"""Dependency and ownership checks for the pinned retrieval SDG package."""

from __future__ import annotations

import tomllib

from .conftest import REPO_ROOT

EMBED_DIR = REPO_ROOT / "src" / "nemotron" / "recipes" / "embed"
PACKAGE_NAME = "data-designer-retrieval-sdg"
PACKAGE_VERSION = "0.3.0"
# The source and the incompatible published wheel both report 0.3.0.
PLUGIN_REV = "637e12ba986c788d7f715e49da03eda7eeca2c8b"
PACKAGE_SOURCE = {
    "url": f"https://github.com/NVIDIA-NeMo/DataDesignerPlugins/archive/{PLUGIN_REV}.tar.gz",
    "subdirectory": f"plugins/{PACKAGE_NAME}",
}
PACKAGE_SDIST_HASH = "sha256:61a3201bd517513c69e1f99660bfef547aff721481a0c2648c79d1edd844ba07"
DATA_DESIGNER_VERSION = "1.2.0"
PACKAGE_STAGES = ("stage0_sdg", "stage1_data_prep")


def test_generation_and_conversion_pin_the_same_package() -> None:
    for stage_name in PACKAGE_STAGES:
        stage_dir = EMBED_DIR / stage_name
        project = tomllib.loads((stage_dir / "pyproject.toml").read_text())
        lock = tomllib.loads((stage_dir / "uv.lock").read_text())
        extra = "[multimodal]" if stage_name == "stage0_sdg" else ""
        assert f"{PACKAGE_NAME}{extra}=={PACKAGE_VERSION}" in project["project"]["dependencies"]
        assert f"data-designer=={DATA_DESIGNER_VERSION}" in project["project"]["dependencies"]
        uv = project["tool"]["uv"]
        assert uv["sources"][PACKAGE_NAME] == PACKAGE_SOURCE

        package = next(item for item in lock["package"] if item["name"] == PACKAGE_NAME)
        assert package["version"] == PACKAGE_VERSION
        assert package["source"] == PACKAGE_SOURCE
        assert package["sdist"]["hash"] == PACKAGE_SDIST_HASH

        data_designer = next(item for item in lock["package"] if item["name"] == "data-designer")
        assert data_designer["version"] == DATA_DESIGNER_VERSION


def test_recipe_no_longer_owns_retrieval_sdg_implementations() -> None:
    assert not (EMBED_DIR / "stage0_sdg" / "vendor" / "retriever-sdg").exists()
    assert not (EMBED_DIR / "stage1_data_prep" / "scripts" / "convert_to_retriever_data.py").exists()
