"""Regression tests for Omni3 container-build documentation.

The retired ``nemotron omni3 build`` command must not reappear in the
Omni3 guides, and every documented ``kit slurm build`` recipe/stage pair
must exist in the current builder registry.
"""

from __future__ import annotations

import re
from pathlib import Path

from nemotron.cli.kit.slurm.build import RECIPES

REPO_ROOT = Path(__file__).resolve().parents[3]

DOC_PATHS = (
    REPO_ROOT / "docs" / "nemotron" / "omni3" / "README.md",
    REPO_ROOT / "docs" / "nemotron" / "omni3" / "sft.md",
    REPO_ROOT / "docs" / "nemotron" / "omni3" / "rl.md",
    REPO_ROOT / "docs" / "nemo_runspec" / "nemo-run.md",
    REPO_ROOT / "src" / "nemotron" / "recipes" / "omni3" / "stage0_sft" / "README.md",
    REPO_ROOT / "src" / "nemotron" / "recipes" / "omni3" / "stage1_rl" / "README.md",
)

TRAIN_COMMENT_PATHS = (
    REPO_ROOT / "src" / "nemotron" / "recipes" / "omni3" / "stage0_sft" / "train.py",
    REPO_ROOT / "src" / "nemotron" / "recipes" / "omni3" / "stage1_rl" / "stage1_mpo" / "train.py",
    REPO_ROOT / "src" / "nemotron" / "recipes" / "omni3" / "stage1_rl" / "stage2_text_rl" / "train.py",
    REPO_ROOT / "src" / "nemotron" / "recipes" / "omni3" / "stage1_rl" / "stage3_vision_rl" / "train.py",
)

RETIRED_BUILD_COMMAND = re.compile(
    r"(?:nemotron\s+)?omni3\s+build\b|commands/omni3/build\.py",
    re.IGNORECASE,
)
KIT_BUILD_COMMAND = re.compile(
    r"kit slurm build\s+\S+\s+--recipe\s+(?P<recipe>[^\s|]+)\s+--stage\s+(?P<stage>[^\s`]+)",
)
AUTH_HEADING = "### How the build container authenticates with private registries"


def _read(path: Path) -> str:
    assert path.is_file(), f"missing documentation file: {path}"
    return path.read_text(encoding="utf-8")


def test_omni3_docs_do_not_use_retired_build_command() -> None:
    offenders: list[str] = []
    for path in (*DOC_PATHS, *TRAIN_COMMENT_PATHS):
        for line_no, line in enumerate(_read(path).splitlines(), start=1):
            if RETIRED_BUILD_COMMAND.search(line):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{line_no}: {line.strip()}")
    assert not offenders, "retired Omni3 build command found:\n" + "\n".join(offenders)


def test_documented_kit_slurm_build_recipe_and_stage_are_registered() -> None:
    found: set[tuple[str, str]] = set()
    for path in DOC_PATHS:
        text = _read(path)
        matches = list(KIT_BUILD_COMMAND.finditer(text))
        assert matches, f"{path.relative_to(REPO_ROOT)} does not document a kit slurm build command"
        for match in matches:
            recipe = match.group("recipe")
            raw_stage = match.group("stage").rstrip(".,;:)")
            stages = raw_stage.split("|")
            for stage in stages:
                if stage.startswith("<") or stage.endswith(">"):
                    continue
                assert recipe in RECIPES, f"{path.name}: unknown recipe {recipe!r}"
                assert stage in RECIPES[recipe], (
                    f"{path.name}: unknown stage {stage!r} for recipe {recipe!r}; "
                    f"known stages: {sorted(RECIPES[recipe])}"
                )
                found.add((recipe, stage))

    assert ("omni3", "sft") in found
    assert ("omni3", "rl") in found


def test_private_registry_auth_heading_anchor_is_preserved() -> None:
    text = _read(REPO_ROOT / "docs" / "nemo_runspec" / "nemo-run.md")
    assert AUTH_HEADING in text
