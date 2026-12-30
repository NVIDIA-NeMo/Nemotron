"""Regression tests for rewrite_paths_for_remote path-boundary matching."""

from __future__ import annotations

from pathlib import Path

from nemo_runspec.utils import rewrite_paths_for_remote

REPO_ROOT = "/local/repo"


def test_rewrite_path_inside_repo() -> None:
    assert rewrite_paths_for_remote("/local/repo/src/config.yaml", REPO_ROOT) == "/nemo_run/code/src/config.yaml"


def test_rewrite_exact_repo_root() -> None:
    assert rewrite_paths_for_remote("/local/repo", REPO_ROOT) == "/nemo_run/code/"


def test_preserve_sibling_path_with_hyphen_suffix() -> None:
    sibling = "/local/repo-backup/config.yaml"
    assert rewrite_paths_for_remote(sibling, REPO_ROOT) == sibling


def test_preserve_sibling_path_with_extra_characters() -> None:
    sibling = "/local/repo2/config.yaml"
    assert rewrite_paths_for_remote(sibling, REPO_ROOT) == sibling


def test_preserve_unrelated_absolute_path() -> None:
    assert rewrite_paths_for_remote("/other/path/file.txt", REPO_ROOT) == "/other/path/file.txt"


def test_preserve_relative_and_non_path_strings() -> None:
    assert rewrite_paths_for_remote("relative/config.yaml", REPO_ROOT) == "relative/config.yaml"
    assert rewrite_paths_for_remote("not-a-path", REPO_ROOT) == "not-a-path"


def test_rewrite_nested_dicts_and_lists() -> None:
    obj = {
        "inside": "/local/repo/config.yaml",
        "siblings": ["/local/repo-backup/config.yaml", "/local/repo2/config.yaml"],
        "nested": {"child": "/local/repo/src/train.py", "keep": "plain-text"},
    }
    assert rewrite_paths_for_remote(obj, REPO_ROOT) == {
        "inside": "/nemo_run/code/config.yaml",
        "siblings": ["/local/repo-backup/config.yaml", "/local/repo2/config.yaml"],
        "nested": {"child": "/nemo_run/code/src/train.py", "keep": "plain-text"},
    }


def test_preserve_interpolations_and_rewrite_pwd() -> None:
    assert rewrite_paths_for_remote("${oc.env:PWD}/src/main.py", REPO_ROOT) == "/nemo_run/code/src/main.py"
    assert rewrite_paths_for_remote("${oc.env:NEMO_RUN_DIR}/output", REPO_ROOT) == "/nemo_run/output"


def test_root_slash_rewrites_absolute_paths() -> None:
    assert rewrite_paths_for_remote("/tmp/x", "/") == "/nemo_run/code/tmp/x"
    assert rewrite_paths_for_remote("/", "/") == "/nemo_run/code/"


def test_empty_root_keeps_prefix_rewrite_behavior() -> None:
    assert rewrite_paths_for_remote("/tmp/x", "") == "/nemo_run/code/tmp/x"
    assert rewrite_paths_for_remote("plain", "") == "/nemo_run/code/plain"


def test_trailing_slash_root_matches_children_only() -> None:
    assert rewrite_paths_for_remote("/local/repo/src/config.yaml", "/local/repo/") == "/nemo_run/code/src/config.yaml"
    assert rewrite_paths_for_remote("/local/repo", "/local/repo/") == "/local/repo"
    assert (
        rewrite_paths_for_remote("/local/repo-backup/config.yaml", "/local/repo/") == "/local/repo-backup/config.yaml"
    )


def test_path_repo_root_is_accepted() -> None:
    assert (
        rewrite_paths_for_remote("/local/repo/src/config.yaml", Path("/local/repo"))
        == "/nemo_run/code/src/config.yaml"
    )
    assert rewrite_paths_for_remote("/local/repo2/config.yaml", Path("/local/repo")) == "/local/repo2/config.yaml"


def test_preserve_scalars() -> None:
    assert rewrite_paths_for_remote(42, REPO_ROOT) == 42
    assert rewrite_paths_for_remote(None, REPO_ROOT) is None
