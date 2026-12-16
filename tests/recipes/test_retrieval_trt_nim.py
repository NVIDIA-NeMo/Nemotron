# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the Stage 4/5 Retriever contract without Docker, GPU libraries or downloads."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from nemo_runspec.config import load_pydantic_config
from nemotron.recipes._retrieval.start_trt_nim import configure_tokenizer
from nemotron.recipes._retrieval.trt_nim import package_trt_tokenizer, trt_nim_args
from nemotron.recipes.embed.stage4_export import export as embed_export
from nemotron.recipes.embed.stage5_deploy import deploy as embed
from nemotron.recipes.rerank.stage4_export import export as rerank_export
from nemotron.recipes.rerank.stage5_deploy import deploy as rerank


@pytest.mark.parametrize(
    ("overrides", "dynamic"),
    [([], True), (["export_to_trt=true"], False), (["export_to_trt=true", "use_dimension_arg=true"], True)],
)
def test_llama_output_dimensions(overrides, dynamic):
    cfg = load_pydantic_config(embed_export.STAGE_PATH / "config/llama.yaml", overrides, embed_export.ExportConfig)
    assert cfg.use_dimension_arg is dynamic


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "checkpoint"
    path.mkdir()
    (path / "tokenizer_config.json").write_text('{"model_max_length": 8192, "pad_token": "pad"}')
    (path / "tokenizer.json").write_text('{"vocab": {}}')
    return path


@pytest.mark.parametrize(
    ("role", "export", "deploy", "limit"),
    [("embed", embed_export, embed, 768), ("rerank", rerank_export, rerank, 1536)],
)
def test_export_to_deploy(role, export, deploy, limit, checkpoint, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    if role == "rerank":
        (checkpoint / "special_tokens_map.json").write_text('{"pad_token": {"content": "pad"}}')

    def create_engine(exporter, cfg):
        (cfg.trt_model_path / "model.plan").write_bytes(b"plan")

    loader = "load_embedding_model" if role == "embed" else "load_reranker_model"
    monkeypatch.setattr(export, loader, lambda **kwargs: (object(), object()))
    monkeypatch.setattr(export, "export_to_onnx", lambda *args: object())
    monkeypatch.setattr(export, "verify_onnx_export", lambda *args: True)
    monkeypatch.setattr(export, "export_onnx_to_tensorrt", create_engine)
    directory = tmp_path / "custom"
    cfg = load_pydantic_config(
        export.STAGE_PATH / "config/llama.yaml",
        [
            f"model_path={checkpoint}",
            f"output_dir={tmp_path}",
            f"onnx_export_path={tmp_path}/onnx",
            f"trt_model_path={directory}",
            "export_to_trt=true",
            f"trt_max_seq_len={limit}",
        ],
        export.ExportConfig,
    )
    assert export.run_export(cfg)["trt_path"] == str(directory)
    tok = directory / "tokenizer"
    assert json.loads((checkpoint / "tokenizer_config.json").read_text())["model_max_length"] == 8192
    assert json.loads((tok / "tokenizer_config.json").read_text()) == {"model_max_length": limit, "pad_token": "pad"}
    assert json.loads((tok / "special_tokens_map.json").read_text())["pad_token"] == (
        "pad" if role == "embed" else {"content": "pad"}
    )
    overrides = [f"model_dir={directory}"]
    if role == "embed":
        overrides.append("use_onnx=false")
    settings = load_pydantic_config(deploy.STAGE_PATH / "config/llama.yaml", overrides, deploy.DeployConfig)
    command = deploy.build_docker_command(settings)
    if role == "rerank":
        command, _ = command
    assert command[-4:] == [settings.nim_image, "python3", "/opt/start_trt_nim.py", role]
    assert f"{directory.resolve()}/model.plan:/opt/nim/custom_model/model.plan:ro" in command
    assert f"{tok.resolve()}:/opt/recipe-tokenizer:ro" in command
    assert f"{directory.resolve()}:/opt/nim/custom_model:ro" not in command


def test_refuse_missing_stale_or_conflicting_profiles(checkpoint, tmp_path):
    plan = tmp_path / "model.plan"
    plan.write_bytes(b"old")
    with pytest.raises(ValueError, match="Re-run Stage 4"):
        trt_nim_args(tmp_path, "/model", role="embed")
    package_trt_tokenizer(checkpoint, tmp_path, 512, role="embed")
    with pytest.raises(ValueError, match="conflicts"):
        trt_nim_args(tmp_path, "/model", role="embed", max_length=1024)
    with pytest.raises(ValueError, match="inconsistent role"):
        trt_nim_args(tmp_path, "/model", role="rerank")
    plan.write_bytes(b"new")
    with pytest.raises(ValueError, match="checksum mismatch"):
        trt_nim_args(tmp_path, "/model", role="embed")
    plan.write_bytes(b"old")
    (tmp_path / "tokenizer/tokenizer_config.json").write_text('{"model_max_length": 8192}')
    with pytest.raises(ValueError, match="sequence length"):
        trt_nim_args(tmp_path, "/model", role="embed")


def test_container_uses_local_files_for_trt_only(checkpoint, tmp_path, monkeypatch):
    # The real blake3 dependency is supplied by NIM, not the recipe runner.
    monkeypatch.setitem(sys.modules, "blake3", SimpleNamespace(blake3=hashlib.sha256))
    (tmp_path / "model.plan").touch()
    package_trt_tokenizer(checkpoint, tmp_path, 1024, role="rerank")
    tok = tmp_path / "tokenizer"
    files = {f"tokenizer/{p.name}": {} for p in tok.iterdir()}
    files["extra/triton.yaml"] = {"uri": "ngc://extra"}
    profiles = [
        {"tags": {"model_type": kind}, "workspace": {"files": files.copy()}}
        for kind in ("onnx", "tensorrt", "tensorrt")
    ]
    configure_tokenizer({"profiles": profiles}, tok)
    assert profiles[0]["workspace"]["files"] == files
    for profile in profiles[1:]:
        updated = profile["workspace"]["files"]
        assert updated["extra/triton.yaml"] == files["extra/triton.yaml"]
        for p in tok.iterdir():
            assert updated[f"tokenizer/{p.name}"] == {
                "uri": f"{tok.as_uri()}?file={p.name}",
                "checksum": "blake3:" + hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    with pytest.raises(ValueError, match="no TensorRT profile"):
        configure_tokenizer({"profiles": profiles[:1]}, tok)


def test_embedding_nim_requires_aligned_profiles(checkpoint, tmp_path):
    (tmp_path / "model.plan").touch()
    package_trt_tokenizer(checkpoint, tmp_path, 500, role="embed")
    with pytest.raises(ValueError, match="multiple of 64"):
        trt_nim_args(tmp_path, "/model", role="embed")


def test_rerank_incomplete_export_keeps_running_service(tmp_path, monkeypatch):
    (tmp_path / "nim_profile.json").write_text("{}")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(rerank, "check_docker", lambda: True)
    monkeypatch.setattr(rerank, "check_nvidia_docker", lambda: True)
    monkeypatch.setattr(rerank, "stop_existing_container", lambda *args: pytest.fail("stopped healthy service"))
    with pytest.raises(SystemExit) as exc:
        rerank.run_deploy(rerank.DeployConfig(model_dir=tmp_path, replace_existing=True))
    assert exc.value.code == 1


@pytest.mark.parametrize("stock", [True, False])
def test_rerank_stock_and_onnx_keep_default_command(tmp_path, monkeypatch, stock):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    (tmp_path / "model.onnx").touch()
    cfg = rerank.DeployConfig(model_dir=None if stock else tmp_path)
    cmd, _ = rerank.build_docker_command(cfg)
    assert cmd[-1] == cfg.nim_image
    assert (f"{tmp_path.resolve()}:/opt/nim/custom_model:ro" in cmd) is not stock
    assert not any("recipe-tokenizer" in arg for arg in cmd)
