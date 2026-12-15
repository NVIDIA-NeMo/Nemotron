# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import tomllib
import yaml

from nemo_runspec.config import load_pydantic_config
from nemotron.kit.artifacts.embed import EmbedModelArtifact
from nemotron.recipes.embed.stage2_finetune import train as embed_train
from nemotron.recipes.embed.stage3_eval.eval import EvalConfig as EmbedEvalConfig
from nemotron.recipes.embed.stage5_deploy.deploy import DeployConfig as EmbedDeployConfig
from nemotron.recipes.rerank.stage2_finetune import train as rerank_train


def _namespace_config() -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=SimpleNamespace(),
        dataset=SimpleNamespace(),
        dataloader=SimpleNamespace(dataset=SimpleNamespace(), collate_fn=SimpleNamespace()),
        step_scheduler=SimpleNamespace(),
        optimizer=SimpleNamespace(to_yaml_dict=lambda: {}),
        lr_scheduler=SimpleNamespace(),
        checkpoint=SimpleNamespace(),
    )


def _install_recipe(
    monkeypatch: pytest.MonkeyPatch,
    *,
    recipe_name: str,
    captured: dict[str, Any],
) -> None:
    class Recipe:
        def __init__(self, cfg: Any) -> None:
            captured["config"] = cfg

        def setup(self) -> None:
            pass

        def run_train_validation_loop(self) -> None:
            pass

    root = ModuleType("nemo_automodel")
    components = ModuleType("nemo_automodel.components")
    config = ModuleType("nemo_automodel.components.config")
    loader = ModuleType("nemo_automodel.components.config.loader")
    loader.ConfigNode = object
    recipes = ModuleType("nemo_automodel.recipes")
    retrieval = ModuleType("nemo_automodel.recipes.retrieval")
    setattr(retrieval, recipe_name, Recipe)
    for name, module in {
        "nemo_automodel": root,
        "nemo_automodel.components": components,
        "nemo_automodel.components.config": config,
        "nemo_automodel.components.config.loader": loader,
        "nemo_automodel.recipes": recipes,
        "nemo_automodel.recipes.retrieval": retrieval,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def _mined_training_file(tmp_path: Path) -> Path:
    path = tmp_path / "train.json"
    path.write_text(
        json.dumps(
            {
                "corpus": {"path": "corpus/train"},
                "data": [
                    {
                        "question_id": "q1",
                        "question": "What is shown?",
                        "pos_doc": [{"id": "p1"}],
                        "neg_doc": [
                            {"id": "n1", "score": 0.3},
                            {"id": "n2", "score": 0.2},
                            {"id": "n3", "score": 0.1},
                        ],
                        "negative_mining_performed": True,
                        "relevance_judgements_complete": False,
                        "unlisted_document_disposition": "unjudged",
                    }
                ],
            }
        )
    )
    return path


def test_embed_vl_base_matches_automodel_mr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embed_train, "_can_import_fused_adam", lambda: (True, None))
    monkeypatch.setattr(embed_train, "_can_import_flash_adamw", lambda: (False, "not installed"))
    cfg = embed_train.FinetuneConfig(model_family="nemotron_3_5")

    raw, backend = embed_train._load_automodel_config(cfg, lambda value: value)

    assert backend == "fused_adam"
    assert raw["model"]["do_distributed_inbatch_negative"] is False
    assert raw["tokenizer"]["_target_"].endswith("Mistral3BiEncoderProcessor.from_pretrained")
    assert "query_prefix" not in raw["tokenizer"]
    assert "passage_prefix" not in raw["tokenizer"]
    assert "image_longest_edge" not in raw["tokenizer"]
    assert raw["dataset"]["_target_"] == "nemotron.recipes._retrieval.data.NullableImageDatasetConfig"
    assert raw["dataloader"]["collate_fn"]["collator_fn_name"] == "process_queries_documents_biencoder"


@pytest.mark.parametrize("module", [embed_train, rerank_train])
@pytest.mark.parametrize("family", ["text", "nemotron_3_5"])
def test_training_bounds_native_checkpoint_retention(monkeypatch, module, family):
    """Every runtime template keeps one recent checkpoint and its full export."""
    monkeypatch.setattr(module, "_can_import_fused_adam", lambda: (True, None))
    monkeypatch.setattr(module, "_can_import_flash_adamw", lambda: (False, "not installed"))
    config, _ = module._load_automodel_config(module.FinetuneConfig(model_family=family), dict)
    assert config["checkpoint"]["enabled"] is True
    assert config["checkpoint"]["max_recent_checkpoints"] == 1
    assert config["checkpoint"]["save_consolidated"] in (True, "final", "every")
    if family == "nemotron_3_5":
        # Full checkpoints can exceed the upstream one-minute collective timeout.
        assert config["dist_env"]["timeout_minutes"] == 30


def test_vl_flash_adamw_uses_quantized_states_and_full_master_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(embed_train, "_can_import_fused_adam", lambda: (False, "not installed"))
    monkeypatch.setattr(embed_train, "_can_import_flash_adamw", lambda: (True, None))
    cfg = embed_train.FinetuneConfig(model_family="nemotron_3_5", optimizer_backend="flash_adamw")

    raw, backend = embed_train._load_automodel_config(cfg, lambda value: value)

    assert backend == "flash_adamw"
    assert raw["optimizer"]["quantize"] is True
    assert raw["optimizer"]["compress_state_dict"] is False
    assert raw["optimizer"]["master_weight_bits"] == 32
    assert raw["model"]["torch_dtype"] == "bfloat16"


def test_embed_vl_export_metadata_is_vllm_compatible(tmp_path: Path) -> None:
    (tmp_path / "1_Pooling").mkdir()
    (tmp_path / "modules.json").write_text(
        json.dumps(
            [
                {"path": "", "type": "sentence_transformers.base.modules.transformer.Transformer"},
                {"path": "1_Pooling", "type": "sentence_transformers.sentence_transformer.modules.pooling.Pooling"},
                {
                    "path": "2_Normalize",
                    "type": "sentence_transformers.sentence_transformer.modules.normalize.Normalize",
                },
            ]
        )
    )
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 2048}}))
    (tmp_path / "config_sentence_transformers.json").write_text(
        json.dumps({"prompts": {"query": "query: ", "document": "passage: "}})
    )
    cfg = embed_train.FinetuneConfig(
        model_family="nemotron_3_5",
        pooling="avg",
        query_prefix="query: ",
        passage_prefix="passage: ",
    )

    embed_train._repair_vllm_sentence_transformers_metadata(tmp_path, cfg)

    modules = json.loads((tmp_path / "modules.json").read_text())
    pooling = json.loads((tmp_path / "1_Pooling/config.json").read_text())
    sentence_transformers = json.loads((tmp_path / "config_sentence_transformers.json").read_text())
    assert modules[1]["type"] == "sentence_transformers.models.Pooling"
    assert pooling["word_embedding_dimension"] == 2048
    assert pooling["pooling_mode_mean_tokens"] is True
    assert pooling["pooling_mode_lasttoken"] is False
    assert sentence_transformers["prompts"] == {"query": "query:", "document": "passage:"}


def test_embed_vl_runtime_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    base = _namespace_config()
    _install_recipe(monkeypatch, recipe_name="TrainBiEncoderRecipe", captured=captured)
    monkeypatch.setattr(embed_train, "_load_automodel_config", lambda cfg, node: (base, "fused_adam"))
    monkeypatch.setattr(embed_train, "_repair_vllm_sentence_transformers_metadata", lambda model_dir, cfg: None)
    cfg = embed_train.FinetuneConfig(
        model_family="nemotron_3_5",
        base_model="mistralai/Ministral-3-3B-Instruct-2512-BF16",
        train_data_path=_mined_training_file(tmp_path),
        checkpoint_dir=tmp_path / "checkpoints",
        train_n_passages=4,
        global_batch_size=8,
        local_batch_size=1,
        num_epochs=1,
        learning_rate=2.0e-6,
        lr_warmup_steps=0,
        attn_implementation="sdpa",
        passage_max_length=4096,
        use_text_in_document=True,
        require_mined_negatives=True,
        do_distributed_inbatch_negative=False,
        detach_distributed_inbatch_negatives=False,
    )

    embed_train.run_finetune(cfg)

    automodel = captured["config"]
    assert automodel.dataset.data_dir_list == [str(cfg.train_data_path)]
    assert automodel.dataset.use_text_in_document is True
    assert automodel.tokenizer.p_max_length == 4096
    assert automodel.tokenizer.query_prefix == "query:"
    assert automodel.model.do_distributed_inbatch_negative is False
    assert automodel.dataloader.collate_fn.__dict__ == {}


@pytest.mark.parametrize(
    ("module", "recipe_name"),
    [(embed_train, "TrainBiEncoderRecipe"), (rerank_train, "TrainCrossEncoderRecipe")],
)
@pytest.mark.parametrize("rank", ["0", "1"])
def test_checkpoint_preflight_stops_every_rank_before_model_setup(tmp_path, monkeypatch, module, recipe_name, rank):
    captured = {}
    base = _namespace_config()
    optimizer = {"_target_": "flashoptim.FlashAdamW", "quantize": False, "master_weight_bits": 32}
    base.optimizer.to_yaml_dict = lambda: optimizer
    _install_recipe(monkeypatch, recipe_name=recipe_name, captured=captured)
    monkeypatch.setattr(module, "_load_automodel_config", lambda cfg, node: (base, "fused_adam"))
    monkeypatch.setenv("RANK", rank)
    cfg = module.FinetuneConfig(
        model_family="nemotron_3_5",
        train_data_path=_mined_training_file(tmp_path),
        checkpoint_dir=tmp_path / "checkpoints",
        train_n_passages=4,
        attn_implementation="sdpa",
    )

    def fail_preflight(checkpoint_dir, **kwargs):
        assert checkpoint_dir == cfg.checkpoint_dir
        assert kwargs["base_model"] == cfg.base_model
        assert kwargs["optimizer_config"] == optimizer
        assert kwargs["emit"] is (rank == "0")
        raise ValueError("insufficient checkpoint storage")

    monkeypatch.setattr(module, "report_checkpoint_resources", fail_preflight)
    with pytest.raises(ValueError, match="insufficient checkpoint storage"):
        module.run_finetune(cfg)
    assert "config" not in captured


def test_embed_vl_runtime_omits_checkpoint_owned_processor_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}
    base = _namespace_config()
    _install_recipe(monkeypatch, recipe_name="TrainBiEncoderRecipe", captured=captured)
    monkeypatch.setattr(embed_train, "_load_automodel_config", lambda cfg, node: (base, "fused_adam"))
    monkeypatch.setattr(embed_train, "_repair_vllm_sentence_transformers_metadata", lambda model_dir, cfg: None)
    cfg = embed_train.FinetuneConfig(
        model_family="nemotron_3_5",
        train_data_path=_mined_training_file(tmp_path),
        checkpoint_dir=tmp_path / "checkpoints",
        train_n_passages=4,
        global_batch_size=8,
        local_batch_size=1,
        num_epochs=1,
        query_prefix=None,
        passage_prefix=None,
        image_longest_edge=None,
        require_mined_negatives=True,
    )

    embed_train.run_finetune(cfg)

    tokenizer = captured["config"].tokenizer
    assert "query_prefix" not in tokenizer.__dict__
    assert "passage_prefix" not in tokenizer.__dict__
    assert "image_longest_edge" not in tokenizer.__dict__


@pytest.mark.parametrize("profile", ["nemotron-3", "nemotron-3.5"])
def test_embed_exact_step_dotlist_reaches_native_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    monkeypatch.setenv("NEMOTRON_3_5_EMBED_MODEL", "nvidia/test-nemotron-3.5-embed")
    captured: dict[str, Any] = {}
    saved_artifacts: list[EmbedModelArtifact] = []
    base = _namespace_config()
    _install_recipe(monkeypatch, recipe_name="TrainBiEncoderRecipe", captured=captured)
    monkeypatch.setattr(embed_train, "_load_automodel_config", lambda cfg, node: (base, "fused_adam"))
    monkeypatch.setattr(embed_train, "_repair_vllm_sentence_transformers_metadata", lambda model_dir, cfg: None)
    monkeypatch.setattr(
        EmbedModelArtifact,
        "save",
        lambda self, name=None: saved_artifacts.append(self),
    )
    data = _mined_training_file(tmp_path)
    cfg = embed_train.load_config(
        embed_train.STAGE_PATH / "config" / f"{profile}.yaml",
        [
            "num_epochs=null",
            "max_steps=7",
            f"train_data_path={data}",
            f"checkpoint_dir={tmp_path / 'checkpoints'}",
            "attn_implementation=sdpa",
        ],
        embed_train.FinetuneConfig,
    )

    embed_train.run_finetune(cfg)

    automodel = captured["config"]
    assert cfg.num_epochs is None
    assert cfg.max_steps == 7
    assert automodel.step_scheduler.num_epochs is None
    assert automodel.step_scheduler.max_steps == 7
    assert len(saved_artifacts) == 1
    assert saved_artifacts[0].num_epochs is None
    assert saved_artifacts[0].max_steps == 7
    assert saved_artifacts[0].metadata["max_steps"] == 7


def test_embed_epoch_mode_explicitly_clears_native_max_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    base = _namespace_config()
    base.step_scheduler.max_steps = 999
    _install_recipe(monkeypatch, recipe_name="TrainBiEncoderRecipe", captured=captured)
    monkeypatch.setattr(embed_train, "_load_automodel_config", lambda cfg, node: (base, "fused_adam"))
    cfg = embed_train.FinetuneConfig(
        train_data_path=_mined_training_file(tmp_path),
        checkpoint_dir=tmp_path / "checkpoints",
        num_epochs=2,
        attn_implementation="sdpa",
    )

    embed_train.run_finetune(cfg)

    automodel = captured["config"]
    assert automodel.step_scheduler.num_epochs == 2
    assert automodel.step_scheduler.max_steps is None


def test_vl_stages_pin_their_selected_automodel_runtime() -> None:
    with (Path(embed_train.__file__).parent / "pyproject.toml").open("rb") as stream:
        embed_project = tomllib.load(stream)
    extras = embed_project["project"]["optional-dependencies"]
    assert "transformers==5.18.0" in extras["text"]
    assert "transformers==5.18.0" in extras["vl"]
    sources = embed_project["tool"]["uv"]["sources"]["nemo-automodel"]
    assert {entry["extra"]: entry["url"] for entry in sources} == {
        "text": ("https://github.com/NVIDIA-NeMo/Automodel/archive/497b995339e234fc492368e8c470669a04cdb9b7.tar.gz"),
        "vl": ("https://github.com/NVIDIA-NeMo/Automodel/archive/497b995339e234fc492368e8c470669a04cdb9b7.tar.gz"),
    }


@pytest.mark.parametrize("module", [embed_train, rerank_train])
def test_multimodal_training_schedule_matches_native_template(module, monkeypatch):
    monkeypatch.setattr(module, "_can_import_fused_adam", lambda: (False, "unavailable"))
    monkeypatch.setattr(module, "_can_import_flash_adamw", lambda: (True, None))
    cfg = load_pydantic_config(module.STAGE_PATH / "config/nemotron-3.5.yaml", [], module.FinetuneConfig)
    native, _ = module._load_automodel_config(cfg, dict)
    schedule = native["step_scheduler"]

    assert cfg.learning_rate == native["optimizer"]["lr"] == 5e-6
    assert cfg.lr_warmup_steps == native["lr_scheduler"]["lr_warmup_steps"] == 100
    assert cfg.global_batch_size == schedule["global_batch_size"] == 8
    assert cfg.local_batch_size == schedule["local_batch_size"] == 1
    assert cfg.checkpoint_every_steps == schedule["ckpt_every_steps"]
    assert cfg.val_every_steps == schedule["val_every_steps"]


def test_public_profiles_declare_dependency_and_safe_data_contract() -> None:
    root = Path(embed_train.__file__).parents[2]
    raw = yaml.safe_load((root / "embed/stage2_finetune/config/nemotron-3.5.yaml").read_text())
    assert raw["model_family"] == "nemotron_3_5"
    assert raw["do_distributed_inbatch_negative"] is False
    assert raw["require_mined_negatives"] is True
    assert raw["use_text_in_document"] is True
    assert raw["flash_adamw_master_weight_bits"] == 32
    assert "NEMOTRON_3_5_TRAIN_DATA" in raw["train_data_path"]
    assert raw["base_model"] == "${oc.env:NEMOTRON_3_5_EMBED_MODEL,nvidia/Nemotron-3.5-Embed-1B-BF16}"

    embed_prep = yaml.safe_load((root / "embed/stage1_data_prep/config/nemotron-3.5.yaml").read_text())
    assert embed_prep["passage_max_length"] == raw["passage_max_length"] == 4096
    assert embed_prep["query_max_length"] == raw["query_max_length"] == 512
    assert embed_prep["mining_backend"] == "automodel"
    assert embed_prep["mining_use_images"] is True
    assert embed_prep["hard_negatives_to_mine"] >= 3
    assert embed_prep["sdg_input_path"].endswith("/stage0_sdg/generation_result.json")
    assert embed_prep["retrieval_view"] == "mixed"
    assert embed_prep["train_input_file"] is None


def test_preview_eval_and_deploy_profiles_are_vllm_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEMOTRON_3_5_EMBED_MODEL", "nvidia/test-nemotron-3.5-embed")
    root = Path(embed_train.__file__).parents[2]
    embed_eval = load_pydantic_config(
        root / "embed/stage3_eval/config/nemotron-3.5.yaml",
        [],
        EmbedEvalConfig,
    )
    embed_deploy = load_pydantic_config(
        root / "embed/stage5_deploy/config/nemotron-3.5.yaml",
        [],
        EmbedDeployConfig,
    )
    assert embed_eval.passage_max_length == 4096
    assert embed_eval.query_max_length == 512
    assert embed_eval.embedding_api_backend == "vllm"
    assert embed_eval.nim_model == "nvidia/test-nemotron-3.5-embed"
    assert embed_deploy.backend == "vllm"
    assert embed_deploy.vllm_runner == "pooling"
    assert embed_deploy.vllm_max_model_len == 8192


@pytest.mark.parametrize("family", ["text", "nemotron_3_5"])
def test_rerank_multimodal_config_and_flash_optimizer(monkeypatch, family):
    monkeypatch.setattr(rerank_train, "_can_import_fused_adam", lambda: (False, "unavailable"))
    monkeypatch.setattr(rerank_train, "_can_import_flash_adamw", lambda: (True, None))
    cfg = rerank_train.FinetuneConfig(model_family=family, optimizer_backend="flash_adamw")
    raw, backend = rerank_train._load_automodel_config(cfg, lambda value: value)
    assert backend == "flash_adamw"
    assert raw["optimizer"]["quantize"] is False
    assert raw["optimizer"]["master_weight_bits"] == 32
    if family == "nemotron_3_5":
        assert raw["model"]["key_mapping"] == {r"^language_model\.score\.weight$": "score.weight"}
        assert raw["model"]["is_causal"] is False
        assert raw["temperature"] == 1.0
        assert raw["tokenizer"]["_target_"].endswith("Mistral3BiEncoderProcessor.from_pretrained")
        assert raw["tokenizer"]["use_prompt_template"] is True
        assert raw["tokenizer"]["image_longest_edge"] == 1120
        assert raw["dataloader"]["collate_fn"]["collator_fn_name"] == "process_queries_documents_crossencoder"
        assert raw["dataset"]["model_type"] == "cross_encoder"
        assert raw["dataset"]["use_text_in_document"] is True
        assert raw["distributed"]["defer_fsdp_grad_sync"] is False
        assert raw["checkpoint"]["save_consolidated"] == "final"


@pytest.mark.parametrize("family", ["text", "nemotron_3_5"])
def test_rerank_routes_processor_and_revision(tmp_path, monkeypatch, family):
    captured = {}
    base = _namespace_config()
    _install_recipe(monkeypatch, recipe_name="TrainCrossEncoderRecipe", captured=captured)
    monkeypatch.setattr(rerank_train, "_load_automodel_config", lambda cfg, node: (base, "fused_adam"))
    cfg = rerank_train.FinetuneConfig(
        model_family=family,
        model_revision="3beced21c39e9b7749480654af0a73fa9b343d4d",
        train_data_path=_mined_training_file(tmp_path),
        checkpoint_dir=tmp_path / "checkpoints",
        train_n_passages=4,
        num_epochs=1,
        rerank_max_length=4096,
        temperature=0.05,
        attn_implementation="sdpa",
    )
    rerank_train.run_finetune(cfg)
    native = captured["config"]
    assert native.model.revision == native.tokenizer.revision == cfg.model_revision
    assert native.model.temperature == 0.05
    assert native.dataset.n_passages == 4
    if family == "nemotron_3_5":
        assert native.tokenizer.rerank_max_length == 4096
        assert not hasattr(native.dataloader.collate_fn, "prompt_template")
    else:
        assert native.dataloader.collate_fn.rerank_max_length == 4096
        assert native.dataloader.collate_fn.prompt_template == cfg.prompt_template


def test_rerank_rejects_invalid_vl_data_before_model_import(tmp_path, monkeypatch):
    data = _mined_training_file(tmp_path)
    payload = json.loads(data.read_text())
    payload["data"][0]["neg_doc"] = []
    data.write_text(json.dumps(payload))
    cfg = rerank_train.FinetuneConfig(model_family="nemotron_3_5", train_data_path=data, train_n_passages=4)
    with pytest.raises(ValueError, match="negatives"):
        rerank_train.run_finetune(cfg)


def test_rerank_vl_rejects_unsupported_flash_attention() -> None:
    with pytest.raises(ValueError, match="Multimodal Flash Attention 2"):
        rerank_train.FinetuneConfig(model_family="nemotron_3_5", attn_implementation="flash_attention_2")


def test_rerank_vl_automatic_attention_uses_sdpa_even_with_flash_installed(tmp_path, monkeypatch) -> None:
    captured = {}
    base = _namespace_config()
    _install_recipe(monkeypatch, recipe_name="TrainCrossEncoderRecipe", captured=captured)
    monkeypatch.setattr(rerank_train, "_load_automodel_config", lambda cfg, node: (base, "fused_adam"))
    monkeypatch.setitem(sys.modules, "flash_attn", ModuleType("flash_attn"))
    cfg = rerank_train.FinetuneConfig(
        model_family="nemotron_3_5",
        train_data_path=_mined_training_file(tmp_path),
        checkpoint_dir=tmp_path / "checkpoints",
        train_n_passages=4,
    )
    rerank_train.run_finetune(cfg)
    assert captured["config"].model.attn_implementation == "sdpa"


def test_released_reranker_profile_and_runtime_pin():
    stage = Path(rerank_train.__file__).parent
    cfg = load_pydantic_config(stage / "config/nemotron-3.5.yaml", [], rerank_train.FinetuneConfig)
    assert cfg.base_model == "nvidia/Nemotron-3.5-Rerank-1B-BF16"
    assert cfg.model_revision == "3beced21c39e9b7749480654af0a73fa9b343d4d"
    assert cfg.model_family == "nemotron_3_5" and cfg.temperature == 0.05
    legacy = load_pydantic_config(stage / "config/default.yaml", [], rerank_train.FinetuneConfig)
    assert cfg.checkpoint_dir != legacy.checkpoint_dir
    assert cfg.checkpoint_dir.parts[-4:] == ("rerank", "nemotron-3.5", "stage2_finetune", "checkpoints")
    project = tomllib.loads((stage / "pyproject.toml").read_text())
    assert project["tool"]["uv"]["sources"]["nemo-automodel"]["url"].endswith(
        "/497b995339e234fc492368e8c470669a04cdb9b7.tar.gz"
    )
    assert "torchvision>=0.25,<0.26" in project["project"]["dependencies"]
