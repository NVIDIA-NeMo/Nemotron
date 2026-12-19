# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The quality classifiers accept English labels from both versions of FastTextLangId."""

import json
import runpy
from pathlib import Path

import pytest


def test_quality_classification_keeps_english(tmp_path, monkeypatch):
    pytest.importorskip("nemo_curator.stages.text.classifiers.fineweb_edu")
    pytest.importorskip("fasttext")
    from nemo_curator.pipeline import Pipeline

    recipe_dir = Path(__file__).resolve().parents[2] / "src/nemotron/recipes/data/curation/nemotron-cc"
    recipe = runpy.run_path(str(recipe_dir / "step_3-quality_classification.py"))
    source = tmp_path / "documents.jsonl"
    labels = ["FR", "en", "EN", "de", None]
    source.write_text("".join(json.dumps({"id": i, "language": lang}) + "\n" for i, lang in enumerate(labels)))

    def run_until_classifiers(pipeline):
        reader, language_filter = pipeline.stages[:2]
        partition, read_jsonl = reader.decompose()
        (file_group,) = partition.process(None)
        selected = language_filter.process(read_jsonl.process(file_group))
        assert selected.to_pandas()[["id", "language"]].values.tolist() == [[1, "en"], [2, "EN"]]
        return [selected]

    # Stop before the quality models are downloaded or run.
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda **kwargs: str(tmp_path / "quality.bin"))
    monkeypatch.setattr(Pipeline, "run", run_until_classifiers)
    args = recipe["attach_args"]().parse_args(
        ["--classify", "--input-dir", str(source), "--output-dir", str(tmp_path)]
    )
    recipe["run_classification"](args)
