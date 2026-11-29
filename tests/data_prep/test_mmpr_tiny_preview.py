# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests for MMPR-Tiny preview generation from nested Parquet columns."""

import json
import runpy
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.mark.parametrize("entrypoint", ["script", "stage"])
def test_mmpr_tiny_preview_preserves_nested_fields(tmp_path: Path, entrypoint: str) -> None:
    if entrypoint == "script":
        script = Path(__file__).resolve().parents[2] / "scripts" / "prepare_mmpr_tiny_for_vision_rl.py"
        build_preview = runpy.run_path(str(script))["build_preview_jsonl"]
    else:
        pytest.importorskip("cosmos_xenna")
        from nemotron.data_prep.stages.vlm_preference_prep import _build_preview_jsonl as build_preview

    image = tmp_path / "MMPR-Tiny/images/one.png"
    image.parent.mkdir(parents=True)
    image.touch()
    row = {
        "prompt": [{"role": "user", "content": [{"text": "What color?"}]}],
        "reward_model": {"ground_truth": "Blue"},
        "images": [{"path": "images/one.png"}, {"path": "images/two.png"}],
    }
    parquet = tmp_path / "mmpr_tiny.parquet"
    pq.write_table(pa.Table.from_pylist([row, {**row, "images": []}]), parquet)
    preview = tmp_path / "preview.jsonl"

    stats = build_preview(parquet, tmp_path, preview)

    assert stats == {"total_rows": 2, "preview_rows": 1, "multi_image_rows": 1, "invalid_image_field": 1}
    assert json.loads(preview.read_text()) == {
        "images": ["MMPR-Tiny/images/one.png"],
        "question": "What color?",
        "answer": "Blue",
        "task_name": "mmpr_tiny",
    }
