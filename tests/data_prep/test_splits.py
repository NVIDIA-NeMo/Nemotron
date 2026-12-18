# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Tests for shard split distribution and weighted split realization.

Regression coverage for NVIDIA-NeMo/Megatron-Bridge#5080 (§2): fractional
data_blend.json weights must affect the realized blend proportionally rather
than being flattened to a uniform mix.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nemotron.data_prep.utils.splits import (
    distribute_shards_to_splits,
    realize_packed_shards_into_split_dirs,
)


def _write_dataset_shards(root, dataset_name, num_shards, rows_per_shard):
    """Create parquet shards in the pipeline's .../datasets/<name>/<hash>/ layout."""
    shard_dir = root / "datasets" / dataset_name / "confighash"
    shard_dir.mkdir(parents=True)
    prefix = shard_dir / "shard"
    for idx in range(num_shards):
        table = pa.table({"input_ids": [[1, 2, 3]] * rows_per_shard, "src": [dataset_name] * rows_per_shard})
        pq.write_table(table, f"{prefix}_{idx:06d}.parquet")
    return str(prefix)


def _realized_rows_by_dataset(split_dir):
    """Count realized rows per source dataset in a split directory."""
    counts: dict[str, int] = {}
    for link in sorted(split_dir.iterdir()):
        dataset = link.name.split("__")[1]
        rows = pq.ParquetFile(link).metadata.num_rows
        counts[dataset] = counts.get(dataset, 0) + rows
    return counts


def test_rerun_replaces_obsolete_shards_in_each_split(tmp_path):
    prefix = _write_dataset_shards(tmp_path, "alpha", 8, 3)
    out = tmp_path / "out"

    def blend(seed):
        return distribute_shards_to_splits(["1", prefix], 8, valid_shards=2, test_shards=1, seed=seed)

    realize_packed_shards_into_split_dirs(output_dir=out, split_to_paths=blend(1))
    dirs = realize_packed_shards_into_split_dirs(output_dir=out, split_to_paths=blend(2))
    reference = realize_packed_shards_into_split_dirs(output_dir=tmp_path / "fresh", split_to_paths=blend(2))

    for name in dirs:
        actual = sorted(p.resolve() for p in dirs[name].glob("*.parquet"))
        assert actual == sorted(p.resolve() for p in reference[name].glob("*.parquet"))
    assert {p.resolve() for p in dirs["train"].iterdir()}.isdisjoint(p.resolve() for p in dirs["valid"].iterdir())
    train_only = distribute_shards_to_splits(["1", prefix], 8, valid_shards=0, test_shards=0)
    realize_packed_shards_into_split_dirs(output_dir=out, split_to_paths=train_only)
    assert not list(dirs["valid"].iterdir()) and not list(dirs["test"].iterdir())


def test_reweighted_rerun_preserves_unrelated_files_and_links(tmp_path):
    prefix_a = _write_dataset_shards(tmp_path, "alpha", 4, 3)
    prefix_b = _write_dataset_shards(tmp_path, "beta", 4, 3)
    out = tmp_path / "out"
    full = distribute_shards_to_splits(["1", prefix_a, "1", prefix_b], 4, valid_shards=0, test_shards=0)
    dirs = realize_packed_shards_into_split_dirs(output_dir=out, split_to_paths=full)
    note = dirs["train"] / "notes.txt"
    note.write_text("keep")
    link = dirs["train"] / "unrelated.parquet"
    link.symlink_to(note)
    reduced = distribute_shards_to_splits(["3", prefix_a, "1", prefix_b], 4, valid_shards=0, test_shards=0)
    realize_packed_shards_into_split_dirs(output_dir=out, split_to_paths=reduced)
    expected = realize_packed_shards_into_split_dirs(output_dir=tmp_path / "fresh", split_to_paths=reduced)
    actual_links = sorted(p.name for p in dirs["train"].glob("*__*.parquet"))
    assert actual_links == sorted(p.name for p in expected["train"].iterdir())
    assert note.read_text() == "keep" and link.readlink() == note


@pytest.mark.parametrize("use_symlink", [False, True])
def test_refuse_to_replace_unmanaged_output(tmp_path, use_symlink):
    prefix = _write_dataset_shards(tmp_path, "alpha", 1, 3)
    output = tmp_path / "out"
    train = output / "splits" / "train"
    train.mkdir(parents=True)
    collision = train / "000000__alpha__shard_000000.parquet"
    if use_symlink:
        collision.symlink_to(tmp_path / "user-data")
        (tmp_path / "user-data").write_text("original")
    else:
        collision.write_text("original")
    plan = distribute_shards_to_splits(["1", prefix], 1, valid_shards=0, test_shards=0)

    with pytest.raises(FileExistsError, match="unrelated file"):
        realize_packed_shards_into_split_dirs(output_dir=output, split_to_paths=plan)
    assert collision.read_text() == "original" and collision.is_symlink() == use_symlink


def test_rerun_recognizes_versioned_and_original_link_names(tmp_path):
    prefix = _write_dataset_shards(tmp_path, "alpha", 2, 3)
    output = tmp_path / "out"
    train = output / "splits" / "train"
    train.mkdir(parents=True)
    source = Path(f"{prefix}_000001.parquet")
    (train / source.name).symlink_to(source)
    foreign = tmp_path / "private" / "shard_000000.parquet"
    foreign.parent.mkdir()
    (train / foreign.name).symlink_to(foreign)

    paths = distribute_shards_to_splits(["1", prefix], 2, valid_shards=0, test_shards=0)
    realize_packed_shards_into_split_dirs(output_dir=output, split_to_paths=paths)
    assert not (train / source.name).is_symlink()
    assert (train / foreign.name).readlink() == foreign
    assert source.is_file() and len(list(train.glob("*__*.parquet"))) == 2


@pytest.mark.skipif(os.name != "posix", reason="POSIX split publication lock")
def test_concurrent_reruns_leave_one_complete_plan(tmp_path):
    prefix = _write_dataset_shards(tmp_path, "alpha", 12, 3)
    plans = [
        distribute_shards_to_splits(["1", prefix], 12, valid_shards=3, test_shards=3, seed=seed) for seed in (19, 23)
    ]

    def contents(dirs):
        return {name: sorted((p.name, p.resolve()) for p in path.iterdir()) for name, path in dirs.items()}

    references = [
        contents(realize_packed_shards_into_split_dirs(output_dir=tmp_path / str(i), split_to_paths=plan))
        for i, plan in enumerate(plans)
    ]
    start = Barrier(2)

    def publish(plan):
        start.wait(timeout=10)
        return realize_packed_shards_into_split_dirs(output_dir=tmp_path / "shared", split_to_paths=plan)

    with ThreadPoolExecutor(max_workers=2) as workers:
        first, _ = workers.map(publish, plans)
    assert contents(first) in references


class TestDistributeShardsToSplits:
    def test_weights_preserved_in_output(self):
        data_paths = ["0.22", "/data/datasets/a/h/shard", "0.78", "/data/datasets/b/h/shard"]
        result = distribute_shards_to_splits(data_paths, num_shards=4, valid_shards=0, test_shards=0)
        train = result["train"]
        weights = {train[i] for i in range(0, len(train), 2)}
        assert weights == {"0.22", "0.78"}
        assert len(train) == 16  # 2 datasets * 4 shards * (weight, path)

    def test_split_counts(self):
        data_paths = ["1.0", "/data/datasets/a/h/shard"]
        result = distribute_shards_to_splits(data_paths, num_shards=10, valid_shards=2, test_shards=1)
        assert len(result["train"]) // 2 == 7
        assert len(result["valid"]) // 2 == 2
        assert len(result["test"]) // 2 == 1


class TestWeightedRealization:
    def test_uniform_weights_keep_all_shards(self, tmp_path):
        prefix_a = _write_dataset_shards(tmp_path, "alpha", 4, 10)
        prefix_b = _write_dataset_shards(tmp_path, "beta", 4, 10)
        blend = distribute_shards_to_splits(
            ["1.0", prefix_a, "1.0", prefix_b], num_shards=4, valid_shards=0, test_shards=0
        )
        out = tmp_path / "out"
        dirs = realize_packed_shards_into_split_dirs(output_dir=out, split_to_paths=blend)
        counts = _realized_rows_by_dataset(dirs["train"])
        assert counts == {"alpha": 40, "beta": 40}

    def test_fractional_weights_shape_the_mix(self, tmp_path):
        """MB#5080 repro: 0.22/0.78 must not realize as a 50/50 mix."""
        prefix_a = _write_dataset_shards(tmp_path, "alpha", 10, 10)  # 100 rows
        prefix_b = _write_dataset_shards(tmp_path, "beta", 10, 10)  # 100 rows
        blend = distribute_shards_to_splits(
            ["0.22", prefix_a, "0.78", prefix_b], num_shards=10, valid_shards=0, test_shards=0
        )
        out = tmp_path / "out"
        dirs = realize_packed_shards_into_split_dirs(output_dir=out, split_to_paths=blend)
        counts = _realized_rows_by_dataset(dirs["train"])

        # beta (dominant weight) keeps everything; alpha is subsampled toward
        # 0.22/0.78 * 100 ≈ 28 rows (shard granularity: 30).
        assert counts["beta"] == 100
        assert counts["alpha"] < 50, "fractional weight was flattened to a uniform mix"
        share = counts["alpha"] / (counts["alpha"] + counts["beta"])
        assert share == pytest.approx(0.22, abs=0.05)

    def test_zero_weight_source_excluded_upstream(self, tmp_path):
        """Weight 0 sources are dropped before realization (existing behavior)."""
        prefix_a = _write_dataset_shards(tmp_path, "alpha", 2, 5)
        blend = distribute_shards_to_splits(["1.0", prefix_a], num_shards=2, valid_shards=0, test_shards=0)
        out = tmp_path / "out"
        dirs = realize_packed_shards_into_split_dirs(output_dir=out, split_to_paths=blend)
        counts = _realized_rows_by_dataset(dirs["train"])
        assert counts == {"alpha": 10}

    def test_uniform_weights_never_subsample_unequal_sources(self, tmp_path):
        """Uniform weights preserve the historical keep-everything behavior.

        Weighted subsampling only engages for non-uniform weights: the default
        all-1.0 blend must keep consuming every packed shard, even when source
        sizes differ, so existing recipes see no behavior change.
        """
        prefix_a = _write_dataset_shards(tmp_path, "alpha", 10, 30)  # 300 rows
        prefix_b = _write_dataset_shards(tmp_path, "beta", 10, 10)  # 100 rows
        blend = distribute_shards_to_splits(
            ["1.0", prefix_a, "1.0", prefix_b], num_shards=10, valid_shards=0, test_shards=0
        )
        out = tmp_path / "out"
        dirs = realize_packed_shards_into_split_dirs(output_dir=out, split_to_paths=blend)
        counts = _realized_rows_by_dataset(dirs["train"])
        assert counts == {"alpha": 300, "beta": 100}

    def test_fractional_weights_with_unequal_sources(self, tmp_path):
        """Non-uniform weights are mix shares, independent of raw source sizes."""
        prefix_a = _write_dataset_shards(tmp_path, "alpha", 10, 30)  # 300 rows
        prefix_b = _write_dataset_shards(tmp_path, "beta", 10, 10)  # 100 rows
        blend = distribute_shards_to_splits(
            ["0.25", prefix_a, "0.75", prefix_b], num_shards=10, valid_shards=0, test_shards=0
        )
        out = tmp_path / "out"
        dirs = realize_packed_shards_into_split_dirs(output_dir=out, split_to_paths=blend)
        counts = _realized_rows_by_dataset(dirs["train"])

        # beta (100 rows / 0.75 share) caps the total at ~133 rows; alpha
        # contributes ~33 rows for a 25/75 mix despite being 3x larger.
        assert counts["beta"] == 100
        share = counts["alpha"] / (counts["alpha"] + counts["beta"])
        assert share == pytest.approx(0.25, abs=0.07)
