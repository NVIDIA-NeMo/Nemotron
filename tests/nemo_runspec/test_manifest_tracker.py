# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

from nemo_runspec.manifest_tracker import ManifestTracker


def test_concurrent_checkpoints_keep_their_own_version(tmp_path, monkeypatch):
    tracker = ManifestTracker(str(tmp_path))
    writers = 5
    barrier = Barrier(writers, timeout=10)
    original_ls = tracker._fs.ls

    def list_then_start_writers(*args, **kwargs):
        entries = original_ls(*args, **kwargs)
        barrier.wait()
        return entries

    def publish(i):
        return tracker.log_model_checkpoint("model", str(tmp_path / f"run{i}"), i)

    # All writers see the same initial directory listing, then publish normally.
    with monkeypatch.context() as patch:
        patch.setattr(tracker._fs, "ls", list_then_start_writers)
        with ThreadPoolExecutor(max_workers=writers) as pool:
            receipts = list(pool.map(publish, range(writers)))

    versions = [receipt["artifact_id"] for receipt in receipts]
    assert len(set(versions)) == writers
    for i, version in enumerate(versions):
        assert tracker.use_artifact(version, "model") == tmp_path / f"run{i}"
        directory = tmp_path / "model" / version.split(":")[1]
        assert json.loads((directory / "metadata.json").read_text())["iteration"] == i
    assert tracker.use_artifact("model:latest", "model") in [tmp_path / f"run{i}" for i in range(writers)]


def test_two_threads_can_publish_latest_from_the_same_process(tmp_path, monkeypatch):
    tracker = ManifestTracker(str(tmp_path))
    ready = Event()
    barrier = Barrier(2, timeout=10)
    original_mv = tracker._fs.mv

    def wait_before_publishing(source, destination):
        if Path(destination).name == "latest":
            ready.set()
            barrier.wait()
        return original_mv(source, destination)

    monkeypatch.setattr(tracker._fs, "mv", wait_before_publishing)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(tracker.log_model_checkpoint, "model", str(tmp_path / "first"), 1)
        # v1 has its own directory and both files before v2 starts.
        assert ready.wait(timeout=10)
        second = pool.submit(tracker.log_model_checkpoint, "model", str(tmp_path / "second"), 2)
        assert first.result()["artifact_id"] == "model:v1"
        assert second.result()["artifact_id"] == "model:v2"
    assert tracker.use_artifact("model:latest", "model") in (tmp_path / "first", tmp_path / "second")
