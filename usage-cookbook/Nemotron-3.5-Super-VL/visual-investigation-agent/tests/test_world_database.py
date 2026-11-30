# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Readers can use the last complete world while another worker builds its replacement."""

from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from threading import Event

import pytest

import world
from world import data, documents


@pytest.mark.parametrize("cached", [False, True])
def test_interrupted_generated_spec_write_keeps_world_readable(tmp_path, monkeypatch, cached):
    spec = import_module("world.spec")
    monkeypatch.setattr(data, "WORLD", tmp_path)
    monkeypatch.setattr(spec, "WORLD", tmp_path)
    monkeypatch.setattr(spec, "_REGISTRY", {})
    scenario = "g-volume_price-2041"
    manifest = tmp_path / scenario / "spec.json"
    if cached:
        data.build_database(scenario)
    before = manifest.read_bytes() if cached else None
    write_text = Path.write_text

    def interrupt(path, text):
        write_text(path, text[:10])
        raise OSError("interrupted manifest write")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", interrupt)
        with pytest.raises(OSError, match="interrupted manifest write"):
            data.build_database(scenario)

    assert (manifest.read_bytes() if manifest.exists() else None) == before
    spec._REGISTRY.clear()
    assert spec.spec(scenario)["name"] == scenario


@pytest.mark.parametrize("cached", [False, True])
def test_database_is_published_only_after_build(tmp_path, monkeypatch, cached):
    monkeypatch.setattr(world, "WORLD", tmp_path)
    monkeypatch.setattr(data, "WORLD", tmp_path)
    monkeypatch.setattr(documents, "WORLD", tmp_path)
    scenario = "model-switch"
    path = data.db_path(scenario)
    if cached:
        data.build_database(scenario)

    started, resume = Event(), Event()
    day_rows = data.day_rows

    def pause_first_builder(spec, day):
        if not started.is_set():
            started.set()
            assert resume.wait(10)
        return day_rows(spec, day)

    monkeypatch.setattr(data, "day_rows", pause_first_builder)
    with ThreadPoolExecutor(max_workers=1) as pool:
        building = pool.submit(data.build_database, scenario)
        try:
            assert started.wait(10)
            assert path.exists() == cached
            assert world.ensure(scenario) == path.parent
            digest = data.content_sha256(scenario)
        finally:
            resume.set()
        assert building.result() == path
    assert data.content_sha256(scenario) == digest


@pytest.mark.parametrize("cached", [False, True])
def test_failed_build_preserves_cache(tmp_path, monkeypatch, cached):
    monkeypatch.setattr(data, "WORLD", tmp_path)
    scenario = "model-switch"
    path = data.db_path(scenario)
    if cached:
        data.build_database(scenario)
        digest = data.content_sha256(scenario)

    def fail_build(spec, day):
        raise RuntimeError("interrupted build")

    with monkeypatch.context() as patch:
        patch.setattr(data, "day_rows", fail_build)
        with pytest.raises(RuntimeError, match="interrupted build"):
            data.build_database(scenario)
    assert list(path.parent.iterdir()) == ([path] if cached else [])
    if cached:
        assert data.content_sha256(scenario) == digest
    assert data.build_database(scenario) == path
