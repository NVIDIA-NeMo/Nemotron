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

"""
Tests for nemotron artifact functionality.
"""

import json
import tempfile
from pathlib import Path
from typing import Annotated

import pytest
from pydantic import Field

from nemo_runspec.artifact_registry import ArtifactRegistry
from nemo_runspec.manifest_tracker import ManifestTracker
from nemotron.kit import Artifact, DataBlendsArtifact, ModelArtifact, apply_scale
from nemotron.kit.artifacts.split_jsonl import SplitJsonlDataArtifact
from nemotron.kit.trackers import FileTracker, InputDatasetInfo


class SampleDataset(Artifact):
    """Sample artifact for testing."""

    num_examples: Annotated[int, Field(gt=0)]
    quality: Annotated[float, Field(ge=0.0, le=1.0)]


def test_artifact_save_and_load():
    """Test saving and loading an artifact."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "test_artifact"

        # Create artifact
        artifact = SampleDataset(
            path=output_dir,
            num_examples=100,
            quality=0.85,
        )

        # Save
        artifact.save()

        # Verify metadata.json exists
        metadata_path = output_dir / "metadata.json"
        assert metadata_path.exists()

        # Load and verify
        loaded = SampleDataset.load(path=output_dir)
        assert loaded.num_examples == 100
        assert loaded.quality == 0.85
        # Typed fields are synced to metadata
        assert loaded.metadata["num_examples"] == 100
        assert loaded.metadata["quality"] == 0.85


def test_artifact_validation():
    """Test Pydantic validation works."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "test_validation"

        # Valid artifact
        valid = SampleDataset(path=output_dir, num_examples=100, quality=0.5)
        assert valid.num_examples == 100

        # Invalid: negative num_examples
        with pytest.raises(Exception):  # Pydantic ValidationError
            SampleDataset(path=output_dir, num_examples=-1, quality=0.5)

        # Invalid: quality out of range
        with pytest.raises(Exception):  # Pydantic ValidationError
            SampleDataset(path=output_dir, num_examples=100, quality=1.5)


def test_artifact_metadata_format():
    """Test that metadata.json has correct format."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "test_format"

        artifact = SampleDataset(
            path=output_dir,
            num_examples=50,
            quality=0.75,
        )
        artifact.save()

        # Load metadata.json
        with open(output_dir / "metadata.json") as f:
            metadata = json.load(f)

        # Verify required fields
        assert metadata["type"] == "SampleDataset"
        assert metadata["num_examples"] == 50
        assert metadata["quality"] == 0.75
        assert metadata["producer"] == "local"
        # Typed fields are in metadata dict
        assert metadata["metadata"]["num_examples"] == 50
        assert metadata["metadata"]["quality"] == 0.75


@pytest.mark.parametrize("backend", ["registry", "file_tracker", "manifest_tracker"])
def test_publish_structured_dataset_metadata(tmp_path, monkeypatch, backend):
    root = tmp_path / "artifacts"
    source = InputDatasetInfo(uri="hf://example/corpus", name="corpus", split="train", num_rows=3)
    artifact = SplitJsonlDataArtifact(
        path=tmp_path / "data" / "manifest.json", total_sequences=3, source_datasets=[source]
    )
    registry = ArtifactRegistry(root=root)
    trackers = {
        "registry": None,
        "file_tracker": FileTracker(registry),
        "manifest_tracker": ManifestTracker(str(root)),
    }
    monkeypatch.setattr("nemo_runspec.artifact_registry._registry", registry)
    monkeypatch.setattr("nemotron.kit.trackers._tracker", trackers[backend])

    artifact.save(name="corpus")

    if backend == "manifest_tracker":
        stored = json.loads((root / "corpus/v1/manifest.json").read_text())["metadata"]
    else:
        stored = ArtifactRegistry(root=root).get("corpus").get_version(1).metadata
    local = json.loads((artifact.path.parent / "metadata.json").read_text())["metadata"]
    assert stored == local
    assert stored["source_datasets"][0]["uri"] == source.uri
    assert stored["source_datasets"][0]["num_rows"] == 3


def test_artifact_metrics_property():
    """Test that metrics property extracts numeric values from metadata."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "test_metrics"

        artifact = SampleDataset(
            path=output_dir,
            num_examples=100,
            quality=0.85,
        )

        # Metrics should be extracted from metadata
        metrics = artifact.metrics
        assert metrics["num_examples"] == 100.0
        assert metrics["quality"] == 0.85


def test_apply_scale():
    """Test scale factor utility."""
    assert apply_scale(100_000, "tiny") == 1_000  # 1%
    assert apply_scale(100_000, "small") == 10_000  # 10%
    assert apply_scale(100_000, "medium") == 30_000  # 30%
    assert apply_scale(100_000, "full") == 100_000  # 100%

    # Minimum 1 even for tiny scale
    assert apply_scale(10, "tiny") == 1

    # Cap tiny at 10k rows
    assert apply_scale(2_000_000, "tiny") == 10_000  # Would be 20k, capped at 10k
    assert apply_scale(500_000, "tiny") == 5_000  # Under cap, not affected

    # Invalid scale
    with pytest.raises(ValueError):
        apply_scale(100, "invalid")


def test_artifact_type_inference():
    """Test that artifact type is inferred from class name."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "test_type"

        artifact = SampleDataset(path=output_dir, num_examples=10, quality=0.5)

        # Type should be class name
        assert artifact.type == "SampleDataset"


def test_data_blends_artifact():
    """Test DataBlendsArtifact typed subclass."""
    with tempfile.TemporaryDirectory() as tmpdir:
        blend_path = Path(tmpdir) / "blend.json"

        artifact = DataBlendsArtifact(
            path=blend_path,
            total_tokens=1_000_000,
            total_sequences=10_000,
            elapsed_sec=120.5,
        )

        # Typed fields accessible directly
        assert artifact.total_tokens == 1_000_000
        assert artifact.total_sequences == 10_000
        assert artifact.elapsed_sec == 120.5

        # Also in metadata
        assert artifact.metadata["total_tokens"] == 1_000_000
        assert artifact.metadata["total_sequences"] == 10_000

        # Type inferred from class name
        assert artifact.type == "DataBlendsArtifact"


def test_data_blends_artifact_save():
    """Test DataBlendsArtifact.save() writes metadata.json to parent directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        blend_path = Path(tmpdir) / "output" / "blend.json"

        # Create blend.json file first (simulating pipeline.py behavior)
        blend_path.parent.mkdir(parents=True, exist_ok=True)
        blend_path.write_text('{"blends": []}')

        artifact = DataBlendsArtifact(
            path=blend_path,
            total_tokens=1_000_000,
            total_sequences=10_000,
            elapsed_sec=120.5,
        )

        # Save should not fail even though blend.json already exists
        artifact.save()

        # metadata.json should be in the parent directory (same as blend.json)
        metadata_path = blend_path.parent / "metadata.json"
        assert metadata_path.exists()

        # Verify metadata content
        with open(metadata_path) as f:
            metadata = json.load(f)

        assert metadata["type"] == "DataBlendsArtifact"
        assert metadata["total_tokens"] == 1_000_000
        assert metadata["total_sequences"] == 10_000
        assert metadata["producer"] == "local"


def test_model_artifact():
    """Test ModelArtifact typed subclass."""
    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = Path(tmpdir) / "checkpoint"

        artifact = ModelArtifact(
            path=checkpoint_path,
            step=10000,
            final_loss=1.234,
        )

        # Typed fields accessible directly
        assert artifact.step == 10000
        assert artifact.final_loss == 1.234

        # Also in metadata
        assert artifact.metadata["step"] == 10000
        assert artifact.metadata["final_loss"] == 1.234

        # Type inferred from class name
        assert artifact.type == "ModelArtifact"


def test_artifact_metadata_sync():
    """Test that typed fields sync to metadata and back."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "test_sync"

        # Create artifact with typed fields
        artifact = SampleDataset(
            path=output_dir,
            num_examples=42,
            quality=0.99,
        )
        artifact.save()

        # Load from disk
        loaded = SampleDataset.load(path=output_dir)

        # Typed fields should be restored
        assert loaded.num_examples == 42
        assert loaded.quality == 0.99

        # And synced to metadata
        assert loaded.metadata["num_examples"] == 42
        assert loaded.metadata["quality"] == 0.99


def test_simple_artifact_no_subclass():
    """Test using Artifact directly with metadata dict."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "test_simple"

        # Create simple artifact without subclass
        artifact = Artifact(
            path=output_dir,
            type="custom",
            metadata={"custom_field": 123, "another": "value"},
        )
        artifact.save()

        # Load and verify
        loaded = Artifact.load(path=output_dir)
        assert loaded.type == "custom"
        assert loaded.metadata["custom_field"] == 123
        assert loaded.metadata["another"] == "value"


def test_artifact_art_path_with_name():
    """Test that art_path uses semantic name when set."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "test_name"

        # Create artifact with semantic name
        artifact = SampleDataset(
            path=output_dir,
            num_examples=10,
            quality=0.5,
            name="nano3/pretrain/data",
        )

        # art_path should use the semantic name
        assert artifact.art_path == "art://nano3/pretrain/data"


def test_artifact_art_path_fallback():
    """Test that art_path falls back to full path when no name."""
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir) / "test_fallback"

        # Create artifact without name
        artifact = SampleDataset(
            path=output_dir,
            num_examples=10,
            quality=0.5,
        )

        # art_path should be the full path
        assert artifact.art_path == f"art://{output_dir.resolve()}"


def test_data_blends_artifact_with_source_uris():
    """Test DataBlendsArtifact with source URIs for lineage tracking."""
    with tempfile.TemporaryDirectory() as tmpdir:
        blend_path = Path(tmpdir) / "output" / "blend.json"
        blend_path.parent.mkdir(parents=True, exist_ok=True)
        blend_path.write_text('{"blends": []}')

        # Create artifact with source URIs
        source_datasets = [
            "hf://nvidia/Nemotron-CC-v2",
            "s3://my-bucket/data/train.jsonl",
            "/local/path/to/data",
        ]
        tokenizer_uri = "https://huggingface.co/meta-llama/Llama-3.2-1B"

        artifact = DataBlendsArtifact(
            path=blend_path,
            total_tokens=1_000_000,
            total_sequences=10_000,
            elapsed_sec=120.5,
            source_datasets=source_datasets,
            tokenizer_uri=tokenizer_uri,
        )

        # Verify source URIs are accessible
        assert artifact.source_datasets == source_datasets
        assert artifact.tokenizer_uri == tokenizer_uri

        # Save and verify metadata includes source URIs
        artifact.save()
        metadata_path = blend_path.parent / "metadata.json"
        with open(metadata_path) as f:
            metadata = json.load(f)

        assert metadata["source_datasets"] == source_datasets
        assert metadata["tokenizer_uri"] == tokenizer_uri
        # Also in nested metadata dict
        assert metadata["metadata"]["source_datasets"] == source_datasets
        assert metadata["metadata"]["tokenizer_uri"] == tokenizer_uri


def test_data_blends_artifact_default_source_uris():
    """Test DataBlendsArtifact defaults for source URIs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        blend_path = Path(tmpdir) / "blend.json"

        # Create artifact without source URIs
        artifact = DataBlendsArtifact(
            path=blend_path,
            total_tokens=1_000_000,
            total_sequences=10_000,
        )

        # Default values
        assert artifact.source_datasets == []
        assert artifact.tokenizer_uri is None


def test_data_blends_artifact_per_split_tokens():
    """Test DataBlendsArtifact with per-split token counts."""
    with tempfile.TemporaryDirectory() as tmpdir:
        blend_path = Path(tmpdir) / "output" / "blend.json"
        blend_path.parent.mkdir(parents=True, exist_ok=True)
        blend_path.write_text('{"blends": []}')

        # Create artifact with per-split tokens
        artifact = DataBlendsArtifact(
            path=blend_path,
            total_tokens=1_000_000,
            total_sequences=10_000,
            elapsed_sec=120.5,
            train_tokens=900_000,
            valid_tokens=50_000,
            test_tokens=50_000,
        )

        # Verify per-split tokens are accessible
        assert artifact.train_tokens == 900_000
        assert artifact.valid_tokens == 50_000
        assert artifact.test_tokens == 50_000

        # Save and verify metadata includes per-split tokens
        artifact.save()
        metadata_path = blend_path.parent / "metadata.json"
        with open(metadata_path) as f:
            metadata = json.load(f)

        assert metadata["train_tokens"] == 900_000
        assert metadata["valid_tokens"] == 50_000
        assert metadata["test_tokens"] == 50_000
        # Also in nested metadata dict
        assert metadata["metadata"]["train_tokens"] == 900_000
        assert metadata["metadata"]["valid_tokens"] == 50_000
        assert metadata["metadata"]["test_tokens"] == 50_000


def test_data_blends_artifact_per_split_tokens_defaults():
    """Test DataBlendsArtifact defaults for per-split token counts."""
    with tempfile.TemporaryDirectory() as tmpdir:
        blend_path = Path(tmpdir) / "blend.json"

        # Create artifact without per-split tokens
        artifact = DataBlendsArtifact(
            path=blend_path,
            total_tokens=1_000_000,
            total_sequences=10_000,
        )

        # Default values should be None
        assert artifact.train_tokens is None
        assert artifact.valid_tokens is None
        assert artifact.test_tokens is None


def test_data_blends_artifact_partial_per_split_tokens():
    """Test DataBlendsArtifact with partial per-split token counts."""
    with tempfile.TemporaryDirectory() as tmpdir:
        blend_path = Path(tmpdir) / "blend.json"

        # Create artifact with only train_tokens (valid and test None)
        artifact = DataBlendsArtifact(
            path=blend_path,
            total_tokens=1_000_000,
            total_sequences=10_000,
            train_tokens=900_000,
        )

        # train_tokens should be set, others None
        assert artifact.train_tokens == 900_000
        assert artifact.valid_tokens is None
        assert artifact.test_tokens is None


def test_to_wandb_uri():
    """Test URI conversion for W&B artifact references."""
    from nemotron.kit.trackers import to_wandb_uri

    # HuggingFace dataset
    assert (
        to_wandb_uri("hf://nvidia/Nemotron-CC-v2")
        == "https://huggingface.co/datasets/nvidia/Nemotron-CC-v2"
    )
    assert to_wandb_uri("hf://allenai/c4") == "https://huggingface.co/datasets/allenai/c4"

    # S3 and GCS URIs pass through
    assert to_wandb_uri("s3://bucket/key") == "s3://bucket/key"
    assert to_wandb_uri("gs://bucket/key") == "gs://bucket/key"

    # HTTP/HTTPS pass through
    assert to_wandb_uri("https://example.com/data.json") == "https://example.com/data.json"

    # file:// pass through
    assert to_wandb_uri("file:///path/to/data") == "file:///path/to/data"

    # Local paths convert to file://
    result = to_wandb_uri("/data/train.jsonl")
    assert result.startswith("file:///")
    assert "train.jsonl" in result


def test_tokenizer_to_uri():
    """Test tokenizer URI generation."""
    from nemotron.kit.trackers import tokenizer_to_uri

    # HuggingFace model
    assert (
        tokenizer_to_uri("meta-llama/Llama-3.2-1B")
        == "https://huggingface.co/meta-llama/Llama-3.2-1B"
    )
    assert (
        tokenizer_to_uri("nvidia/Llama-3.1-Nemotron-70B-Instruct-HF")
        == "https://huggingface.co/nvidia/Llama-3.1-Nemotron-70B-Instruct-HF"
    )

    # With revision
    result = tokenizer_to_uri("meta-llama/Llama-3.2-1B", revision="abc123")
    assert result == "https://huggingface.co/meta-llama/Llama-3.2-1B/tree/abc123"

    # Local path
    result = tokenizer_to_uri("/path/to/tokenizer")
    assert result.startswith("file:///")
    assert "tokenizer" in result


