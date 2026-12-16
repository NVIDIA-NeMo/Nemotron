# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run inside the pinned Retriever 1.10 NIMs using their own manifest and dependencies."""

import os
import sys
from pathlib import Path


def configure_tokenizer(manifest: dict, tokenizer: Path) -> None:
    """Keep the image's model and extra files. Only replace TensorRT tokenizer entries."""
    from blake3 import blake3

    names = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    entries = {
        f"tokenizer/{name}": {
            "uri": f"{tokenizer.as_uri()}?file={name}",
            "checksum": "blake3:" + blake3((tokenizer / name).read_bytes()).hexdigest(),
        }
        for name in names
    }
    profiles = [p for p in manifest["profiles"] if p["tags"].get("model_type") == "tensorrt"]
    if not profiles:
        raise ValueError("NIM manifest has no TensorRT profile")
    for profile in profiles:
        files = profile["workspace"]["files"]
        if not entries.keys() <= files.keys():
            raise ValueError("Unexpected tokenizer layout in NIM TensorRT profile")
        files.update(entries)


def main(role: str) -> None:
    import yaml

    etc = Path("/opt/nim/etc")
    if role == "embed":
        source = etc / "default/model_manifest.placeholder.yaml"
        target = etc / "model_manifest.placeholder.yaml"
        os.environ["NIM_CUSTOM_MODEL_MANIFEST_PLACEHOLDER_PATH"] = str(target)
    else:
        # The reranker reads and then replaces the writable override manifest.
        source = etc / "default/model_manifest.yaml"
        target = etc / "model_manifest.yaml"
    manifest = yaml.safe_load(source.read_text())
    configure_tokenizer(manifest, Path("/opt/recipe-tokenizer"))
    target.write_text(yaml.safe_dump(manifest, sort_keys=False))
    os.execv("/opt/nim/start_server.sh", ["/opt/nim/start_server.sh"])


if __name__ == "__main__":
    main(sys.argv[1])
