# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check reranker data overrides before starting any generation or mining."""

import typer

# Multimodal generation uses source records and portable bundles. These options
# belong to the text QA generator and its subsequent BEIR conversion.
_TEXT_QA_ONLY = {
    "sdg": {
        "corpus_dir",
        "file_extensions",
        "min_text_length",
        "sentences_per_chunk",
        "num_sections",
        "num_files",
        "max_artifacts_per_type",
        "num_pairs",
        "query_counts",
        "min_hops",
        "max_hops",
        "reasoning_counts",
        "min_complexity",
        "similarity_threshold",
        "dataset_name",
        "buffer_size",
        "multi_doc",
        "bundle_size",
        "bundle_strategy",
        "max_docs_per_bundle",
        "multi_doc_manifest",
        "artifact_extraction_model",
        "artifact_extraction_provider",
        "qa_generation_model",
        "qa_generation_provider",
        "quality_judge_model",
        "quality_judge_provider",
        "embed_model",
        "embed_provider",
        "artifact_path",
    },
    "prep": {
        "quality_threshold",
        "train_ratio",
        "val_ratio",
        "test_ratio",
        "conversion_seed",
        "max_pos_docs",
        "use_group_id_in_eval",
        "split_strategy",
        "groups_json",
    },
}


def validate_data_overrides(stage: str, overrides: list[str]) -> None:
    """Reject options that would be silently ignored by the 3.5 data workflow."""
    for item in overrides:
        key = item.partition("=")[0].partition(".")[0]
        if key in _TEXT_QA_ONLY[stage]:
            hint = " For 3.5 use sdg.source_directory.path or sdg.sources_file." if key == "corpus_dir" else ""
            raise typer.BadParameter(f"Use -c llama for {stage}.{key} (text QA).{hint}")
