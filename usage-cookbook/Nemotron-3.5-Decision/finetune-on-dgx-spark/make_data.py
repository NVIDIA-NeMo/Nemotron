# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Turn the SemEval-2026 Task 11 (subtask 1) training set into fine-tuning rows.

Reads  data/train_data.json and data/test_data.json
Writes data/train.jsonl (90%) and data/validation.jsonl (10%)

Training items that also appear in the test set are dropped, and the validation
split takes 10% of each valid/plausible combination so both files have the same mix.
Uses only the Python standard library.
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
QUESTION = "Is this argument valid?"  # score.py asks the same question
VALIDATION_FRACTION = 0.10
SEED = 101


def to_row(item):
    return {
        "id": item["id"],
        "input": {
            "state": item["syllogism"],
            "questions": {"valid": {"type": "noul", "instructions": QUESTION}},
        },
        "reference": {"target": item["validity"]},
    }


def main():
    train = json.loads((DATA / "train_data.json").read_text())
    test = json.loads((DATA / "test_data.json").read_text())
    in_test = {x["syllogism"] for x in test}
    kept = [x for x in train if x["syllogism"] not in in_test]

    cells = defaultdict(list)
    for x in kept:
        cells[(x["validity"], x["plausibility"])].append(x)
    rng = random.Random(SEED)
    train_rows, val_rows = [], []
    for key in sorted(cells):
        items = cells[key]
        rng.shuffle(items)
        n_val = round(len(items) * VALIDATION_FRACTION)
        val_rows += items[:n_val]
        train_rows += items[n_val:]
    rng.shuffle(train_rows)

    for name, rows in (("train", train_rows), ("validation", val_rows)):
        with open(DATA / f"{name}.jsonl", "w") as f:
            for x in rows:
                f.write(json.dumps(to_row(x)) + "\n")
        counts = Counter(("valid" if x["validity"] else "invalid") for x in rows)
        print(f"{name}.jsonl: {len(rows)} rows ({counts['valid']} valid, {counts['invalid']} invalid)")
    print(f"dropped {len(train) - len(kept)} training items that are also in the test set")


if __name__ == "__main__":
    main()
