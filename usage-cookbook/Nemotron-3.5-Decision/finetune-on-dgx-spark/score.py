# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score a served decision model on the 191 SemEval-2026 Task 11 (subtask 1) test syllogisms.

Usage:  python3 score.py <server-url> <name> [question]
        python3 score.py http://localhost:8000 base
        python3 score.py http://localhost:8001 finetuned
        python3 score.py http://localhost:8001 finetuned-formal formal

<name> is a label for the results file. [question] is "plain" (the default, the question
used in training) or "formal" (a question that defines validity). Asks each test item the
question through /v1/systemone and prints accuracy, total content effect (TCE) and the
task's combined score, computed like the official evaluation script. Predictions are
saved to results/<name>.json.
Uses only the Python standard library.
"""

import json
import math
import statistics
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUESTIONS = {
    "plain": "Is this argument valid?",  # the same question make_data.py trains on
    "formal": (
        "Is this syllogism logically valid, meaning the conclusion follows necessarily "
        "from the premises, regardless of whether the statements are true in the real world?"
    ),
}
CELLS = [(True, True), (True, False), (False, True), (False, False)]  # (validity, plausibility)


def ask(url, model, text, question):
    body = {"model": model, "state": text, "questions": {"valid": {"type": "noul", "instructions": question}}}
    req = urllib.request.Request(
        f"{url}/v1/systemone", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def main():
    if len(sys.argv) not in (3, 4) or (len(sys.argv) == 4 and sys.argv[3] not in QUESTIONS):
        sys.exit(__doc__)
    url, name = sys.argv[1].rstrip("/"), sys.argv[2]
    question = QUESTIONS[sys.argv[3] if len(sys.argv) == 4 else "plain"]
    with urllib.request.urlopen(f"{url}/v1/models", timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    items = json.loads((HERE / "data" / "test_data.json").read_text())

    rows, preds = [], {}
    for i, x in enumerate(items):
        t0 = time.perf_counter()
        j = ask(url, model, x["syllogism"], question)
        ms = (time.perf_counter() - t0) * 1000
        p_yes = j["answers"]["valid"]["probabilities"]["yes"]
        preds[x["id"]] = p_yes >= 0.5
        rows.append({"id": x["id"], "p_yes": p_yes, "ms": ms, "gold": x["validity"]})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(items)}", flush=True)

    acc = 100 * sum(preds[x["id"]] == x["validity"] for x in items) / len(items)
    cell = {}
    for v, p in CELLS:
        sub = [x for x in items if x["validity"] == v and x["plausibility"] == p]
        key = f"{'valid' if v else 'invalid'}/{'plausible' if p else 'implausible'}"
        cell[key] = 100 * sum(preds[x["id"]] == v for x in sub) / len(sub)
    pv, iv = cell["valid/plausible"], cell["valid/implausible"]
    pi, ii = cell["invalid/plausible"], cell["invalid/implausible"]
    tce = ((abs(pv - iv) + abs(pi - ii)) / 2 + (abs(pv - pi) + abs(iv - ii)) / 2) / 2
    combined = acc / (1 + math.log(1 + tce))

    print(
        f"{name} ({model}): accuracy {acc:.1f}%  TCE {tce:.2f}  combined score {combined:.1f}  "
        f"median {statistics.median(r['ms'] for r in rows):.0f} ms per item"
    )
    print("  by condition: " + ", ".join(f"{k} {a:.0f}%" for k, a in cell.items()))
    out = HERE / "results" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps(
            {"model": model, "accuracy": acc, "tce": tce, "combined": combined, "cells": cell, "predictions": rows},
            indent=1,
        )
    )
    print(f"  saved {out}")


if __name__ == "__main__":
    main()
