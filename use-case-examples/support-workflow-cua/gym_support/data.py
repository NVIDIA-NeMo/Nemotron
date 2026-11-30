"""Convert private task records to Gym rows without leaking verifier fields."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from support_workflow.browser import ACTION_SCHEMA, SYSTEM_PROMPT

DEFAULT_MAX_OUTPUT_TOKENS = 256


def task_to_row(task: dict, *, max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS) -> dict:
    """Only instruction enters the initial model input; task stays server-side."""
    return {
        "agent_ref": {"name": "support_workflow_agent"},
        "task": copy.deepcopy(task),
        "responses_create_params": {
            "input": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": task["instruction"]},
            ],
            "tools": [{"type": "function", **copy.deepcopy(ACTION_SCHEMA), "strict": False}],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "max_output_tokens": max_output_tokens,
        },
    }


def write_gym_dataset(
    splits: dict[str, list[dict]],
    output_dir: str | Path,
    *,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> dict[str, str]:
    """Write one independent JSONL file for each preassigned split."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, tasks in splits.items():
        path = output_dir / f"{split}.gym.jsonl"
        path.write_text(
            "".join(json.dumps(task_to_row(task, max_output_tokens=max_output_tokens)) + "\n" for task in tasks)
        )
        paths[split] = str(path)
    return paths
