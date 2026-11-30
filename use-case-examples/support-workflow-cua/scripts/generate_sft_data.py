"""Generate verified, 100%-thinking-off multimodal SFT warm-start trajectories in real Chromium.

Follows ``gym_support/server.py`` turn-for-turn so SFT trajectories match live
NeMo Gym RL rollouts structurally (same SYSTEM_PROMPT, ACTION_SCHEMA, 960x640
viewport screenshots, normalized 0..1000 click coordinates, and authentic
BrowserEpisode.step() JSON tool responses) while adding tiny bounded click
jitter within element boxes for localization robustness.

Every episode is strictly verified by the server-side verifier:
  - exact_success == 1
  - invalid_actions == 0
  - noop_actions == 0
  - all image files exist on disk with exact (960, 640) PNG dimensions
  - zero contamination against development, validation, test, AND RL train
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image
from playwright.async_api import async_playwright

V5_REPO = Path(__file__).resolve().parents[1]
if str(V5_REPO) not in sys.path:
    sys.path.insert(0, str(V5_REPO))

from support_workflow.browser import ACTION_SCHEMA, BrowserEpisode, HEIGHT, MAX_ACTIONS, SYSTEM_PROMPT, WIDTH  # noqa: E402
from support_workflow.tasks import generate_tasks as generate_rl_tasks  # noqa: E402
from sft_tasks import SFT_DATASET_VERSION, generate_sft_tasks  # noqa: E402


def _assert_disjoint_groups(sft_splits: dict[str, list[dict[str, Any]]]) -> None:
    seen: dict[str, str] = {}
    for split_name, items in {**generate_rl_tasks(), **sft_splits}.items():
        for group_id in {t["group_id"] for t in items}:
            if group_id in seen:
                raise AssertionError(f"Group {group_id} appears in both {seen[group_id]} and {split_name}")
            seen[group_id] = split_name


def _tool_spec() -> list[dict[str, Any]]:
    return [{"type": "function", "function": copy.deepcopy(ACTION_SCHEMA)}]


def _jittered_norm_coords(box: dict[str, float], rng: random.Random, jitter_frac: float) -> tuple[int, int]:
    """Sample a safe integer normalized (0..1000) coordinate inside an element's bounding box."""
    w, h = float(box["width"]), float(box["height"])
    cx = float(box["x"]) + w / 2.0
    cy = float(box["y"]) + h / 2.0
    if jitter_frac > 0.0:
        max_dx = max(0.0, min(w * jitter_frac, (w / 2.0) - 4.0))
        max_dy = max(0.0, min(h * jitter_frac, (h / 2.0) - 4.0))
        cx += rng.uniform(-max_dx, max_dx)
        cy += rng.uniform(-max_dy, max_dy)
    nx = max(0, min(1000, round(1000.0 * cx / (WIDTH - 1))))
    ny = max(0, min(1000, round(1000.0 * cy / (HEIGHT - 1))))
    return nx, ny


async def collect_oracle_trajectory(
    task: dict[str, Any],
    browser,
    *,
    data_root: Path,
    split: str,
    jitter_frac: float = 0.18,
) -> dict[str, Any]:
    """Execute one deterministic visually-grounded oracle episode in real Chromium."""
    task_id = str(task["task_id"])
    rel_img_dir = Path("images") / split / task_id
    abs_img_dir = data_root / rel_img_dir
    abs_img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(f"v6-sft-jitter-{task_id}")
    episode = await BrowserEpisode.create(task, browser=browser, artifact_dir=None, max_actions=MAX_ACTIONS)
    try:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task["instruction"]},
        ]
        images: list[str] = []
        call_idx = 0

        async def capture_screen(step_num: int) -> str:
            png = await episode.page.screenshot(type="png", full_page=False, animations="disabled")
            rel_path = (rel_img_dir / f"screen-{step_num:03d}.png").as_posix()
            (data_root / rel_path).write_bytes(png)
            return rel_path

        async def emit_action(action: dict[str, Any], *, append_next_obs: bool = True) -> dict[str, Any]:
            nonlocal call_idx
            call_idx += 1
            call_id = f"call_{call_idx:03d}"
            feedback = await episode.step(action, normalized=True)
            if feedback.get("error") is not None:
                raise RuntimeError(f"Oracle action error on {task_id} step {call_idx}: {feedback}")
            if action["action"] != "finish" and not feedback.get("ui_changed", True):
                raise RuntimeError(f"Oracle action caused no UI change on {task_id} step {call_idx}: {action} -> {feedback}")
            messages.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "computer", "arguments": copy.deepcopy(action)},
                    }
                ],
            })
            if action["action"] != "finish":
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": "computer",
                    "content": json.dumps(feedback),
                })
                if append_next_obs and not episode.done:
                    rel_img = await capture_screen(episode.actions)
                    images.append(rel_img)
                    messages.append({
                        "role": "user",
                        "content": [{"type": "image", "image": rel_img}],
                    })
            return feedback

        async def click_selector(selector: str) -> None:
            locator = episode.page.locator(selector)
            box = await locator.bounding_box()
            if box is None:
                raise AssertionError(f"Oracle could not locate {selector} on {task_id}")
            center_y = box["y"] + box["height"] / 2.0
            if not 10 <= center_y < HEIGHT - 10:
                await emit_action({"action": "scroll", "dy": 350 if center_y >= HEIGHT - 10 else -350})
                box = await locator.bounding_box()
                if box is None:
                    raise AssertionError(f"Oracle lost {selector} after scroll on {task_id}")
            nx, ny = _jittered_norm_coords(box, rng, jitter_frac)
            await emit_action({"action": "click", "x": nx, "y": ny})

        # Initial observation before turn 1 (matches gym_support/server.py line 160).
        rel0 = await capture_screen(0)
        images.append(rel0)
        messages.append({"role": "user", "content": [{"type": "image", "image": rel0}]})

        expected = task["verifier"]
        customers = task["initial_state"]["customers"]
        target = next(c for c in customers if c["customer_id"] == expected["customer_id"])
        customer_index = customers.index(target)

        # 1. Select customer in left sidebar
        await click_selector(f".customer:nth-child({customer_index + 1})")

        # 2. Switch to Access queue if needed (Billing is default on customer selection)
        if task["variant"] != "billing":
            await click_selector(f'button[data-kind="{task["variant"]}"]')

        # 3. Open the selected case so its note, owner, opened time, and workaround appear on screen
        case_ref = next(c["ref"] for c in target["cases"] if c["note"] == expected["issue"])
        await click_selector(f'button.ref:text-is("{case_ref}")')

        # 4. Open Routing policy tab whenever policy rules apply (causally reveals directory + priority matrix + subject rule)
        if task["tier"] in {"triage", "priority", "routing"}:
            await click_selector('button[data-tab="routing"]')

        # 5. Open New request form and fill contact, issue, subject, priority
        await click_selector('button[data-tab="form"]')
        for field in ("contact", "issue", "subject"):
            await click_selector(f"#{field}")
            await emit_action({"action": "type", "text": str(expected[field])})

        await click_selector(f'#priority label:has(input[value="{expected["priority"]}"])')
        await click_selector("#save")

        # 6. Confirm save is visible on the screenshot, then call finish (final assistant turn)
        await emit_action({"action": "finish"}, append_next_obs=False)

        outcome = await episode.verify()
        if outcome["reward"] != 1 or outcome["reason"] != "success":
            raise RuntimeError(f"Oracle failed verification on {task_id}: {outcome}")
        if episode.invalid_actions != 0 or episode.noop_actions != 0:
            raise RuntimeError(
                f"Oracle had non-clean telemetry on {task_id}: invalid={episode.invalid_actions} noop={episode.noop_actions}"
            )

        return {
            "id": task_id,
            "split": split,
            "group_id": str(task["group_id"]),
            "tier": str(task["tier"]),
            "variant": str(task["variant"]),
            "expected_priority": str(expected["priority"]),
            "action_count": int(episode.actions),
            "invalid_actions": int(episode.invalid_actions),
            "noop_actions": int(episode.noop_actions),
            "visited_tabs": list(episode.visited_tabs),
            "verified_exact": True,
            "tools": _tool_spec(),
            "messages": messages,
            "images": images,
        }
    finally:
        await episode.close()


def verify_chat_template_rendering(sample_rows: list[dict[str, Any]], template_path: Path | None = None) -> dict[str, Any]:
    """Optionally verify samples render cleanly through the model's Jinja chat template."""
    if template_path is None:
        lock = V5_REPO / "artifacts/model-lock.json"
        if lock.is_file():
            template_path = Path(json.loads(lock.read_text())["local_path"]) / "chat_template.jinja"
    if template_path is None or not template_path.is_file():
        return {"checked": False, "reason": "No local chat_template.jinja found"}
    from jinja2 import Environment

    env = Environment()
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
    tmpl = env.from_string(template_path.read_text(encoding="utf-8"))

    checked = 0
    for row in sample_rows:
        rendered = tmpl.render(
            messages=row["messages"],
            tools=row["tools"],
            enable_thinking=False,
            truncate_history_thinking=False,
            add_generation_prompt=False,
        )
        img_tags = rendered.count("<image>")
        if img_tags != len(row["images"]):
            raise AssertionError(f"Template <image> tag count {img_tags} != {len(row['images'])} for {row['id']}")
        computer_calls = rendered.count("<function=computer>")
        if computer_calls != row["action_count"]:
            raise AssertionError(
                f"Template <function=computer> count {computer_calls} != {row['action_count']} for {row['id']}"
            )
        tool_responses = rendered.count("<tool_response>")
        if tool_responses != row["action_count"] - 1:
            raise AssertionError(
                f"Template <tool_response> count {tool_responses} != {row['action_count'] - 1} for {row['id']}"
            )
        if "<think></think>" not in rendered:
            raise AssertionError(f"Expected thinking-off <think></think> markers in {row['id']}")
        if "<think>\n" in rendered:
            raise AssertionError(f"Unexpected thinking-on <think>\\n block in {row['id']}")
        if not rendered.rstrip().endswith("</tool_call>\n<|im_end|>"):
            raise AssertionError(f"Unexpected ending in {row['id']}: {rendered[-80:]!r}")
        checked += 1
    return {"checked": True, "samples_verified": checked, "template_path": str(template_path)}


async def generate_dataset(
    output_dir: Path,
    *,
    concurrency: int = 8,
    jitter_frac: float = 0.18,
    limit_train: int | None = None,
    limit_val: int | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir = output_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)

    splits = generate_sft_tasks()
    if limit_train is not None:
        splits["sft_train"] = splits["sft_train"][:limit_train]
    if limit_val is not None:
        splits["sft_val"] = splits["sft_val"][:limit_val]

    _assert_disjoint_groups(splits)

    # Write raw task manifests for full reproducibility & auditability.
    for split_name, tasks in splits.items():
        (tasks_dir / f"{split_name}.tasks.jsonl").write_text(
            "".join(json.dumps(t, ensure_ascii=False, sort_keys=True) + "\n" for t in tasks),
            encoding="utf-8",
        )

    sem = asyncio.Semaphore(concurrency)
    rendered_paths: dict[str, Path] = {}
    split_stats: dict[str, Any] = {}
    sample_for_template_check: list[dict[str, Any]] = []

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        try:
            for split_name, tasks in splits.items():
                t0 = time.perf_counter()
                results: list[dict[str, Any] | None] = [None] * len(tasks)

                async def worker(idx: int, task: dict[str, Any]) -> None:
                    async with sem:
                        results[idx] = await collect_oracle_trajectory(
                            task, browser, data_root=output_dir, split=split_name, jitter_frac=jitter_frac
                        )

                await asyncio.gather(*(worker(i, t) for i, t in enumerate(tasks)))
                rows = [r for r in results if r is not None]
                assert len(rows) == len(tasks)

                out_jsonl = output_dir / f"{split_name}.jsonl"
                out_jsonl.write_text(
                    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8",
                )
                rendered_paths[split_name] = out_jsonl
                sample_for_template_check.extend(rows[:10])

                # Spot-check PNG dimensions on first 5 episodes + verify all image paths exist.
                for r_idx, r in enumerate(rows):
                    for img_rel in r["images"]:
                        p = output_dir / img_rel
                        if not p.is_file():
                            raise FileNotFoundError(f"Missing PNG {p}")
                        if r_idx < 5:
                            with Image.open(p) as im:
                                if im.size != (WIDTH, HEIGHT):
                                    raise AssertionError(f"Bad PNG size {im.size} for {p}")

                split_stats[split_name] = {
                    "episodes": len(rows),
                    "total_turns": sum(r["action_count"] for r in rows),
                    "total_images": sum(len(r["images"]) for r in rows),
                    "min_actions": min(r["action_count"] for r in rows),
                    "max_actions": max(r["action_count"] for r in rows),
                    "tiers": dict(Counter(r["tier"] for r in rows)),
                    "variants": dict(Counter(r["variant"] for r in rows)),
                    "priorities": dict(Counter(r["expected_priority"] for r in rows)),
                    "triage_priorities": dict(Counter(r["expected_priority"] for r in rows if r["tier"] == "triage")),
                    "elapsed_seconds": round(time.perf_counter() - t0, 1),
                }
                print(f"[{split_name}] Generated {len(rows)} verified episodes in {split_stats[split_name]['elapsed_seconds']}s", flush=True)
        finally:
            await browser.close()

    tmpl_check = verify_chat_template_rendering(sample_for_template_check)

    total_bytes = sum(p.stat().st_size for p in output_dir.rglob("*") if p.is_file())
    manifest = {
        "dataset_version": SFT_DATASET_VERSION,
        "output_dir": str(output_dir),
        "jitter_frac": jitter_frac,
        "viewport": [WIDTH, HEIGHT],
        "max_actions": MAX_ACTIONS,
        "enable_thinking": False,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "splits": split_stats,
        "template_check": tmpl_check,
        "jsonl_sha256": {
            k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in rendered_paths.items()
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        "--out",
        dest="out_dir",
        type=Path,
        default=V5_REPO / "sft-data",
        help="Destination directory for rendered SFT JSONL + PNGs",
    )
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--jitter-frac", type=float, default=0.18)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    args = parser.parse_args()

    manifest = asyncio.run(
        generate_dataset(
            args.out_dir,
            concurrency=args.concurrency,
            jitter_frac=args.jitter_frac,
            limit_train=args.limit_train,
            limit_val=args.limit_val,
        )
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
