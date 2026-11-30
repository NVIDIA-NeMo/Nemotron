"""Real Chromium application, pixel actions, and server-side outcome verifier.

The UI is generated locally with no external services. Every episode gets a new
browser context and request store. The model-facing API never accepts selectors,
JavaScript, URLs, or verifier answers.
"""

from __future__ import annotations

import base64
import copy
import json
import re
import time
from pathlib import Path
from typing import Any

WIDTH, HEIGHT = 960, 640
MAX_ACTIONS, TIMEOUT_SECONDS = 24, 180
ALLOWED_KEYS = {
    "Tab", "Shift+Tab", "Enter", "Escape", "Backspace", "Delete",
    "ArrowDown", "ArrowUp", "ArrowLeft", "ArrowRight", "Home", "End", "Control+A",
}

CASE_REF = re.compile(r"\b[AB]\d{3}\b")
REWARD_MODES = ("shaped_v5", "exact_efficiency", "legacy_v4")
MIN_TRAINING_REWARD = -0.20
MAX_TRAINING_REWARD = 1.0
EXACT_REWARD_FLOOR = 0.75

# Optimal/par action budgets by curriculum tier for a clean completion without wasted loops.
PAR_ACTIONS = {
    "lookup": 13,
    "tie-break": 13,
    "routing": 14,
    "priority": 14,
    "triage": 15,
}

ACTION_SCHEMA = {
    "name": "computer",
    "description": (
        "Interact with the support app. For click, give integer x,y from 0 to 1000 "
        "relative to the width and height of the screenshot. Type enters text into the focused field; scroll uses dy "
        "pixels; press uses an allowed key; finish ends the attempt. Take one action at a time."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["click", "type", "scroll", "press", "finish"]},
            "x": {"type": "integer", "minimum": 0, "maximum": 1000},
            "y": {"type": "integer", "minimum": 0, "maximum": 1000},
            "text": {"type": "string"},
            "dy": {"type": "integer"},
            "key": {"type": "string", "enum": sorted(ALLOWED_KEYS)},
        },
        "required": ["action"],
        "additionalProperties": False,
    },
}

SYSTEM_PROMPT = (
    "You operate a support-request application. Follow the user's instruction using only "
    "the computer tool and the screenshots. Give click coordinates on a 0 to 1000 scale "
    "on each axis: (0,0) is the top left, (500,500) is the center, and (1000,1000) is the bottom right. "
    "Check all rows in the target queue before picking a case, open the Routing policy tab "
    "whenever policy rules apply, and emit one direct tool call per turn without extra commentary. "
    "Use click to focus a field and type to enter text. Use Control+A before typing if replacing a field. "
    "Select a priority explicitly before saving. If an action reports no UI change, adjust your "
    "coordinates or switch tabs instead of repeating the same click. Read the saved-request "
    "confirmation before calling finish. You have at most 24 actions."
)

_HTML = Path(__file__).with_name("triage.html").read_text()


def _matches_expected_case(saved_issue: str, expected_issue: str) -> bool:
    """Return True iff the saved issue targets the exact expected case reference."""
    if saved_issue == expected_issue:
        return True
    expected_refs = CASE_REF.findall(expected_issue)
    if len(expected_refs) != 1:
        return False
    cited_refs = set(CASE_REF.findall(str(saved_issue or "")))
    return cited_refs == {expected_refs[0]}


def training_reward_breakdown(task: dict, outcome: dict, *, mode: str = "shaped_v5") -> dict[str, Any]:
    """Compute training reward and its auditable component breakdown.

    Design invariants (for ``shaped_v5`` and ``exact_efficiency``):
    1. Infrastructure errors always yield 0.0 (and are masked from updates).
    2. Exact completions always score in ``[0.75, 1.00]``, strictly above every
       incomplete attempt (``<= 0.45``). Action count beyond the tier's par budget,
       invalid actions, and no-op clicks gently discount exact completions so
       faster, cleaner solutions outscore bloated ones without ever sacrificing
       correctness.
    3. Failed attempts never receive action-count bonuses (preventing "fail fast"
       reward hacking). Instead, ``shaped_v5`` gates partial field credit strictly
       on selecting the right customer AND right case, and subtracts a bounded
       penalty for provably broken behavior (invalid actions, no-op click loops,
       hitting the action/timeout limit, or duplicate saves).
    4. Held-out evaluation never calls this function; it always uses binary exact
       completion from ``verify_records``.
    """
    if mode not in REWARD_MODES:
        raise ValueError(f"Unknown reward mode {mode!r}; choose from {REWARD_MODES}")

    reason = outcome.get("reason")
    if reason in {"environment_error", "inference_error"}:
        return {
            "mode": mode, "reward": 0.0, "exact": False, "right_case": False,
            "field_credit": 0.0, "efficiency_penalty": 0.0, "hygiene_penalty": 0.0,
        }

    records = outcome.get("records", [])
    expected = task["verifier"]

    if mode == "legacy_v4":
        if outcome["reward"] == 1:
            return {
                "mode": mode, "reward": 1.0, "exact": True, "right_case": True,
                "field_credit": 1.0, "efficiency_penalty": 0.0, "hygiene_penalty": 0.0,
            }
        if len(records) != 1 or records[0].get("customer_id") != expected["customer_id"]:
            return {
                "mode": mode, "reward": 0.0, "exact": False, "right_case": False,
                "field_credit": 0.0, "efficiency_penalty": 0.0, "hygiene_penalty": 0.0,
            }
        saved = records[0]
        fields = ("contact", "issue", "priority", "subject")
        credit = 0.125 * sum(saved.get(field) == expected[field] for field in fields)
        return {
            "mode": mode, "reward": credit, "exact": False,
            "right_case": _matches_expected_case(str(saved.get("issue", "")), expected["issue"]),
            "field_credit": credit, "efficiency_penalty": 0.0, "hygiene_penalty": 0.0,
        }

    tier = task.get("tier", "triage")
    par_actions = PAR_ACTIONS.get(tier, 15)
    max_actions = int(outcome.get("max_actions", MAX_ACTIONS))
    action_count = int(outcome.get("action_count", outcome.get("actions", par_actions)))
    invalid_actions = max(0, int(outcome.get("invalid_actions", 0)))
    noop_actions = max(0, int(outcome.get("noop_actions", 0)))
    termination_reason = outcome.get("termination_reason")

    if outcome["reward"] == 1:
        excess_actions = max(0, action_count - par_actions)
        max_excess = max(1, max_actions - par_actions)
        efficiency_penalty = 0.15 * min(1.0, excess_actions / max_excess)
        invalid_penalty = min(0.05, 0.02 * invalid_actions)
        noop_penalty = min(0.05, 0.015 * noop_actions)
        hygiene_penalty = invalid_penalty + noop_penalty
        reward = round(max(EXACT_REWARD_FLOOR, 1.0 - efficiency_penalty - hygiene_penalty), 6)
        return {
            "mode": mode,
            "reward": reward,
            "exact": True,
            "right_case": True,
            "par_actions": par_actions,
            "action_count": action_count,
            "field_credit": 1.0,
            "efficiency_penalty": round(efficiency_penalty, 6),
            "hygiene_penalty": round(hygiene_penalty, 6),
        }

    right_case = False
    field_credit = 0.0
    if (
        mode == "shaped_v5"
        and len(records) == 1
        and records[0].get("customer_id") == expected["customer_id"]
    ):
        saved = records[0]
        right_case = _matches_expected_case(str(saved.get("issue", "")), expected["issue"])
        if right_case:
            # Strict right-case gating prevents harvesting free credit from wrong cases.
            field_credit = 0.10
            if saved.get("issue") == expected["issue"]:
                field_credit += 0.05
            if saved.get("contact") == expected["contact"]:
                field_credit += 0.12
            if saved.get("subject") == expected["subject"]:
                field_credit += 0.12
            if saved.get("priority") == expected["priority"]:
                field_credit += 0.11

    # Penalize only provably broken/wasteful behavior on failures (not raw action count).
    hygiene_penalty = min(
        0.20,
        0.03 * invalid_actions
        + 0.02 * noop_actions
        + (0.05 if termination_reason in {"action_limit", "timeout"} or reason in {"action_limit", "timeout"} else 0.0)
        + (0.05 if reason == "duplicate_or_extra_requests" else 0.0),
    )
    reward = round(max(MIN_TRAINING_REWARD, field_credit - hygiene_penalty), 6)
    return {
        "mode": mode,
        "reward": reward,
        "exact": False,
        "right_case": right_case,
        "par_actions": par_actions,
        "action_count": action_count,
        "field_credit": round(field_credit, 6),
        "efficiency_penalty": 0.0,
        "hygiene_penalty": round(hygiene_penalty, 6),
    }


def training_reward(task: dict, outcome: dict, *, mode: str = "shaped_v5") -> float:
    """Action-aware, right-case-gated training reward."""
    return float(training_reward_breakdown(task, outcome, mode=mode)["reward"])


def verify_records(task: dict, records: list[dict], termination_reason: str | None = None) -> dict:
    """Score the actual application state. Model claims never enter this function."""
    expected = task["verifier"]
    if termination_reason == "environment_error":
        # Infrastructure failures must never become positive training examples,
        # even if a partially completed operation happened to save a record.
        reason = "environment_error"
    elif not records:
        reason = (
            termination_reason
            if termination_reason in {"action_limit", "timeout", "environment_error"}
            else "no_request"
        )
    elif len(records) != 1:
        reason = "duplicate_or_extra_requests"
    else:
        mismatches = [key for key, value in expected.items() if records[0].get(key) != value]
        reason = "success" if not mismatches else "incorrect_" + mismatches[0]
    return {
        "reward": int(reason == "success"),
        "reason": reason,
        "records": copy.deepcopy(records),
        "record_count": len(records),
    }


class BrowserEpisode:
    """An isolated browser attempt; create with ``await BrowserEpisode.create(task)``."""

    @classmethod
    async def create(
        cls,
        task: dict,
        browser=None,
        artifact_dir: str | Path | None = None,
        max_actions: int = MAX_ACTIONS,
        timeout_seconds: float = TIMEOUT_SECONDS,
    ):
        from playwright.async_api import async_playwright

        self = cls()
        self.task = copy.deepcopy(task)
        self.actions = 0
        self.invalid_actions = 0
        self.noop_actions = 0
        self.repeated_noop_streak = 0
        self.max_noop_streak = 0
        self.active_tab = "none"
        self.visited_tabs: list[str] = []
        self.done = False
        self.termination_reason = None
        self.trace: list[dict[str, Any]] = []
        self.max_actions = max_actions
        self.timeout_seconds = timeout_seconds
        self.artifact_dir = Path(artifact_dir) if artifact_dir else None
        if self.artifact_dir:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self._playwright = None
        self._owns_browser = browser is None
        self.browser = browser
        self.context = None
        self._started = time.perf_counter()
        if browser is None:
            self._playwright = await async_playwright().start()
            self.browser = await self._playwright.chromium.launch(headless=True)
        try:
            self.context = await self.browser.new_context(
                viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1
            )
            # No app action needs the network. Block it to keep attempts reproducible.
            await self.context.route("**/*", lambda route: route.abort())
            self.page = await self.context.new_page()
            self.page.set_default_timeout(5000)
            serialized = json.dumps(task["initial_state"]["customers"]).replace("</", "<\\/")
            await self.page.set_content(_HTML.replace("__CUSTOMERS__", serialized), wait_until="load")
            self._started = time.perf_counter()
            return self
        except BaseException:
            await self.close()
            raise

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self._started

    def _check_timeout(self):
        if not self.done and self.elapsed_s >= self.timeout_seconds:
            self.done = True
            self.termination_reason = "timeout"

    async def _read_ui_state(self) -> dict[str, Any]:
        return await self.page.evaluate("() => window.__uiState()")

    async def screenshot(self) -> str:
        """Return viewport PNG bytes encoded as base64, without resizing."""
        self._check_timeout()
        png = await self.page.screenshot(type="png", full_page=False, animations="disabled")
        if self.artifact_dir:
            (self.artifact_dir / f"screen-{self.actions:03d}.png").write_bytes(png)
        return base64.b64encode(png).decode("ascii")

    @staticmethod
    def _validate(action: Any, normalized: bool = False) -> str | None:
        if not isinstance(action, dict):
            return "Action must be a JSON object."
        kind = action.get("action")
        fields = {
            "click": {"action", "x", "y"},
            "type": {"action", "text"},
            "scroll": {"action", "dy"},
            "press": {"action", "key"},
            "finish": {"action"},
        }
        if not isinstance(kind, str) or kind not in fields:
            return "Unknown action."
        if set(action) != fields[kind]:
            return f"{kind} requires exactly: {', '.join(sorted(fields[kind]))}."
        if kind == "click":
            if type(action["x"]) is not int or type(action["y"]) is not int:
                return "Click coordinates must be integers."
            if normalized:
                if not (0 <= action["x"] <= 1000 and 0 <= action["y"] <= 1000):
                    return "Click coordinates must be between 0 and 1000 on both axes."
            elif not (0 <= action["x"] < WIDTH and 0 <= action["y"] < HEIGHT):
                return f"Click coordinates must lie inside {WIDTH}x{HEIGHT}."
        if kind == "type" and (not isinstance(action["text"], str) or len(action["text"]) > 2000):
            return "Text must be a string of at most 2000 characters."
        if kind == "scroll" and (type(action["dy"]) is not int or not -1200 <= action["dy"] <= 1200):
            return "Scroll dy must be an integer between -1200 and 1200."
        if kind == "press" and (not isinstance(action["key"], str) or action["key"] not in ALLOWED_KEYS):
            return "Key is not allowed."
        return None

    async def step(self, action: dict, *, normalized: bool = False) -> dict:
        self._check_timeout()
        if self.done:
            return self._status("Episode has already ended.")
        self.actions += 1
        error = self._validate(action, normalized)
        click_position = None
        ui_changed = True
        warning = None
        if error:
            self.invalid_actions += 1
            ui_changed = False
        else:
            try:
                kind = action["action"]
                before = await self._read_ui_state() if kind != "finish" else None
                if kind == "click":
                    x, y = action["x"], action["y"]
                    if normalized:
                        x = round(x * (WIDTH - 1) / 1000)
                        y = round(y * (HEIGHT - 1) / 1000)
                    await self.page.mouse.click(x, y)
                    click_position = {"x": x, "y": y}
                elif kind == "type":
                    await self.page.keyboard.insert_text(action["text"])
                elif kind == "scroll":
                    await self.page.mouse.wheel(0, action["dy"])
                    await self.page.wait_for_timeout(80)
                elif kind == "press":
                    await self.page.keyboard.press(action["key"])
                else:
                    self.done = True
                    self.termination_reason = "finished"
                if before is not None:
                    after = await self._read_ui_state()
                    self.active_tab = str(after.get("tab", "none"))
                    if self.active_tab != "none" and self.active_tab not in self.visited_tabs:
                        self.visited_tabs.append(self.active_tab)
                    ui_changed = after != before
                    if not ui_changed:
                        self.noop_actions += 1
                        self.repeated_noop_streak += 1
                        self.max_noop_streak = max(self.max_noop_streak, self.repeated_noop_streak)
                        if self.repeated_noop_streak >= 2:
                            warning = (
                                f"Last {self.repeated_noop_streak} actions caused no UI change "
                                f"(active tab: {self.active_tab}). Check coordinates or switch tabs."
                            )
                        else:
                            warning = f"No UI change (active tab: {self.active_tab})."
                    else:
                        self.repeated_noop_streak = 0
                        if after.get("form_error"):
                            warning = str(after["form_error"])
            except Exception as exc:
                error = f"Browser operation failed: {type(exc).__name__}"
                ui_changed = False
                self.done = True
                self.termination_reason = "environment_error"
        if not self.done and self.actions >= self.max_actions:
            self.done = True
            self.termination_reason = "action_limit"
        self._check_timeout()
        status = self._status(error, ui_changed=ui_changed, warning=warning)
        self.trace.append({"step": self.actions, "action": copy.deepcopy(action), **status})
        if click_position is not None:
            self.trace[-1]["executed_pixel"] = click_position
        if self.artifact_dir:
            (self.artifact_dir / "actions.json").write_text(json.dumps(self.trace, indent=2) + "\n")
        return status

    def _status(
        self,
        error: str | None = None,
        *,
        ui_changed: bool | None = None,
        warning: str | None = None,
    ) -> dict:
        payload = {
            "done": self.done,
            "termination_reason": self.termination_reason,
            "action_count": self.actions,
            "actions_remaining": max(0, self.max_actions - self.actions),
            "invalid_actions": self.invalid_actions,
            "noop_actions": self.noop_actions,
            "active_tab": self.active_tab,
            "elapsed_s": self.elapsed_s,
            "error": error,
        }
        if ui_changed is not None:
            payload["ui_changed"] = ui_changed
        if warning is not None:
            payload["warning"] = warning
        return payload

    async def verify(self) -> dict:
        """Read private application state, then check all required fields."""
        self._check_timeout()
        try:
            records = await self.page.evaluate("() => structuredClone(window.appRecords)")
            result = verify_records(self.task, records, self.termination_reason)
        except Exception:
            self.done = True
            self.termination_reason = "environment_error"
            result = {"reward": 0, "reason": "environment_error", "records": [], "record_count": 0}
        result.update(self._status())
        result["max_actions"] = self.max_actions
        result["max_noop_streak"] = self.max_noop_streak
        result["visited_tabs"] = list(self.visited_tabs)
        result["task_id"] = self.task["task_id"]
        if self.artifact_dir:
            (self.artifact_dir / "outcome.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    async def close(self):
        if self.context is not None:
            await self.context.close()
            self.context = None
        if self._owns_browser and self.browser is not None:
            await self.browser.close()
            self.browser = None
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None


async def run_oracle(
    task: dict,
    browser=None,
    artifact_dir: str | Path | None = None,
    wrong_customer: bool = False,
    field_inputs: dict | None = None,
) -> dict:
    """Test-only oracle: check known success/failure using real pixel actions.

    This helper reads hidden task criteria and DOM element locations solely to
    validate the environment. Never expose it to the policy or use its actions
    as claimed model rollouts. The agent server uses BrowserEpisode directly.
    """
    episode = await BrowserEpisode.create(task, browser=browser, artifact_dir=artifact_dir)
    try:
        async def click(selector: str):
            locator = episode.page.locator(selector)
            box = await locator.bounding_box()
            if box is None:
                raise AssertionError(f"Oracle could not locate {selector}")
            center_y = box["y"] + box["height"] / 2
            if not 10 <= center_y < HEIGHT - 10:
                await episode.step({"action": "scroll", "dy": 350 if center_y >= HEIGHT - 10 else -350})
                box = await locator.bounding_box()
            # Exercise the same normalized pointer path used by the model.
            x = round(1000 * (box["x"] + box["width"] / 2) / (WIDTH - 1))
            y = round(1000 * (box["y"] + box["height"] / 2) / (HEIGHT - 1))
            await episode.step({"action": "click", "x": x, "y": y}, normalized=True)
            await episode.screenshot()

        expected = task["verifier"]
        inputs = {**expected, **(field_inputs or {})}
        customers = task["initial_state"]["customers"]
        selected = next(
            c for c in customers
            if (c["customer_id"] != expected["customer_id"] if wrong_customer else c["customer_id"] == expected["customer_id"])
        )
        customer_index = customers.index(selected)
        await episode.screenshot()
        await click(f".customer:nth-child({customer_index + 1})")
        # Billing is the initial queue; click Access only when needed so the oracle stays lean.
        if task["variant"] != "billing":
            await click(f'button[data-kind="{task["variant"]}"]')
        note = next(c for c in customers if c["customer_id"] == expected["customer_id"])
        ref = next(c["ref"] for c in note["cases"] if c["note"] == expected["issue"])
        if not wrong_customer:
            await click(f'button.ref:text-is("{ref}")')
        if task["tier"] in {"triage", "priority", "routing"}:
            await click('button[data-tab="routing"]')
        await click('button[data-tab="form"]')
        for field in ("contact", "issue", "subject"):
            await click(f"#{field}")
            await episode.step({"action": "type", "text": inputs[field]})
            await episode.screenshot()
        await click(f'#priority label:has(input[value="{inputs["priority"]}"])')
        await click("#save")
        await episode.step({"action": "finish"})
        await episode.screenshot()
        result = await episode.verify()
        result["oracle_only"] = True
        return result
    finally:
        await episode.close()
