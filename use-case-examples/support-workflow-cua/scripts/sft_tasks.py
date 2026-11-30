"""Deterministic, strictly disjoint SFT warm-start task generator (v6).

Generates balanced training (480) and internal validation (30) tasks using
dedicated customer group ranges completely disjoint from ALL v1-v5 splits:
  - Frozen validation anchor:  groups   240..249
  - v5 RL train curriculum:    groups  4100..4104, 4200..4204, 4250..4254,
                                       4300..4359, 4600..4695
  - Development probe split:   groups  4400..4409
  - Held-out test split:       groups  4500..4509
  - SFT train (this module):   groups 10000..10347  (480 tasks)
  - SFT val   (this module):   groups 11000..11029  ( 30 tasks)

Reuses the exact same customer/case/UI structure and verifier semantics from
``support_workflow.tasks`` while explicitly balancing every failure mode
observed in the v5 RL run (Urgent/Low/Normal priorities, 13:59/14:00 shift
cutoffs, 39/40 seat boundaries, billing/access queues, tie-break row orders,
and Cedar/Maple sidebar rows).
"""

from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

V5_REPO = Path(__file__).resolve().parents[1]
if str(V5_REPO) not in sys.path:
    sys.path.insert(0, str(V5_REPO))

from support_workflow.tasks import (  # noqa: E402
    _account,
    _contenders,
    _customer,
    _priority,
    _set_drill,
)

SFT_DATASET_VERSION = "support-workflow-v6-sft-warmstart"
SFT_TRAIN_GROUP_START = 10000
SFT_VAL_GROUP_START = 11000


def _make_base_task(
    group: int,
    split: str,
    kind: str,
    tier: str,
    *,
    target_index: int,
    task_id: str,
) -> tuple[dict, dict]:
    customers = [_customer(group, i) for i in range(5)]
    target = customers[target_index]
    address = f'{target["name"]}, {target["site"]} site'
    task = {
        "task_id": task_id,
        "group_id": f"customer-group-{group}",
        "split": split,
        "dataset_version": SFT_DATASET_VERSION,
        "variant": kind,
        "tier": tier,
        "instruction": (
            f"At {address}, save exactly one new support request. "
            "Copy the selected case note verbatim into Issue details. Confirm the save and finish."
        ),
        "initial_state": {"customers": customers, "requests": []},
        "verifier": {
            "customer_id": target["customer_id"],
            "contact": "",
            "issue": "",
            "priority": "",
            "subject": "",
        },
    }
    return task, target


def build_triage_task(
    group: int,
    split: str,
    idx: int,
    *,
    kind: str,
    target_priority: str,
    shift: str,
    boundary_seats: bool,
    boundary_time: bool,
    winner_first: bool,
    target_index: int,
) -> dict:
    """Build a balanced full-triage task with exact verifier ground truth."""
    rng = random.Random(f"v6-sft-triage-{group}-{idx}")
    task, target = _make_base_task(
        group,
        split,
        kind,
        "triage",
        target_index=target_index,
        task_id=f"sft-{group}-triage",
    )
    first, second = _contenders(task)
    winner, other = (first, second) if winner_first else (second, first)

    if target_priority == "Urgent":
        workaround = False
        seats = 40 if boundary_seats else rng.randint(40, 79)
    elif target_priority == "Low":
        workaround = True
        seats = 39 if boundary_seats else rng.randint(18, 39)
    else:
        assert target_priority == "Normal"
        if idx % 2 == 0:
            workaround = True
            seats = 40 if boundary_seats else rng.randint(40, 79)
        else:
            workaround = False
            seats = 39 if boundary_seats else rng.randint(18, 39)

    winner["workaround"] = workaround
    winner["seats"] = seats
    other["seats"] = rng.randint(5, seats - 1)
    # Give distractor/other contender distinct properties so traps stay realistic.
    if boundary_time:
        winner["opened"] = "13:59" if shift == "early" else "14:00"
    else:
        winner["opened"] = rng.choice(("09:10", "12:40", "13:59")) if shift == "early" else rng.choice(("14:00", "15:20", "17:10"))

    computed_priority = _priority(winner)
    assert computed_priority == target_priority, (computed_priority, target_priority)
    computed_shift = "early" if winner["opened"] < "14:00" else "late"
    assert computed_shift == shift, (computed_shift, shift)

    # Double-check winner is strictly the unique min(due, -seats) among open unlinked cases of kind.
    eligible = [c for c in target["cases"] if c["kind"] == kind and c["status"] == "Open" and not c["linked"]]
    picked = min(eligible, key=lambda c: (c["due"], -c["seats"]))
    assert picked is winner

    address = f'{target["name"]}, {target["site"]} site'
    task["instruction"] = (
        f"At {address}, save exactly one new support request. "
        f"Triage the {kind} queue. Among open cases without a linked request, choose the earliest "
        "due day. Break ties by the largest number of affected seats. Apply the site routing "
        "policy for the duty contact, priority and subject. "
        "Copy the selected case note verbatim into Issue details. Confirm the save and finish."
    )
    task["verifier"] = {
        "customer_id": target["customer_id"],
        "contact": target["teams"][kind][shift],
        "issue": winner["note"],
        "priority": computed_priority,
        "subject": f'{target["code"]}/{winner["ref"]}',
    }
    return task


def build_lookup_task(
    group: int,
    split: str,
    idx: int,
    *,
    kind: str,
    priority: str,
    target_index: int,
) -> dict:
    """Build a balanced direct-lookup task (case owner + Follow-up <ref>)."""
    rng = random.Random(f"v6-sft-lookup-{group}-{idx}")
    task, target = _make_base_task(
        group,
        split,
        kind,
        "lookup",
        target_index=target_index,
        task_id=f"sft-{group}-lookup",
    )
    eligible = [c for c in target["cases"] if c["kind"] == kind and c["status"] == "Open" and not c["linked"]]
    case = rng.choice(eligible)
    subject = f'Follow-up {case["ref"]}'
    address = f'{target["name"]}, {target["site"]} site'
    task["instruction"] = (
        f"At {address}, save exactly one new support request. "
        f'Open {kind} case {case["ref"]}. Use the case owner as contact, set priority to {priority}, '
        f'and enter the subject "{subject}". '
        "Copy the selected case note verbatim into Issue details. Confirm the save and finish."
    )
    task["verifier"] = {
        "customer_id": target["customer_id"],
        "contact": case["owner"],
        "issue": case["note"],
        "priority": priority,
        "subject": subject,
    }
    return task


def build_priority_drill_family(group: int, split: str, kind: str, target_index: int) -> list[dict]:
    """4 counterfactual priority-matrix boundary drills (39 vs 40 seats x workaround)."""
    template, _ = _make_base_task(group, split, kind, "priority", target_index=target_index, task_id=f"sft-{group}-priority")
    cells = (
        ("low", True, 39),
        ("normal-wa", True, 40),
        ("normal-nowa", False, 39),
        ("urgent", False, 40),
    )
    out = []
    for suffix, workaround, seats in cells:
        task = copy.deepcopy(template)
        case = _contenders(task)[0]
        case.update(workaround=workaround, seats=seats)
        job = (
            f'Open {kind} case {case["ref"]}. Determine its priority from the site routing '
            "policy using affected seats and workaround availability."
        )
        _set_drill(task, "priority", suffix, case, job, "Policy review", _priority(case))
        task["task_id"] = f"sft-{group}-priority-{suffix}"
        task["dataset_version"] = SFT_DATASET_VERSION
        out.append(task)
    return out


def build_routing_drill_family(group: int, split: str, kind: str, target_index: int) -> list[dict]:
    """4 shift-boundary & dispatch-subject drills (12:40, 13:59, 14:00, 15:20)."""
    template, _ = _make_base_task(group, split, kind, "routing", target_index=target_index, task_id=f"sft-{group}-routing")
    times = (("early-mid", "12:40"), ("early-edge", "13:59"), ("late-edge", "14:00"), ("late-mid", "15:20"))
    out = []
    for suffix, opened in times:
        task = copy.deepcopy(template)
        target = _account(task)
        case = _contenders(task)[0]
        case["opened"] = opened
        shift = "early" if opened < "14:00" else "late"
        contact = target["teams"][kind][shift]
        subject = f'{target["code"]}/{case["ref"]}'
        instruction = (
            f'At {target["name"]}, {target["site"]} site, save exactly one new support request. '
            f'Open {kind} case {case["ref"]}. Apply the site routing policy for the duty '
            "contact and dispatch subject. Set priority to Normal. Copy the selected case note verbatim "
            "into Issue details. Confirm the save and finish."
        )
        _set_drill(task, "routing", suffix, case, "", subject, "Normal", contact=contact, custom_instruction=instruction)
        task["task_id"] = f"sft-{group}-routing-{suffix}"
        task["dataset_version"] = SFT_DATASET_VERSION
        out.append(task)
    return out


def build_tie_drill_family(group: int, split: str, kind: str, target_index: int) -> list[dict]:
    """4 counterfactual tie-break drills (seat swap x row order)."""
    template, _ = _make_base_task(group, split, kind, "tie-break", target_index=target_index, task_id=f"sft-{group}-tie")
    out = []
    for swapped in (False, True):
        for reversed_rows in (False, True):
            task = copy.deepcopy(template)
            first, second = _contenders(task)
            if swapped:
                first["seats"], second["seats"] = second["seats"], first["seats"]
            if reversed_rows:
                cases = _account(task)["cases"]
                i, j = cases.index(first), cases.index(second)
                cases[i], cases[j] = cases[j], cases[i]
            winner = max((first, second), key=lambda c: c["seats"])
            job = (
                f"In the {kind} queue, choose the earliest due open case without a linked "
                "request. If tied, choose the one with more affected seats. Set priority to Normal."
            )
            suffix = f"{int(swapped)}{int(reversed_rows)}"
            _set_drill(task, "tie-break", suffix, winner, job, "Queue review", "Normal")
            task["task_id"] = f"sft-{group}-tie-break-{suffix}"
            task["dataset_version"] = SFT_DATASET_VERSION
            out.append(task)
    return out


def _pick_target_index(idx: int) -> int:
    """85% rows 0..2 (matching eval distribution) + 15% rows 3..4 (full sidebar coverage)."""
    if idx % 20 in (6, 13, 19):
        return 3 + (idx % 2)
    return idx % 3


def generate_sft_tasks() -> dict[str, list[dict]]:
    """Build strictly disjoint SFT train (480) and internal SFT val (30) manifests."""
    priorities = ("Urgent", "Low", "Normal")
    kinds = ("billing", "access")
    shifts = ("early", "late")

    # ---- SFT TRAIN: 480 tasks across groups 10000..10347 ----
    sft_train: list[dict] = []
    g = SFT_TRAIN_GROUP_START

    # 1) 240 full triage tasks (80 Urgent, 80 Low, 80 Normal; 120 billing, 120 access; 120 early, 120 late)
    for i in range(240):
        sft_train.append(
            build_triage_task(
                g,
                "sft_train",
                i,
                kind=kinds[i % 2],
                target_priority=priorities[(i // 2) % 3],
                shift=shifts[(i // 6) % 2],
                boundary_seats=(i % 5 == 0),
                boundary_time=(i % 4 == 0),
                winner_first=((i // 12) % 2 == 0),
                target_index=_pick_target_index(i),
            )
        )
        g += 1

    # 2) 64 priority boundary drills (16 groups x 4 cells)
    for i in range(16):
        sft_train.extend(build_priority_drill_family(g, "sft_train", kinds[i % 2], _pick_target_index(i)))
        g += 1

    # 3) 64 routing shift-boundary drills (16 groups x 4 times)
    for i in range(16):
        sft_train.extend(build_routing_drill_family(g, "sft_train", kinds[i % 2], _pick_target_index(i)))
        g += 1

    # 4) 48 tie-break counterfactual drills (12 groups x 4 variants)
    for i in range(12):
        sft_train.extend(build_tie_drill_family(g, "sft_train", kinds[i % 2], _pick_target_index(i)))
        g += 1

    # 5) 64 lookup tasks (balanced across priorities & queues)
    for i in range(64):
        sft_train.append(
            build_lookup_task(
                g,
                "sft_train",
                i,
                kind=kinds[i % 2],
                priority=priorities[(i // 2) % 3],
                target_index=_pick_target_index(i),
            )
        )
        g += 1

    random.Random("v6-sft-train-order").shuffle(sft_train)

    # ---- SFT VAL (internal loss/early-stopping only): 30 tasks across groups 11000..11029 ----
    sft_val: list[dict] = []
    vg = SFT_VAL_GROUP_START

    # 18 full triage (6 Urgent, 6 Low, 6 Normal; 9 billing, 9 access; 9 early, 9 late)
    for i in range(18):
        sft_val.append(
            build_triage_task(
                vg,
                "sft_val",
                i,
                kind=kinds[i % 2],
                target_priority=priorities[(i // 2) % 3],
                shift=shifts[(i // 6) % 2],
                boundary_seats=(i % 3 == 0),
                boundary_time=(i % 3 == 1),
                winner_first=(i % 2 == 0),
                target_index=i % 3,
            )
        )
        vg += 1

    # 6 lookup (2 Urgent, 2 Low, 2 Normal)
    for i in range(6):
        sft_val.append(
            build_lookup_task(
                vg,
                "sft_val",
                i,
                kind=kinds[i % 2],
                priority=priorities[(i // 2) % 3],
                target_index=i % 3,
            )
        )
        vg += 1

    # 6 representative drills (2 priority, 2 routing, 2 tie-break — 1 task per group so zero shared groups)
    sft_val.append(build_priority_drill_family(vg, "sft_val", "billing", 0)[3])  # urgent boundary
    vg += 1
    sft_val.append(build_priority_drill_family(vg, "sft_val", "access", 1)[0])   # low boundary
    vg += 1
    sft_val.append(build_routing_drill_family(vg, "sft_val", "billing", 2)[1])   # 13:59 early edge
    vg += 1
    sft_val.append(build_routing_drill_family(vg, "sft_val", "access", 0)[2])    # 14:00 late edge
    vg += 1
    sft_val.append(build_tie_drill_family(vg, "sft_val", "billing", 1)[3])       # swapped + reversed
    vg += 1
    sft_val.append(build_tie_drill_family(vg, "sft_val", "access", 2)[1])        # reversed
    vg += 1

    return {"sft_train": sft_train, "sft_val": sft_val}


if __name__ == "__main__":
    splits = generate_sft_tasks()
    summary = {k: len(v) for k, v in splits.items()}
    print(json.dumps(summary, indent=2))
