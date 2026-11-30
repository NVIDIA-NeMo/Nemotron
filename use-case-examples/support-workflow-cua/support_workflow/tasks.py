"""Build deterministic customer-group-disjoint synthetic task manifests.

All names, contacts, and records are invented; .example is a reserved domain.
Only ``instruction`` and browser screenshots are model observations. The
``verifier`` dictionary must remain on the environment side of the boundary.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

LEGACY_VERSION = "support-workflow-v3-triage"
DATASET_VERSION = "support-workflow-v5-curriculum"
ANCHOR_SHA256 = "f44c3de9bf31ca16e45735de83d2cbcf9c77d90f51eeefe3cec539008a3f951e"
DATASET_LICENSE = "CC0-1.0"


def _customer(group: int, index: int) -> dict:
    rng = random.Random(f"v3-customer-{group}-{index}")
    sites = ("North", "South", "West", "East", "Central")
    account = f"C{group}-{index}"
    brand = "Cedar" if index < 3 else "Maple"
    names = rng.sample(("arun", "mai", "jo", "luis", "ava", "rene", "dev", "kim"), 5)
    teams = {}
    cases = []
    for k, kind in enumerate(("billing", "access")):
        teams[kind] = {
            shift: f"{names[2 * k + j]}.{group}{index}@desk.example"
            for j, shift in enumerate(("early", "late"))
        }
        refs = rng.sample(range(101, 999), 6)
        topics = rng.sample(
            (
                "credit adjustment", "service renewal", "seat migration",
                "approval handoff", "monthly close", "workspace transfer",
            ),
            6,
        )
        due = rng.sample(range(3, 26), 4)
        # Two eligible cases share the earliest deadline. The obsolete, already
        # linked and on-hold cases can all look more urgent than the correct one.
        seats = rng.sample(range(5, 81), 6)
        for j in range(6):
            ref = f"{kind[0].upper()}{refs[j]}"
            cases.append(
                dict(
                    ref=ref,
                    kind=kind,
                    status=("Closed", "Open", "On hold", "Open", "Open", "Open")[j],
                    linked=j == 1,
                    due=(1, 2, 2, due[0], due[0], max(due) + 1)[j],
                    seats=seats[j],
                    opened=rng.choice(("09:10", "12:40", "13:59", "14:00", "15:20", "17:10")),
                    workaround=rng.choice((True, False)),
                    owner=f"{names[4]}.{group}{index}@desk.example",
                    note=f"{topics[j].capitalize()} needs {kind} review for {ref}.",
                )
            )
    rng.shuffle(cases)
    return dict(
        customer_id=account,
        name=f"{brand} Services {group}",
        site=sites[index],
        code=f"{sites[index][:2].upper()}{rng.randrange(11, 99)}",
        cases=cases,
        teams=teams,
    )


def tasks_for_group(group: int, split: str, position: int, group_count: int) -> list[dict]:
    customers = [_customer(group, i) for i in range(5)]
    tasks = []
    for variant, kind in enumerate(("billing", "access")):
        rng = random.Random(f"v3-task-{group}-{kind}")
        target = customers[rng.randrange(3)]
        cases = [c for c in target["cases"] if c["kind"] == kind]
        tier = "lookup" if (position + variant) % 2 == 0 else "triage"
        address = f'{target["name"]}, {target["site"]} site'
        if tier == "lookup":
            case = rng.choice([c for c in cases if c["status"] == "Open" and not c["linked"]])
            priority = ("Normal", "Low", "Urgent")[(position + variant) % 3]
            contact = case["owner"]
            subject = f'Follow-up {case["ref"]}'
            job = (
                f'Open {kind} case {case["ref"]}. Use the case owner as contact, set priority to {priority}, '
                f'and enter the subject "{subject}".'
            )
        else:
            candidates = [c for c in cases if c["status"] == "Open" and not c["linked"]]
            case = min(candidates, key=lambda c: (c["due"], -c["seats"]))
            contact = target["teams"][kind]["early" if case["opened"] < "14:00" else "late"]
            priority = (
                "Urgent" if not case["workaround"] and case["seats"] >= 40
                else "Low" if case["workaround"] and case["seats"] < 40
                else "Normal"
            )
            subject = f'{target["code"]}/{case["ref"]}'
            job = (
                f'Triage the {kind} queue. Among open cases without a linked request, choose the earliest '
                'due day. Break ties by the largest number of affected seats. Apply the site routing '
                'policy for the duty contact, priority and subject.'
            )
        tasks.append(
            dict(
                task_id=f"support-{group}-{variant}",
                group_id=f"customer-group-{group}",
                split=split,
                dataset_version=LEGACY_VERSION,
                variant=kind,
                tier=tier,
                instruction=(
                    f'At {address}, save exactly one new support request. {job} '
                    'Copy the selected case note verbatim into Issue details. Confirm the save and finish.'
                ),
                initial_state={"customers": customers, "requests": []},
                verifier={
                    "customer_id": target["customer_id"],
                    "contact": contact,
                    "issue": case["note"],
                    "priority": priority,
                    "subject": subject,
                },
            )
        )
    return tasks


def _account(task):
    return next(
        c for c in task["initial_state"]["customers"]
        if c["customer_id"] == task["verifier"]["customer_id"]
    )


def _contenders(task):
    eligible = [
        c for c in _account(task)["cases"]
        if c["kind"] == task["variant"] and c["status"] == "Open" and not c["linked"]
    ]
    deadline = min(c["due"] for c in eligible)
    first, second = [c for c in eligible if c["due"] == deadline]
    return first, second


def _priority(case):
    matrix = {True: ("Low", "Normal"), False: ("Normal", "Urgent")}
    return matrix[case["workaround"]][case["seats"] >= 40]


def _set_drill(task, tier, suffix, case, job, subject, priority, *, contact=None, custom_instruction=None):
    target = _account(task)
    instruction = custom_instruction or (
        f'At {target["name"]}, {target["site"]} site, save exactly one new support request. '
        f'{job} Use the case owner as contact and enter the subject "{subject}". '
        'Copy the selected case note verbatim into Issue details. Confirm the save and finish.'
    )
    task.update(
        task_id=f'{task["group_id"]}-{tier}-{suffix}',
        tier=tier,
        dataset_version=DATASET_VERSION,
        instruction=instruction,
    )
    task["verifier"].update(
        contact=case["owner"] if contact is None else contact,
        issue=case["note"],
        priority=priority,
        subject=subject,
    )
    return task


def _tie_drills(group, index):
    """4 counterfactual variants per group: seat swap x row order."""
    template = tasks_for_group(group, "train", index, 4)[index % 2]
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
            winner = max((first, second), key=lambda case: case["seats"])
            job = (
                f'In the {task["variant"]} queue, choose the earliest due open case without a linked '
                'request. If tied, choose the one with more affected seats. Set priority to Normal.'
            )
            yield _set_drill(
                task, "tie-break", f"{int(swapped)}{int(reversed_rows)}", winner, job, "Queue review", "Normal"
            )


def _priority_drills(group, index):
    """All 4 cells of the priority matrix on the exact 39 vs 40 seat boundary."""
    template = tasks_for_group(group, "train", index, 4)[index % 2]
    cells = (
        ("low", True, 39),
        ("normal-wa", True, 40),
        ("normal-nowa", False, 39),
        ("urgent", False, 40),
    )
    for suffix, workaround, seats in cells:
        task = copy.deepcopy(template)
        case = _contenders(task)[0]
        case.update(workaround=workaround, seats=seats)
        job = (
            f'Open {task["variant"]} case {case["ref"]}. Determine its priority from the site routing '
            'policy using affected seats and workaround availability.'
        )
        yield _set_drill(task, "priority", suffix, case, job, "Policy review", _priority(case))


def _routing_drills(group, index):
    """4 shift-boundary & dispatch-subject drills per group (early vs late shift + site code/ref)."""
    template = tasks_for_group(group, "train", index, 4)[index % 2]
    # Directly exercise the 13:59 vs 14:00 shift cutoff plus non-boundary times.
    times = (("early-mid", "12:40"), ("early-edge", "13:59"), ("late-edge", "14:00"), ("late-mid", "15:20"))
    for suffix, opened in times:
        task = copy.deepcopy(template)
        target = _account(task)
        case = _contenders(task)[0]
        case["opened"] = opened
        shift = "early" if opened < "14:00" else "late"
        contact = target["teams"][task["variant"]][shift]
        subject = f'{target["code"]}/{case["ref"]}'
        instruction = (
            f'At {target["name"]}, {target["site"]} site, save exactly one new support request. '
            f'Open {task["variant"]} case {case["ref"]}. Apply the site routing policy for the duty '
            'contact and dispatch subject. Set priority to Normal. Copy the selected case note verbatim '
            'into Issue details. Confirm the save and finish.'
        )
        yield _set_drill(
            task, "routing", suffix, case, "", subject, "Normal",
            contact=contact, custom_instruction=instruction,
        )


def _workflow_pair(group, position, split):
    pair = tasks_for_group(group, split, position, 1)
    for task in pair:
        task["dataset_version"] = DATASET_VERSION
        if task["tier"] == "lookup":
            continue
        first, second = _contenders(task)
        # Alternate order within each queue as well as across priorities.
        winner, other = (first, second) if position % 4 in (0, 3) else (second, first)
        priority = ("Normal", "Low", "Urgent")[position % 3]
        high = priority == "Urgent" or (priority == "Normal" and position % 2 == 0)
        rng = random.Random(f"v4-queue-{group}")
        winner["seats"] = rng.randint(40, 79) if high else rng.randint(18, 39)
        other["seats"] = rng.randint(5, winner["seats"] - 1)
        winner["workaround"] = priority == "Low" or (priority == "Normal" and high)
        account = _account(task)
        shift = "early" if winner["opened"] < "14:00" else "late"
        task["verifier"].update(
            issue=winner["note"],
            priority=_priority(winner),
            contact=account["teams"][task["variant"]][shift],
            subject=account["code"] + "/" + winner["ref"],
        )
    return pair


def generate_tasks() -> dict[str, list[dict]]:
    # Phase 1 (steps 1-12, 24 prompts): balanced foundation warmup
    # (2 complete 4-variant counterfactual families per sub-skill).
    foundation = [task for i in range(2) for task in _tie_drills(4100 + i, i)]
    foundation.extend(task for i in range(2) for task in _priority_drills(4200 + i, i))
    foundation.extend(task for i in range(2) for task in _routing_drills(4250 + i, i))
    random.Random("v5-foundation").shuffle(foundation)

    # Phase 2 (steps 13-60, 96 prompts): composed triage + 25% refresher drills + 12.5% lookup retention.
    # Starting composed triage at step 13 ensures a 20-step screening run sees both drills and full triage.
    composed = [task for i in range(2, 4) for task in _tie_drills(4100 + i, i)]
    composed.extend(task for i in range(2, 4) for task in _priority_drills(4200 + i, i))
    composed.extend(task for i in range(2, 4) for task in _routing_drills(4250 + i, i))
    for i in range(60):
        for task in _workflow_pair(4300 + i, i, "train"):
            if task["tier"] == "triage" or i % 5 == 0:
                composed.append(task)
    random.Random("v5-composed").shuffle(composed)

    # Phase 3 (steps 61-120, 120 prompts): extension triage + 10% refresher drills + 10% lookup retention.
    extension = [task for task in _tie_drills(4104, 4)]
    extension.extend(task for task in _priority_drills(4204, 4))
    extension.extend(task for task in _routing_drills(4254, 4))
    for i in range(96):
        for task in _workflow_pair(4600 + i, i, "train"):
            if task["tier"] == "triage" or i % 8 == 0:
                extension.append(task)
    random.Random("v5-extension").shuffle(extension)

    return {
        "train": foundation + composed + extension,
        "validation": [t for i in range(10) for t in tasks_for_group(240 + i, "validation", i, 10)],
        "development": [t for i in range(10) for t in _workflow_pair(4400 + i, i, "development")],
        "test": [t for i in range(10) for t in _workflow_pair(4500 + i, i, "test")],
    }


def write_dataset(output_dir: str | Path) -> dict:
    """Write manifests and a provenance manifest, returning the metadata."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "version": DATASET_VERSION,
        "license": DATASET_LICENSE,
        "provenance": "Deterministically generated fictional customer records; no external data.",
        "split_unit": "customer group, including all target and distractor records",
        "model_observation_fields": ["instruction"],
        "private_fields": ["verifier"],
        "splits": {},
    }
    for split, tasks in generate_tasks().items():
        payload = "".join(json.dumps(task, ensure_ascii=False, sort_keys=True) + "\n" for task in tasks)
        path = output_dir / f"{split}.jsonl"
        if split == "validation" and hashlib.sha256(payload.encode()).hexdigest() != ANCHOR_SHA256:
            raise ValueError("Frozen v3 validation manifest changed")
        path.write_text(payload, encoding="utf-8")
        metadata["splits"][split] = {
            "tasks": len(tasks),
            "groups": len({task["group_id"] for task in tasks}),
            "sha256": hashlib.sha256(payload.encode()).hexdigest(),
            "file": path.name,
        }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(write_dataset(args.output_dir), indent=2))
