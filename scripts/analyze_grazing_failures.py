"""Count strict-release failure modes in the original P1 and P2 pilot reports.

Run with python -m scripts.analyze_grazing_failures --outputs /path/to/outputs.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from eta0.physical_release_audit import AUDIT_SCHEMA, CONTACT_FAILURE
from research.paper_stats import ARM0, ARM2B, CONTEXT_ARMS, MANIFESTS, OUTPUT, Episode, load_reports

_COHORTS = {
    "p1_1234": (ARM0, ARM2B),
    "p1_2027": (ARM0, ARM2B),
    "p2": tuple(CONTEXT_ARMS.values()),
}
_PREDICATE_FAILURE = "native_predicate_failed_after_release"
_VELOCITY_FAILURES = {"target_linear_velocity_exceeded", "target_angular_velocity_exceeded"}


def summarize_failures(episodes: Sequence[Episode]) -> dict:
    counts = Counter(
        native_positives=0,
        strict_failures=0,
        contact_failures=0,
        pure_grazing=0,
        mixed_contact_failures=0,
        velocity_failures=0,
        pure_velocity=0,
        predicate_drops=0,
    )
    combinations: Counter[tuple[str, ...]] = Counter()
    for episode in episodes:
        if not episode.native:
            continue
        counts["native_positives"] += 1
        audit = episode.result.get("release_audit") or {}
        passed = audit.get("strict_release_pass")
        reasons = audit.get("failure_reasons")
        if (
            audit.get("schema_version") != AUDIT_SCHEMA
            or audit.get("status") != "audited"
            or audit.get("hold_seconds") != 1.5
            or type(passed) is not bool
            or not isinstance(reasons, list)
            or passed != (not reasons)
            or type(audit.get("predicate_after")) is not bool
            or (_PREDICATE_FAILURE in reasons) != (not audit["predicate_after"])
        ):
            raise ValueError(f"Invalid standard 1.5s release audit at {episode.identity()}")
        if passed:
            continue

        failures = set(reasons)
        combinations[tuple(sorted(failures))] += 1
        counts["strict_failures"] += 1
        counts["contact_failures"] += CONTACT_FAILURE in failures
        counts["pure_grazing"] += failures == {CONTACT_FAILURE}
        counts["mixed_contact_failures"] += CONTACT_FAILURE in failures and len(failures) > 1
        counts["velocity_failures"] += bool(failures & _VELOCITY_FAILURES)
        counts["pure_velocity"] += failures <= _VELOCITY_FAILURES
        counts["predicate_drops"] += _PREDICATE_FAILURE in failures

    return {
        **counts,
        "failure_combinations": [
            {"reasons": list(reasons), "episodes": n} for reasons, n in sorted(combinations.items())
        ],
    }


def analyze_grazing_failures(outputs: Path, manifests: Path) -> dict:
    reports, _ = load_reports(outputs, manifests, report_keys=tuple(_COHORTS))
    episodes = [ep for key, arms in _COHORTS.items() for arm in arms for ep in reports[key][arm]]
    by_task = defaultdict(list)
    by_arm = defaultdict(list)
    by_task_and_arm = defaultdict(list)
    for episode in episodes:
        by_task[episode.task].append(episode)
        by_arm[episode.arm].append(episode)
        by_task_and_arm[(*episode.task, episode.arm)].append(episode)
    return {
        "overall": summarize_failures(episodes),
        "by_task": [
            {"suite": suite, "task_id": task_id, **summarize_failures(rows)}
            for (suite, task_id), rows in sorted(by_task.items())
        ],
        "by_arm": {arm: summarize_failures(rows) for arm, rows in sorted(by_arm.items())},
        "by_task_and_arm": [
            {"suite": suite, "task_id": task_id, "arm": arm, **summarize_failures(rows)}
            for (suite, task_id, arm), rows in sorted(by_task_and_arm.items())
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=OUTPUT)
    parser.add_argument("--manifests", type=Path, default=MANIFESTS)
    args = parser.parse_args()
    print(json.dumps(analyze_grazing_failures(args.outputs, args.manifests), indent=2))


if __name__ == "__main__":
    main()
