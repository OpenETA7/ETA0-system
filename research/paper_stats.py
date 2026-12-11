"""Reproduce the ACL 2027 statistical forensics from the archived pilot reports."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
MANIFESTS = ROOT / "research" / "manifests"
STEM = "paper_forensics_472runs"
SEED = 42
RESAMPLES = 10_000
ARM0 = "arm0_1204_xml_only"
ARM2B = "arm2b_selective_rescue_reset_1204_xml"
CONTEXT_ARMS = {
    "legacy": "p2_arm2b_legacy",
    "prefix_stable": "p2_arm2b_prefix_stable",
    "stage_c": "p2_arm2b_stage_compact_k6",
}
REWRITE_CATEGORIES = {"cross_lingual_zh", "cross_lingual_ja", "colloquial_indirect"}
TRIGGERS = (
    "consecutive_failures",
    "repeated_tracking_error",
    "periodic_progress_heartbeat",
    "spatial_stagnation",
)
PERCENTILES = (0, 5, 25, 50, 75, 95, 100)

# Qwen's seed-1234 Arm 2b is shared by the Pilot-20 and cross-VLM comparisons.
REPORTS = {
    "pilot_legacy": ("pilot-20261207-1204-checkpoint", 1234),
    "pilot_dflash_legacy": ("pilot-20261207-1204-dflash-legacy-checkpoint", 1234),
    "pilot_1234": ("pilot-20261207-1204-dflash-4block-k6", 1234),
    "pilot_2027": ("pilot-20261208-seed2027-4block-k6-qwen4max", 2027),
    "vlm_deepseek": ("pilot-20261208-upper-deepseek-v41flash-arm2b-k6", 1234),
    "vlm_kimi": ("pilot-20261208-upper-kimi-k31pro-arm2b-k6", 1234),
    "vlm_minimax": ("pilot-20261208-upper-minimax-m4-arm2b-k6", 1234),
    "p1_1234": ("p1-20261208-48case-seed1234-4block-k6-p0", 1234),
    "p1_2027": ("p1-20261208-48case-seed2027-4block-k6-p0", 2027),
    "rewrite_1234": ("p1-xling10-20261209-seed1234-ambonly-hb42", 1234),
    "rewrite_2027": ("p1-xling10-20261209-seed2027-ambonly-hb42", 2027),
    "p2": ("p2-20261209-context-ablation-seed1234", 1234),
}
EXTENSION_REPORTS = {
    "p3_multilingual_amb12": ("p3-20261211-multilingual-amb12-seed1234-codexvlm", 1234),
    "p3_stride_sweep": ("p3-20261211-stride-k4-k6-k10-seed1234-codexvlm", 1234),
}
CHECKPOINTS = {"pilot_legacy", "pilot_dflash_legacy"}
Task = tuple[str, int]


@dataclass(frozen=True)
class Episode:
    report: str
    seed: int
    case: dict
    arm: str
    result: dict

    @property
    def task(self) -> Task:
        return self.case["suite"], self.case["task_id"]

    @property
    def case_id(self) -> str:
        return self.case["case_id"]

    @property
    def category(self) -> str:
        return self.case["category"]

    @property
    def scored(self) -> bool:
        return type(self.result.get("success")) is bool

    @property
    def native(self) -> bool:
        return self.result.get("success") is True

    @property
    def strict(self) -> bool:
        return self.native and self.result["release_audit"]["strict_release_pass"]

    def identity(self) -> dict:
        return {
            "report": self.report,
            "seed": self.seed,
            "case_id": self.case_id,
            "category": self.category,
            "suite": self.task[0],
            "task_id": self.task[1],
            "arm": self.arm,
        }


Pair = tuple[Episode, Episode]


def percentile_summary(values: Sequence[float]) -> dict:
    percentiles = np.percentile(values, PERCENTILES) if len(values) else [None] * len(PERCENTILES)
    return dict(zip((f"p{p}" for p in PERCENTILES), percentiles, strict=True))


def cluster_groups(tasks: Sequence[Task]) -> dict[Task, list[int]]:
    groups = defaultdict(list)
    for index, task in enumerate(tasks):
        groups[task].append(index)
    return dict(sorted(groups.items()))


def bootstrap_mean_ci(values: Sequence[float], tasks: Sequence[Task]) -> list[float]:
    """Percentile interval for the episode-weighted mean, resampling whole task clusters."""
    if not len(values) or len(values) != len(tasks):
        raise ValueError("Bootstrap requires one task key per observation and at least one row")
    # Canonicalize cluster order and sum each cluster with full precision.
    groups = list(cluster_groups(tasks).values())
    totals = np.array([math.fsum(values[i] for i in group) for group in groups])
    sizes = np.array([len(group) for group in groups])
    draws = np.random.default_rng(SEED).integers(len(groups), size=(RESAMPLES, len(groups)))
    means = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()


def mcnemar_exact(gains: int, losses: int) -> float:
    """Two-sided conditional binomial test on discordant pairs."""
    if min(gains, losses) < 0:
        raise ValueError("Discordant counts must be nonnegative")
    n = gains + losses
    tail = sum(math.comb(n, k) for k in range(min(gains, losses) + 1))
    return min(1.0, 2 * tail / (1 << n))


def binary_pairs(before: Sequence[bool], after: Sequence[bool]) -> dict:
    if len(before) != len(after) or not len(before):
        raise ValueError("Binary comparisons require a nonempty paired sample")
    counts = Counter(zip(before, after, strict=True))
    gains, losses = counts[False, True], counts[True, False]
    return {
        "n": len(before),
        "baseline_successes": sum(before),
        "comparison_successes": sum(after),
        "both_succeed": counts[True, True],
        "both_fail": counts[False, False],
        "gains": gains,
        "losses": losses,
        "delta": (gains - losses) / len(before),
        "mcnemar_exact_p": mcnemar_exact(gains, losses),
    }


def wilcoxon_exact(differences: Sequence[float]) -> dict:
    """Exact two-sided signed-rank test under independent symmetric signs.

    Drop zero differences, assign midranks to ties, and compute the full sign
    distribution by subset-sum counts on doubled ranks.
    """
    ordered = sorted((abs(diff), diff > 0) for diff in differences if diff != 0)
    n = len(ordered)
    twice_w_plus = 0
    ranks = []
    first = 0
    while first < n:
        end = first + 1
        while end < n and ordered[end][0] == ordered[first][0]:
            end += 1
        twice_rank = first + 1 + end
        ranks.extend([twice_rank] * (end - first))
        twice_w_plus += twice_rank * sum(positive for _, positive in ordered[first:end])
        first = end
    rank_counts = [1]
    for rank in ranks:
        rank_counts.extend([0] * rank)
        for k in range(len(rank_counts) - 1, rank - 1, -1):
            rank_counts[k] += rank_counts[k - rank]
    twice_w_minus = sum(ranks) - twice_w_plus
    twice_stat = min(twice_w_plus, twice_w_minus)
    return {
        "n_nonzero": n,
        "n_zero": len(differences) - n,
        "w_plus": twice_w_plus / 2,
        "w_minus": twice_w_minus / 2,
        "statistic": twice_stat / 2,
        "p": min(1.0, 2 * sum(rank_counts[: twice_stat + 1]) / (1 << n)),
    }


def paired_metric(before: Sequence[float], after: Sequence[float], tasks: Sequence[Task]) -> dict:
    diffs = [b - a for a, b in zip(before, after, strict=True)]
    return {
        "n": len(diffs),
        "baseline_mean": mean(before),
        "comparison_mean": mean(after),
        "mean_delta": mean(diffs),
        "median_delta": median(diffs),
        "mean_delta_cluster_ci95": bootstrap_mean_ci(diffs, tasks),
        "wilcoxon_signed_rank_exact": wilcoxon_exact(diffs),
    }


def load_reports(
    outputs: Path, manifests: Path, *, report_keys: Sequence[str] | None = None
) -> tuple[dict, dict]:
    """Join each report to its checksum-matched manifest and validate archive counts."""
    manifest_by_sha = {}
    for path in sorted(manifests.glob("*.json")):
        data = path.read_bytes()
        manifest_by_sha[hashlib.sha256(data).hexdigest()] = (path.name, json.loads(data)["cases"])
    if report_keys is None:
        expected = {outputs / name / "pilot-report.json" for name, _ in REPORTS.values()}
        allowed_extensions = {
            outputs / name / "pilot-report.json" for name, _ in EXTENSION_REPORTS.values()
        }
        found = set(outputs.rglob("pilot-report.json"))
        missing = expected - found
        extra = found - expected - allowed_extensions
        if missing or extra:
            raise ValueError(f"Report inventory mismatch, missing={missing}, extra={extra}")
        report_keys = tuple(REPORTS)

    reports = {}
    inventory = {}
    for key in report_keys:
        name, seed = REPORTS[key]
        path = outputs / name / "pilot-report.json"
        raw = path.read_bytes()
        report = json.loads(raw)
        manifest_sha = report["manifest_sha256"]
        manifest_name, cases = manifest_by_sha[manifest_sha]
        manifest = {case["case_id"]: case for case in cases}
        if Counter(row["case_id"] for row in report["cases"]) != Counter(manifest.keys()):
            raise ValueError(f"{name}: report case IDs differ from manifest")
        arms = report["arms"]
        if len(arms) != len(set(arms)) or set(arms) != set(report["summary"]):
            raise ValueError(f"{name}: invalid arm inventory")
        episodes = {arm: [] for arm in arms}
        for row in report["cases"]:
            case = manifest[row["case_id"]]
            if row["category"] != case["category"] or set(row["arms"]) != set(arms):
                raise ValueError(f"{name}/{row['case_id']}: category or arms differ")
            fingerprints = set()
            for arm, result in row["arms"].items():
                episode = Episode(key, seed, case, arm, result)
                if episode.scored:
                    if (
                        result["arm_name"] != arm
                        or result["schema_version"] != "research-v2-result-v1"
                    ):
                        raise ValueError(f"{name}/{row['case_id']}: invalid result identity")
                    for field in ("elapsed_s", "actions"):
                        if not math.isfinite(result[field]) or result[field] < 0:
                            raise ValueError(f"{name}/{row['case_id']}: invalid {field}")
                    fingerprints.add(result["initial_external_rgb_sha256"])
                elif result != {"status": "pending"}:
                    raise ValueError(f"{name}/{row['case_id']}: unexpected unscored result")
                episodes[arm].append(episode)
            if len(fingerprints) > 1:
                raise ValueError(f"{name}/{row['case_id']}: arm initial frames differ")

        arms_meta = {}
        for arm, rows in episodes.items():
            summary = report["summary"][arm]
            scored = sum(ep.scored for ep in rows)
            successes = sum(ep.native for ep in rows)
            if (len(rows), scored, successes) != (
                summary["total_cases"],
                summary["completed"],
                summary["successes"],
            ):
                raise ValueError(f"{name}/{arm}: episode counts differ from the archived summary")
            arms_meta[arm] = {
                "slots": len(rows),
                "scored": scored,
                "successes": successes,
                "pending_case_ids": [ep.case_id for ep in rows if not ep.scored],
            }
        reports[key] = episodes
        inventory[key] = {
            "path": str(path.relative_to(outputs.parent)),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "manifest": manifest_name,
            "manifest_sha256": manifest_sha,
            "seed": seed,
            "in_main_cohort": key not in CHECKPOINTS,
            "arms": arms_meta,
        }
    return reports, inventory


def paired_episodes(baseline: Sequence[Episode], comparison: Sequence[Episode]) -> list[Pair]:
    index = {(ep.seed, ep.case_id): ep for ep in baseline}
    keys = {(ep.seed, ep.case_id) for ep in comparison}
    if len(index) != len(baseline) or len(keys) != len(comparison) or index.keys() != keys:
        raise ValueError("Paired cohorts must contain identical unique (seed, case_id) keys")
    pairs = []
    for right in comparison:
        left = index[right.seed, right.case_id]
        if (
            not left.scored
            or not right.scored
            or left.task != right.task
            or left.category != right.category
            or left.case["initial_index"] != right.case["initial_index"]
            or left.result["initial_external_rgb_sha256"]
            != right.result["initial_external_rgb_sha256"]
        ):
            raise ValueError(f"Invalid paired episode {left.identity()} / {right.identity()}")
        pairs.append((left, right))
    return pairs


def analyze_pairs(pairs: Sequence[Pair], expected_n: int) -> dict:
    if len(pairs) != expected_n:
        raise ValueError(f"Expected {expected_n} pairs, found {len(pairs)}")
    before, after = zip(*pairs, strict=True)
    tasks = [ep.task for ep in before]
    a, b = [ep.native for ep in before], [ep.native for ep in after]
    result = binary_pairs(a, b)
    result.update(
        {
            "task_clusters": len(cluster_groups(tasks)),
            "baseline_rate_ci95": bootstrap_mean_ci(a, tasks),
            "comparison_rate_ci95": bootstrap_mean_ci(b, tasks),
            "delta_cluster_ci95": bootstrap_mean_ci(
                [int(y) - int(x) for x, y in zip(a, b, strict=True)], tasks
            ),
            "source_pairs": [
                {"baseline": left, "comparison": right}
                for left, right in sorted({(x.report, y.report) for x, y in pairs})
            ],
            "baseline_arm": before[0].arm,
            "comparison_arm": after[0].arm,
            "metrics": {
                field: paired_metric(
                    [ep.result[field] for ep in before], [ep.result[field] for ep in after], tasks
                )
                for field in ("elapsed_s", "actions")
            },
        }
    )
    return result


def rescue_forensics(pairs: Sequence[Pair]) -> dict:
    rows = []
    for base, ep in pairs:
        res = ep.result
        triggered = res["stall_triggers"]
        fired = [s["detail"] for s in res["sessions"] if s["reason"] == "handoff"]
        if len(fired) != res["rescues_used"] or any(
            not any(all(event.get(k) == v for k, v in t.items()) for t in triggered)
            for event in fired
        ):
            raise ValueError(f"Rescue handoff mismatch at {ep.identity()}")
        if any(t["stall_reason"] not in TRIGGERS for t in triggered):
            raise ValueError(f"Unexpected stall trigger at {ep.identity()}")
        rows.append(
            {
                **ep.identity(),
                "native_success": ep.native,
                "baseline_native_success": base.native,
                "fired": fired,
                "detected": triggered,
            }
        )
    rescued = [row for row in rows if row["fired"]]

    def conversions(group: Sequence[dict]) -> dict:
        n = len(group)
        successes = sum(row["native_success"] for row in group)
        return {
            "rescued_episodes": n,
            "native_successes": successes,
            "conversion_rate": successes / n if n else None,
            "baseline_failures_converted": sum(
                row["native_success"] and not row["baseline_native_success"] for row in group
            ),
        }

    def action_distribution(events: Sequence[dict]) -> dict:
        return {
            field: {
                "histogram": dict(sorted(Counter(e[field] for e in events).items())),
                "percentiles": percentile_summary([e[field] for e in events]),
            }
            for field in ("global_actions", "session_actions")
        }

    all_fired = [event for row in rescued for event in row["fired"]]
    all_detected = [event for row in rows for event in row["detected"]]
    return {
        "n": len(rows),
        **conversions(rescued),
        "total_detections": len(all_detected),
        "total_rescues_fired": len(all_fired),
        "first_detected_trigger_counts": {
            key: sum(row["detected"][0]["stall_reason"] == key for row in rows if row["detected"])
            for key in TRIGGERS
        },
        "by_first_rescue_trigger": {
            key: {
                **conversions([row for row in rescued if row["fired"][0]["stall_reason"] == key]),
                "all_detections": sum(event["stall_reason"] == key for event in all_detected),
                "all_rescues_fired": sum(e["stall_reason"] == key for e in all_fired),
            }
            for key in TRIGGERS
        },
        "by_category": {
            key: {
                "episodes": sum(row["category"] == key for row in rows),
                **conversions([row for row in rescued if row["category"] == key]),
            }
            for key in sorted({row["category"] for row in rows})
        },
        "first_rescue_action_index": action_distribution([row["fired"][0] for row in rescued]),
        "all_rescue_action_indices": action_distribution(all_fired),
        "action_indices_by_trigger": {
            key: action_distribution([event for event in all_fired if event["stall_reason"] == key])
            for key in TRIGGERS
        },
        "episodes_with_detections": [row for row in rows if row["detected"]],
    }


def oracle_audit(episodes: Sequence[Episode]) -> dict:
    ambiguous = [ep for ep in episodes if ep.category == "ambiguous"]
    case_order = "amb-libero10-05"
    evidence = []
    for ep in ambiguous:
        if ep.case_id != case_order:
            continue
        res = ep.result
        oracle = res["oracle_summary"]
        # The result records preparation routing, emitted questions, and oracle calls.
        if (
            res["route"]["route"] != "upper_prepare"
            or oracle["required_slots"] != ["caddy_compartment"]
            or oracle["all_required_resolved"]
            or any((oracle["turns"], oracle["history"], res["dialogue"], oracle["revealed_slots"]))
            or res["clarification_turns"]
            or res["preparation_fallbacks"]
            or res["grounded_instruction"] != res["original_goal"].lower().rstrip(".")
        ):
            raise ValueError(f"Unexpected oracle trace at {ep.identity()}")
        evidence.append(
            {
                **ep.identity(),
                "native_success": ep.native,
                **{
                    key: res[key]
                    for key in (
                        "original_goal",
                        "grounded_instruction",
                        "route",
                        "dialogue",
                        "question",
                        "clarification_turns",
                        "preparation_fallbacks",
                        "oracle_summary",
                        "reason",
                    )
                },
                "oracle_expected_answer": ep.case["minimal_missing_slots"]["caddy_compartment"][
                    "answer"
                ],
            }
        )
    if {row["seed"] for row in evidence} != {1234, 2027}:
        raise ValueError(f"Expected two seed traces for {case_order}")
    return {
        "ambiguous_n": len(ambiguous),
        "resolved_episodes": sum(
            ep.result["oracle_summary"]["all_required_resolved"] for ep in ambiguous
        ),
        "over_clarification_episodes": sum(
            ep.result["oracle_summary"]["over_clarification"] for ep in episodes
        ),
        "finding": (
            "Both routes selected upper_prepare for an underspecified reference. Preparation "
            "produced an instruction that retained 'a compartment' without a clarification. "
            "The SlotOracle received zero turns and could never reveal caddy_compartment. "
            "Both executions ended at the wall-time budget. The archived trace establishes "
            "the missing question but contains no evidence of the upper model's internal rationale."
        ),
        "episodes": evidence,
    }


def release_forensics(groups: dict[str, list[Episode]]) -> dict:
    audits = {}
    protocol = set()
    protocol_fields = ("schema_version", "hold_seconds", "substeps", "timestep_s", "kp", "kd")

    def decompose(rows: Sequence[Episode]) -> dict:
        positives = [ep for ep in rows if ep.native]
        records = [audits[ep.report, ep.arm, ep.case_id] for ep in positives]
        scored = [ep for ep in rows if ep.scored]
        failed = [a for a in records if not a["strict_release_pass"]]
        contact_before = [a["contact_before"] for a in records]
        contact_after = [a["contact_after"] for a in records]
        return {
            "scheduled": len(rows),
            "scored": len(scored),
            "native_positives": len(records),
            "strict_passes": len(records) - len(failed),
            "strict_pass_rate_among_native_positives": (len(records) - len(failed)) / len(records),
            "openness_before_percentiles": percentile_summary(
                [a["openness_before"] for a in records]
            ),
            "openness_after_percentiles": percentile_summary(
                [a["openness_after"] for a in records]
            ),
            "contact_before_histogram": dict(sorted(Counter(contact_before).items())),
            "contact_after_histogram": dict(sorted(Counter(contact_after).items())),
            "predicate_before_after": dict(
                sorted(
                    Counter(
                        f"{str(a['predicate_before']).lower()}_to_{str(a['predicate_after']).lower()}"
                        for a in records
                    ).items()
                )
            ),
            "closed_before": sum(a["openness_before"] < 0.95 for a in records),
            "in_contact_before": sum(a["contact_before"] > 0 for a in records),
            "closed_and_in_contact_before": sum(
                a["openness_before"] < 0.95 and a["contact_before"] > 0 for a in records
            ),
            "failure_reasons": dict(
                sorted(Counter(reason for a in failed for reason in a["failure_reasons"]).items())
            ),
            "failure_combinations": [
                {"reasons": list(reasons), "episodes": n}
                for reasons, n in Counter(
                    tuple(sorted(a["failure_reasons"])) for a in failed
                ).most_common()
            ],
            "native_vs_strict": binary_pairs(
                [ep.native for ep in rows], [ep.strict for ep in rows]
            ),
            "native_vs_strict_scored_only": binary_pairs(
                [ep.native for ep in scored],
                [ep.strict for ep in scored],
            ),
        }

    all_rows = [ep for rows in groups.values() for ep in rows]
    task_failures = defaultdict(list)
    failing_episodes = []
    predicate_before_false = []
    for ep in all_rows:
        if not ep.native:
            continue
        a = ep.result["release_audit"]
        if (
            a["status"] != "audited"
            or a["hold_seconds"] != 1.5
            or type(a["predicate_before"]) is not bool
            or type(a["predicate_after"]) is not bool
            or type(a["strict_release_pass"]) is not bool
            or a["strict_release_pass"] != (not a["failure_reasons"])
        ):
            raise ValueError(f"Invalid positive release audit at {ep.identity()}")
        audits[ep.report, ep.arm, ep.case_id] = a
        protocol.add(tuple(a[key] for key in protocol_fields))
        if not a["predicate_before"]:
            predicate_before_false.append({**ep.identity(), "audit": a})
        if not ep.strict:
            task_failures[ep.task].append(ep.case_id)
            failing_episodes.append({**ep.identity(), "audit": a})
    if len(audits) != 171 or len(protocol) != 1:
        raise ValueError(
            f"Expected 171 audits on one protocol, found {len(audits)} / {len(protocol)}"
        )

    task_positives = Counter(ep.task for ep in all_rows if ep.native)
    arm_contrasts = {}
    for base, comp in (
        ("p1_arm0", "p1_arm2b"),
        ("p2_legacy", "p2_prefix_stable"),
        ("p2_legacy", "p2_stage_c"),
        ("p2_prefix_stable", "p2_stage_c"),
    ):
        before, after = groups[base], groups[comp]
        if [(ep.seed, ep.case_id) for ep in before] != [(ep.seed, ep.case_id) for ep in after]:
            raise ValueError(f"Unmatched release contrast {base} / {comp}")
        arm_contrasts[f"{comp}_over_{base}"] = {
            endpoint: binary_pairs(
                [getattr(ep, endpoint) for ep in before],
                [getattr(ep, endpoint) for ep in after],
            )
            for endpoint in ("native", "strict")
        }
    return {
        "scope": "The 171 positives come from original P1 and P2.",
        "protocol": dict(zip(protocol_fields, next(iter(protocol)), strict=True)),
        "overall": decompose(all_rows),
        "groups": {key: decompose(rows) for key, rows in groups.items()},
        "arm_contrasts_by_endpoint": arm_contrasts,
        "failing_tasks": [
            {
                "suite": task[0],
                "task_id": task[1],
                "strict_failures": len(ids),
                "native_positives": task_positives[task],
                "case_id_counts": dict(sorted(Counter(ids).items())),
            }
            for task, ids in sorted(task_failures.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ],
        "failing_episodes": failing_episodes,
        "native_positive_with_predicate_before_false": predicate_before_false,
    }


def rate(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def context_metrics(episodes: Sequence[Episode]) -> dict:
    scored = [ep for ep in episodes if ep.scored]
    raw = [ep.result for ep in scored]
    usage = [r["lower_usage"] for r in raw]
    calls = sum(r["lower_chat_calls"] for r in raw)
    latency = math.fsum(r["lower_chat_s"] for r in raw)
    usage_calls = sum(u["usage_calls"] for u in usage)
    tokens = sum(u["prompt_tokens_total"] for u in usage)
    cached = sum(u["cached_tokens_total"] for u in usage)
    return {
        "scheduled": len(episodes),
        "scored": len(scored),
        "pending": len(episodes) - len(scored),
        "native_successes": sum(ep.native for ep in episodes),
        "strict_passes": sum(ep.strict for ep in episodes),
        "lower_chat_calls": calls,
        "usage_calls": usage_calls,
        "lower_chat_s": latency,
        "s_per_call": rate(latency, calls),
        "prompt_tokens_total": tokens,
        "mean_prompt_tokens_per_call": rate(tokens, usage_calls),
        "cached_tokens_total": cached,
        "kv_hit_rate": rate(cached, tokens),
        "uncached_prompt_tokens_per_call": rate(tokens - cached, usage_calls),
        "peak_prompt_tokens": max((u["max_prompt_tokens"] for u in usage), default=None),
        "mean_actions": mean(r["actions"] for r in raw) if raw else None,
        "mean_elapsed_s": mean(r["elapsed_s"] for r in raw) if raw else None,
    }


def context_forensics(arms: dict[str, list[Episode]]) -> dict:
    rows = {key: {ep.case_id: ep for ep in arms[arm]} for key, arm in CONTEXT_ARMS.items()}
    keys = list(rows)
    contrasts = [(keys[0], keys[1]), (keys[0], keys[2]), (keys[1], keys[2])]
    ratio_measures = (
        "s_per_call",
        "mean_prompt_tokens_per_call",
        "prompt_tokens_total",
        "uncached_prompt_tokens_per_call",
        "peak_prompt_tokens",
        "mean_elapsed_s",
        "mean_actions",
        "lower_chat_calls",
    )
    per_case = []
    all_solved = []
    for case_id, first in rows["legacy"].items():
        episodes = {key: data[case_id] for key, data in rows.items()}
        metrics = {key: context_metrics([ep]) for key, ep in episodes.items()}
        ratios = {}
        for base, comp in contrasts:
            if episodes[base].scored and episodes[comp].scored:
                ratios[f"{comp}_over_{base}"] = {
                    metric: rate(metrics[comp][metric], metrics[base][metric])
                    if metrics[comp][metric] is not None and metrics[base][metric] is not None
                    else None
                    for metric in ratio_measures
                }
        if all(ep.native for ep in episodes.values()):
            all_solved.append(case_id)
        per_case.append(
            {
                **{k: first.identity()[k] for k in ("case_id", "category", "suite", "task_id")},
                "arms": metrics,
                "ratios": ratios,
            }
        )

    if len(all_solved) != 10:
        raise ValueError(f"Expected 10 all-three-solved P2 cases, found {len(all_solved)}")

    tests = {}
    for base, comp in contrasts:
        name = f"{comp}_over_{base}"
        paired = [row for row in per_case if name in row["ratios"]]
        tasks = [(row["suite"], row["task_id"]) for row in paired]
        tests[name] = {"n": len(paired), "task_clusters": len(cluster_groups(tasks)), "metrics": {}}
        for metric in ("s_per_call", "mean_prompt_tokens_per_call", "prompt_tokens_total"):
            complete = [
                row
                for row in paired
                if all(row["arms"][key][metric] is not None for key in (base, comp))
            ]
            tests[name]["metrics"][metric] = {
                **paired_metric(
                    [row["arms"][base][metric] for row in complete],
                    [row["arms"][comp][metric] for row in complete],
                    [(row["suite"], row["task_id"]) for row in complete],
                ),
                "median_case_ratio": median(
                    row["ratios"][name][metric]
                    for row in complete
                    if row["ratios"][name][metric] is not None
                ),
            }

    return {
        "n": len(per_case),
        "per_case": per_case,
        "aggregate": {key: context_metrics(list(data.values())) for key, data in rows.items()},
        "pairwise": tests,
        "all_three_solved": {
            "n": len(all_solved),
            "case_ids": all_solved,
            "aggregate": {
                key: context_metrics([data[case_id] for case_id in all_solved])
                for key, data in rows.items()
            },
        },
    }


def build_report(outputs: Path = OUTPUT, manifests: Path = MANIFESTS) -> dict:
    reports, sources = load_reports(outputs, manifests)

    def two_seeds(prefix: str, arm: str) -> list[Episode]:
        return reports[f"{prefix}_1234"][arm] + reports[f"{prefix}_2027"][arm]

    pilot = paired_episodes(two_seeds("pilot", ARM0), two_seeds("pilot", ARM2B))
    p1 = paired_episodes(two_seeds("p1", ARM0), two_seeds("p1", ARM2B))
    rewrite = paired_episodes(two_seeds("rewrite", ARM0), two_seeds("rewrite", ARM2B))
    non_rewrite = [pair for pair in p1 if pair[0].category not in REWRITE_CATEGORIES]
    old_rewrite = [pair for pair in p1 if pair[0].category in REWRITE_CATEGORIES]
    before_after = paired_episodes([b for _, b in old_rewrite], [b for _, b in rewrite])
    refreshed_controls = paired_episodes([a for a, _ in old_rewrite], [a for a, _ in rewrite])

    group_specs = {
        "pilot20_pooled": (pilot, 40),
        "p1_non_rewrite_core": (non_rewrite, 76),
        "p1_ambiguous": ([pair for pair in p1 if pair[0].category == "ambiguous"], 24),
        "p1_original_full": (p1, 96),
        "p1_two_phase_composite": (non_rewrite + rewrite, 96),
        "p1_rewrite_before_vs_after": (before_after, 20),
    }
    p2 = reports["p2"]
    physical_groups = {
        "p1_arm0": two_seeds("p1", ARM0),
        "p1_arm2b": two_seeds("p1", ARM2B),
        **{f"p2_{key}": p2[arm] for key, arm in CONTEXT_ARMS.items()},
    }
    main = [
        arm
        for source in sources.values()
        if source["in_main_cohort"]
        for arm in source["arms"].values()
    ]
    archive = [arm for source in sources.values() for arm in source["arms"].values()]
    main_counts = {field: sum(arm[field] for arm in main) for field in ("slots", "scored")}
    archive_counts = {field: sum(arm[field] for arm in archive) for field in ("slots", "scored")}
    if main_counts["slots"] != 472:
        raise ValueError(f"Expected 472 main-cohort slots, found {main_counts['slots']}")

    vlms = {
        "qwen4-max": "pilot_1234",
        "minimax-m4": "vlm_minimax",
        "kimi-k3.1-pro": "vlm_kimi",
        "deepseek-v4.1-flash": "vlm_deepseek",
    }
    cross_vlm = {}
    for model, report in vlms.items():
        pairs = paired_episodes(reports["pilot_1234"][ARM0], reports[report][ARM2B])
        right = [ep for _, ep in pairs]
        ambiguous = [ep for ep in right if ep.category == "ambiguous"]
        cross_vlm[model] = {
            "source": report,
            **binary_pairs([ep.native for ep, _ in pairs], [ep.native for ep in right]),
            "ambiguous_cases": len(ambiguous),
            "ambiguous_resolved": sum(
                ep.result["oracle_summary"]["all_required_resolved"] for ep in ambiguous
            ),
            "upper_calls": sum(ep.result["upper_calls"] for ep in right),
            "mean_elapsed_s": mean(ep.result["elapsed_s"] for ep in right),
        }

    return {
        "schema_version": 1,
        "archive": {
            "report_count": len(sources),
            "main_cohort": main_counts,
            "all_reports": archive_counts,
            "sources": sources,
        },
        "methods": {
            "pairing": "(seed, case_id) with matching task, initial index, and initial RGB SHA-256",
            "mcnemar": (
                "Exact two-sided conditional binomial test, nominal at the episode-pair level."
            ),
            "wilcoxon": (
                "Exact two-sided signed-rank test by sign enumeration via rank sums, "
                "with zero differences dropped and midranks for ties. Nominal at the pair level."
            ),
            "bootstrap": {
                "cluster_key": ["suite", "task_id"],
                "seed": SEED,
                "resamples": RESAMPLES,
                "confidence_level": 0.95,
                "interval": "Linear percentile interval with whole task clusters resampled. "
                "Each sampled episode has equal weight, including both seeds.",
            },
            "multiple_comparisons": "Tests are nominal and the P1 cohorts overlap.",
            "release_missing": (
                "Pending P2 runs count as failures for both endpoints in the scheduled-slot "
                "comparison. The scored-only comparison removes pending slots."
            ),
            "p2_metrics": (
                "Scored cases with a defined metric enter each paired test. Aggregate s/call "
                "weights by lower chat calls, tokens/call by usage calls, and KV hit rate "
                "by prompt tokens. Ratios are comparison divided by baseline."
            ),
        },
        "success_comparisons": {
            label: analyze_pairs(rows, n) for label, (rows, n) in group_specs.items()
        },
        "rewrite_followup": {
            "arm0_repeat": binary_pairs(
                [a.native for a, _ in refreshed_controls], [b.native for _, b in refreshed_controls]
            ),
            "arm0_outcome_changes": [
                {**a.identity(), "before": a.native, "after": b.native}
                for a, b in refreshed_controls
                if a.native != b.native
            ],
            "upper_calls_before": sum(a.result["upper_calls"] for a, _ in before_after),
            "upper_calls_after": sum(b.result["upper_calls"] for _, b in before_after),
        },
        "cross_upper_vlm": cross_vlm,
        "p1_rescue": rescue_forensics(p1),
        "p1_oracle": oracle_audit(two_seeds("p1", ARM2B)),
        "physical_release": release_forensics(physical_groups),
        "p2_context": context_forensics(p2),
    }


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ]


def render_markdown(report: dict) -> str:
    archive = report["archive"]
    main = archive["main_cohort"]
    whole = archive["all_reports"]
    comparisons = report["success_comparisons"]
    labels = dict(
        zip(
            comparisons,
            (
                "Pilot-20 pooled",
                "P1 non-rewrite core",
                "P1 ambiguous only",
                "P1 original full",
                "P1 two-phase composite",
                "P1 rewrite subset before vs. after",
            ),
            strict=True,
        )
    )
    units = {"elapsed_s": "Wall time (s)", "actions": "Actions"}
    lines = [
        "# ACL 2027 rollout forensics",
        "",
        f"The {archive['report_count']} archived reports contain {whole['scored']} scored "
        f"results across {whole['slots']} slots. The main cohort covers {main['slots']} slots "
        f"with {main['scored']} scores. Two legacy checkpoint reports are supplementary. "
        "The Qwen cross-VLM comparison reuses the seed-1234 Pilot-20 Arm 2b results.",
        "",
        f"[JSON with per-case evidence, input checksums, and full precision]({STEM}.json)",
        "",
        "## Paired success and execution cost",
        "",
        "The first five contrasts compare Arm 0 with Arm 2b. The rewrite contrast compares "
        "Arm 2b before and after the joint routing and heartbeat change. The composite uses "
        "freshly paired Arm 0 and Arm 2b results for the 20 rewrite cases. Each contrast matches "
        "case and seed, task, initialization index, and initial RGB fingerprint.",
        "",
        f"Intervals are 95% percentile intervals from {RESAMPLES:,} bootstrap draws of whole "
        f"(suite, task ID) clusters with seed {SEED}. Each draw retains both seeds and all case "
        "variants for each sampled task. Estimates weight individual episodes equally. Exact "
        "McNemar and Wilcoxon p-values are nominal at the episode-pair level and assume "
        "independent pair signs. The P1 contrasts overlap.",
        "",
    ]
    lines += markdown_table(
        ("Comparison", "Pairs", "Tasks", "Baseline", "Comparison", "+ / −", "Δ pp [95% CI]", "p"),
        [
            (
                labels[key],
                row["n"],
                row["task_clusters"],
                row["baseline_successes"],
                row["comparison_successes"],
                f"{row['gains']} / {row['losses']}",
                f"{row['delta'] * 100:+.2f} "
                f"[{row['delta_cluster_ci95'][0] * 100:+.2f}, "
                f"{row['delta_cluster_ci95'][1] * 100:+.2f}]",
                f"{row['mcnemar_exact_p']:.6g}",
            )
            for key, row in comparisons.items()
        ],
    )
    rewrite = report["rewrite_followup"]
    repeat = rewrite["arm0_repeat"]
    lines += [
        "",
        f"Fresh Arm 0 repeat scores agreed on {repeat['both_succeed'] + repeat['both_fail']}/"
        f"{repeat['n']} pairs ({repeat['baseline_successes']}/{repeat['n']} successes in each "
        f"phase). Arm 2b upper calls fell from {rewrite['upper_calls_before']} to "
        f"{rewrite['upper_calls_after']} across the rewrite subset. The before/after delta "
        "combines the routing change, heartbeat change, and serving-session variation.",
        "",
        "Wall time and action means use all paired episodes in each comparison. Signed-rank "
        "tests drop zero differences and use the exact sign distribution with midranks.",
        "",
    ]
    lines += markdown_table(
        ("Comparison", "Measure", "Baseline mean", "Comparison mean", "Mean Δ [95% CI]", "p"),
        [
            (
                labels[key],
                units[field],
                f"{metric['baseline_mean']:.2f}",
                f"{metric['comparison_mean']:.2f}",
                ci_cell(metric),
                f"{metric['wilcoxon_signed_rank_exact']['p']:.6g}",
            )
            for key, row in comparisons.items()
            for field, metric in row["metrics"].items()
        ],
    )

    rescue = report["p1_rescue"]
    lines += [
        "",
        "## P1 Arm 2b rescues",
        "",
        f"{rescue['rescued_episodes']}/{rescue['n']} episodes had a rescue handoff. "
        f"{rescue['native_successes']}/{rescue['rescued_episodes']} of those ended in native "
        f"success, including {rescue['baseline_failures_converted']} matched Arm 0 failures. "
        f"There were {rescue['total_detections']} stall detections and "
        f"{rescue['total_rescues_fired']} rescue handoffs. Conversion below means observed "
        "native success after any handoff.",
        "",
    ]
    lines += markdown_table(
        ("First trigger", "First detected", "Successes / rescued", "Rate", "Handoffs, all"),
        [
            (
                f"`{key}`",
                rescue["first_detected_trigger_counts"][key],
                f"{row['native_successes']} / {row['rescued_episodes']}",
                percent_cell(row["conversion_rate"]),
                row["all_rescues_fired"],
            )
            for key, row in rescue["by_first_rescue_trigger"].items()
        ],
    )
    lines += [""] + markdown_table(
        ("Category", "Episodes", "Successes / rescued", "Rate"),
        [
            (
                f"`{key}`",
                row["episodes"],
                f"{row['native_successes']} / {row['rescued_episodes']}",
                percent_cell(row["conversion_rate"]),
            )
            for key, row in rescue["by_category"].items()
        ],
    )
    lines += [
        "",
        "Action index × count for fired handoffs",
        "",
        "- First handoff (global) "
        + histogram_cell(rescue["first_rescue_action_index"]["global_actions"]["histogram"]),
        "- All handoffs (global) "
        + histogram_cell(rescue["all_rescue_action_indices"]["global_actions"]["histogram"]),
        "- All handoffs (within session) "
        + histogram_cell(rescue["all_rescue_action_indices"]["session_actions"]["histogram"]),
    ]

    oracle = report["p1_oracle"]
    lines += [
        "",
        "## Unresolved caddy compartment",
        "",
        f"Arm 2b resolved all required slots in {oracle['resolved_episodes']}/"
        f"{oracle['ambiguous_n']} ambiguous episodes and recorded "
        f"{oracle['over_clarification_episodes']} over-clarifications. {oracle['finding']}",
        "",
    ]
    lines += markdown_table(
        ("Case", "Seed", "Route", "Dialogue / oracle turns", "Grounded instruction", "Termination"),
        [
            (
                f"`{ep['case_id']}`",
                ep["seed"],
                f"`{ep['route']['route']}` (`{', '.join(ep['route']['reasons'])}`)",
                f"`{ep['dialogue']}` / {ep['oracle_summary']['turns']}",
                f"“{ep['grounded_instruction']}”",
                f"`{ep['reason']}`",
            )
            for ep in oracle["episodes"]
        ],
    )
    lines += [
        "",
        f"The manifest's oracle answer was “{oracle['episodes'][0]['oracle_expected_answer']}”",
    ]

    release = report["physical_release"]
    overall = release["overall"]
    protocol = release["protocol"]
    scheduled = overall["native_vs_strict"]
    scored = overall["native_vs_strict_scored_only"]
    lines += [
        "",
        "## Physical release audit",
        "",
        f"The {protocol['hold_seconds']} s audit used {protocol['substeps']} MuJoCo substeps "
        f"with PD gains {protocol['kp']:g}/{protocol['kd']:g}. {release['scope']} "
        f"{overall['strict_passes']}/{overall['native_positives']} native positives passed. "
        f"At termination {overall['closed_before']} had openness below 0.95, "
        f"{overall['in_contact_before']} had contact, and "
        f"{overall['closed_and_in_contact_before']} met both conditions.",
        "",
        f"Native vs. strict yielded +{scheduled['gains']}/−{scheduled['losses']} across "
        f"{scheduled['n']} scheduled slots (exact McNemar p = {scheduled['mcnemar_exact_p']:.6g}). "
        f"The same discordances occurred across {scored['n']} scored slots. Strict success "
        "requires native success, so discordance measures attrition under the stricter endpoint. "
        f"{len(release['native_positive_with_predicate_before_false'])} native-positive rows "
        "recorded a false audit-start predicate followed by a true post-release predicate.",
        "",
    ]
    groups = {"overall": overall, **release["groups"]}
    lines += markdown_table(
        (
            "Cohort",
            "Native / slots",
            "Strict / slots",
            "Native vs. strict p",
            "Openness p5 / p50 / p95 before",
            "Openness p5 / p50 / p95 after",
        ),
        [
            (
                f"`{key}`",
                f"{row['native_positives']} / {row['scheduled']}",
                f"{row['strict_passes']} / {row['scheduled']}",
                f"{row['native_vs_strict']['mcnemar_exact_p']:.6g}",
                *(
                    " / ".join(
                        f"{row[f'openness_{stage}_percentiles'][p]:.4f}"
                        for p in ("p5", "p50", "p95")
                    )
                    for stage in ("before", "after")
                ),
            )
            for key, row in groups.items()
        ],
    )
    lines += ["", "Paired arm comparisons on scheduled slots, by endpoint", ""]
    lines += markdown_table(
        ("Comparison", "Native + / −", "McNemar p", "Strict + / −", "McNemar p"),
        [
            (
                f"`{key}`",
                *(
                    cell
                    for endpoint in ("native", "strict")
                    for cell in (
                        f"{rows[endpoint]['gains']} / {rows[endpoint]['losses']}",
                        f"{rows[endpoint]['mcnemar_exact_p']:.6g}",
                    )
                ),
            )
            for key, rows in release["arm_contrasts_by_endpoint"].items()
        ],
    )
    lines += ["", "Contact count × frequency", ""] + markdown_table(
        ("Cohort", "Before", "After"),
        [
            (
                f"`{key}`",
                histogram_cell(row["contact_before_histogram"]),
                histogram_cell(row["contact_after_histogram"]),
            )
            for key, row in groups.items()
        ],
    )
    lines += [""] + markdown_table(
        ("Failure reason (overlaps allowed)", "Episodes"),
        [(f"`{key}`", n) for key, n in overall["failure_reasons"].items()],
    )
    drops = [
        f"`{ep['case_id']}` ({ep['report']}, `{ep['arm']}`)"
        for ep in release["failing_episodes"]
        if "native_predicate_failed_after_release" in ep["audit"]["failure_reasons"]
    ]
    lines += ["", "Predicate drops occurred in " + ", ".join(drops) + ".", ""]
    lines += markdown_table(
        ("Top failing tasks", "Failures / native positives", "Contributing cases"),
        [
            (
                f"`{row['suite']}` task {row['task_id']}",
                f"{row['strict_failures']} / {row['native_positives']}",
                ", ".join(f"`{case}` × {n}" for case, n in row["case_id_counts"].items()),
            )
            for row in release["failing_tasks"]
            if row["strict_failures"] >= 2
        ],
    )

    p2 = report["p2_context"]
    pending = archive["sources"]["p2"]["arms"][CONTEXT_ARMS["prefix_stable"]]["pending_case_ids"]
    lines += [
        "",
        "## P2 context economics",
        "",
        "The prefix-stable archive marks "
        + " and ".join(f"`{case}`" for case in pending)
        + " pending. These slots contribute to the scheduled success denominator. Latency and "
        "usage comparisons use recorded scores and available metrics. Reported aggregate "
        "s/call weights by lower-chat calls, prompt tokens/call by usage calls, and KV hit rate "
        "by prompt tokens. Paired tests give equal weight to each case.",
        "",
        "### All scheduled cases",
        "",
        *context_table(p2["aggregate"]),
        "",
        f"### All three arms solved (n = {p2['all_three_solved']['n']})",
        "",
        *context_table(p2["all_three_solved"]["aggregate"]),
        "",
        "Ratios are comparison divided by baseline. Per-case ratios, additional cost metrics, "
        "and the all-three-solved case IDs are in the JSON.",
        "",
    ]
    lines += markdown_table(
        ("Comparison", "Metric", "Pairs", "Median case ratio", "Mean Δ [95% CI]", "Wilcoxon p"),
        [
            (
                key.replace("_over_", " / "),
                metric.replace("_", " "),
                row["n"],
                f"{row['median_case_ratio']:.3f}",
                ci_cell(row),
                f"{row['wilcoxon_signed_rank_exact']['p']:.6g}",
            )
            for key, result in p2["pairwise"].items()
            for metric, row in result["metrics"].items()
        ],
    )

    lines += ["", "## Cross-upper-VLM results", ""]
    lines += markdown_table(
        ("Model", "Native successes", "Ambiguous cases resolved", "Upper calls", "Mean wall s"),
        [
            (
                model,
                f"{row['comparison_successes']} / {row['n']}",
                f"{row['ambiguous_resolved']} / {row['ambiguous_cases']}",
                row["upper_calls"],
                f"{row['mean_elapsed_s']:.1f}",
            )
            for model, row in report["cross_upper_vlm"].items()
        ],
    )
    return "\n".join(lines) + "\n"


def ci_cell(row: dict) -> str:
    lo, hi = row["mean_delta_cluster_ci95"]
    return f"{row['mean_delta']:+,.2f} [{lo:+,.2f}, {hi:+,.2f}]"


def percent_cell(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "—"


def histogram_cell(histogram: dict[int, int]) -> str:
    return ", ".join(f"{value}×{count}" for value, count in histogram.items())


def context_table(aggregate: dict[str, dict]) -> list[str]:
    return markdown_table(
        (
            "Context",
            "Scored / slots",
            "Native",
            "Strict",
            "Calls",
            "s/call",
            "Prompt/call",
            "Uncached/call",
            "Peak prompt",
            "KV hit",
            "Wall s/ep",
            "Actions/ep",
        ),
        [
            (
                key,
                f"{row['scored']} / {row['scheduled']}",
                row["native_successes"],
                row["strict_passes"],
                row["lower_chat_calls"],
                f"{row['s_per_call']:.2f}",
                f"{row['mean_prompt_tokens_per_call']:,.0f}",
                f"{row['uncached_prompt_tokens_per_call']:,.0f}",
                f"{row['peak_prompt_tokens']:,}",
                percent_cell(row["kv_hit_rate"]),
                f"{row['mean_elapsed_s']:.1f}",
                f"{row['mean_actions']:.1f}",
            )
            for key, row in aggregate.items()
        ],
    )


def main() -> None:
    report = build_report()
    serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    markdown = render_markdown(report)
    (OUTPUT / f"{STEM}.json").write_text(serialized + "\n", encoding="utf-8")
    (OUTPUT / f"{STEM}.md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
