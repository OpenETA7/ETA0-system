import itertools
import json
import random

import pytest

from research.paper_stats import (
    bootstrap_mean_ci,
    build_report,
    cluster_groups,
    mcnemar_exact,
    render_markdown,
    wilcoxon_exact,
)


def test_task_grouping_keeps_seeds_and_case_variants_together():
    tasks = [
        ("libero_spatial", 1),
        ("libero_object", 1),
        ("libero_spatial", 1),
        ("libero_spatial", 1),
        ("libero_object", 1),
    ]
    assert cluster_groups(tasks) == {
        ("libero_object", 1): [1, 4],
        ("libero_spatial", 1): [0, 2, 3],
    }
    assert bootstrap_mean_ci([1, 100, -1, 0, -100], tasks) == [0, 0]


def test_bootstrap_is_deterministic_and_independent_of_input_order():
    rows = [(("libero_spatial", i // 3), (-1) ** i * (i + 1) / 3) for i in range(30)]

    def interval(observations):
        keys, values = zip(*observations, strict=True)
        return bootstrap_mean_ci(values, keys)

    expected = interval(rows)
    shuffled = rows.copy()
    random.Random(15).shuffle(shuffled)
    assert expected[0] < expected[1]
    assert interval(rows) == interval(shuffled) == expected
    with pytest.raises(ValueError, match="one task key"):
        bootstrap_mean_ci([1, 2], [("libero_goal", 0)])


@pytest.mark.parametrize(
    ("gains", "losses", "expected"),
    [(0, 0, 1), (1, 1, 1), (6, 0, 1 / 32), (11, 0, 1 / 1024), (11, 3, 940 / 16384)],
)
def test_mcnemar_exact(gains, losses, expected):
    assert mcnemar_exact(gains, losses) == expected
    assert mcnemar_exact(losses, gains) == expected


def test_exact_wilcoxon_with_zeroes_and_tied_ranks():
    ranks = [1.5, 1.5, 3.5, 3.5, 5]
    total = sum(ranks)
    obs = 3.5
    tails = 0
    for signs in itertools.product((0, 1), repeat=len(ranks)):
        positive = sum(rank * sign for rank, sign in zip(ranks, signs, strict=True))
        tails += min(positive, total - positive) <= obs
    assert wilcoxon_exact([1, 1, 2, -2, 3, 0]) == {
        "n_nonzero": 5,
        "n_zero": 1,
        "w_plus": 11.5,
        "w_minus": 3.5,
        "statistic": 3.5,
        "p": tails / (2 ** len(ranks)),
    }
    assert wilcoxon_exact([0, 0])["p"] == 1


@pytest.fixture(scope="module")
def report():
    # Enforce strict JSON serialization before inspecting the schema a consumer sees.
    return json.loads(json.dumps(build_report(), allow_nan=False))


def test_archive_and_paired_schema_integrity(report):
    assert report["schema_version"] == 1
    archive = report["archive"]
    assert archive["report_count"] == len(archive["sources"]) == 12
    assert archive["main_cohort"] == {"slots": 472, "scored": 470}
    assert archive["all_reports"] == {"slots": 632, "scored": 537}
    for source in archive["sources"].values():
        assert len(source["sha256"]) == len(source["manifest_sha256"]) == 64
        assert all(
            row["slots"] == row["scored"] + len(row["pending_case_ids"])
            for row in source["arms"].values()
        )

    specs = {
        "pilot20_pooled": (40, 16, 25, 33, 11, 3),
        "p1_non_rewrite_core": (76, 26, 44, 55, 11, 0),
        "p1_ambiguous": (24, 12, 8, 14, 6, 0),
        "p1_original_full": (96, 36, 62, 68, 11, 5),
        "p1_two_phase_composite": (96, 36, 62, 74, 13, 1),
        "p1_rewrite_before_vs_after": (20, 10, 13, 19, 6, 0),
    }
    assert report["success_comparisons"].keys() == specs.keys()
    fields = ("n", "task_clusters", "baseline_successes", "comparison_successes", "gains", "losses")
    for key, row in report["success_comparisons"].items():
        assert tuple(row[field] for field in fields) == specs[key]
        assert row["n"] == sum(row[f] for f in ("both_succeed", "both_fail", "gains", "losses"))
        assert len(row["delta_cluster_ci95"]) == 2
        assert row["mcnemar_exact_p"] == mcnemar_exact(row["gains"], row["losses"])
        for metric in row["metrics"].values():
            assert metric["n"] == row["n"]
            assert len(metric["mean_delta_cluster_ci95"]) == 2
            assert 0 <= metric["wilcoxon_signed_rank_exact"]["p"] <= 1


def test_rescue_oracle_release_and_context_reconcile(report):
    rescue = report["p1_rescue"]
    assert rescue["n"] == 96
    assert rescue["rescued_episodes"] == sum(rescue["first_detected_trigger_counts"].values()) == 44
    assert rescue["total_detections"] == 100
    assert rescue["total_rescues_fired"] == 78
    assert sum(rescue["all_rescue_action_indices"]["global_actions"]["histogram"].values()) == 78
    assert sum(x["native_successes"] for x in rescue["by_category"].values()) == 16

    oracle = report["p1_oracle"]
    assert oracle["resolved_episodes"] == 22
    assert {ep["seed"] for ep in oracle["episodes"]} == {1234, 2027}
    for ep in oracle["episodes"]:
        assert ep["route"]["route"] == "upper_prepare"
        assert not ep["oracle_summary"]["all_required_resolved"]
        assert ep["dialogue"] == ep["oracle_summary"]["history"] == []

    release = report["physical_release"]
    assert sum(row["native_positives"] for row in release["groups"].values()) == 171
    assert release["overall"]["strict_passes"] == 150
    assert len(release["failing_episodes"]) == 21
    assert release["overall"]["failure_reasons"]["native_predicate_failed_after_release"] == 3
    assert release["overall"]["native_vs_strict"]["mcnemar_exact_p"] == 2**-20
    assert sum(release["overall"]["contact_after_histogram"].values()) == 171
    strict_p1 = release["arm_contrasts_by_endpoint"]["p1_arm2b_over_p1_arm0"]["strict"]
    assert (strict_p1["baseline_successes"], strict_p1["comparison_successes"]) == (58, 56)

    context = report["p2_context"]
    assert context["n"] == len(context["per_case"]) == 20
    assert context["all_three_solved"]["n"] == len(context["all_three_solved"]["case_ids"]) == 10
    assert [row["n"] for row in context["pairwise"].values()] == [18, 20, 18]
    for row in context["per_case"]:
        stage_c = row["arms"]["stage_c"]["s_per_call"]
        legacy = row["arms"]["legacy"]["s_per_call"]
        assert row["ratios"]["stage_c_over_legacy"]["s_per_call"] == stage_c / legacy


def test_markdown_has_all_major_sections(report):
    md = render_markdown(report)
    for heading in (
        "Paired success",
        "Arm 2b rescues",
        "Unresolved caddy",
        "Physical release",
        "P2 context economics",
        "All three arms solved (n = 10)",
        "Cross-upper-VLM results",
    ):
        assert heading in md
