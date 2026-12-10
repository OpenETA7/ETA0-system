from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from eta0.prefix_context import FourBlockContextSerializer
from paper.scripts.plot_stride_sensitivity import ARCHIVE, STAGE, STRIDES, analyze, stride_key
from research.config import load_research_config

CONFIGS = Path(__file__).resolve().parents[1] / "research" / "configs"


def config_path(stride: int) -> Path:
    return CONFIGS / f"p2_arm2b_stage_compact_k{stride}_1204_xml.json"


@pytest.mark.parametrize("stride", [4, 6, 10])
def test_paired_stride_config_and_rollover_boundaries(stride: int) -> None:
    reference = config_path(6)
    candidate = config_path(stride)
    arm = f"p2_arm2b_stage_compact_k{stride}"
    assert json.loads(candidate.read_text()) == {
        **json.loads(reference.read_text()),
        "arm_name": arm,
        "stage_stride": stride,
    }

    baseline = load_research_config(reference)
    config = load_research_config(candidate)
    assert asdict(replace(config, config_sha256=baseline.config_sha256)) == asdict(
        replace(baseline, arm_name=arm, stage_stride=stride)
    )

    serializer = FourBlockContextSerializer(
        task="test physical observation rollovers",
        layout=config.context_layout,
        stage_stride=config.stage_stride,
        include_init_image=config.include_init_image,
        xml_mode=config.executor_protocol == "xml_action",
    )
    messages = [{"role": "system", "content": "Frozen prefix"}]
    image = {"type": "image_url", "image_url": {"url": "unused"}}
    rollover_observations = []
    for index in range(2 * stride + 2):
        anchor = f"<observation_id>obs-{index}</observation_id>"
        messages.append({"role": "user", "content": [{"type": "text", "text": anchor}, image]})
        _, metadata = serializer.build_wire(messages)
        if metadata["rolled_over"]:
            rollover_observations.append(index)
        assert metadata["active_observations"] == index % stride + 1
        assert metadata["compacted_observations"] == (index // stride) * stride
        assert metadata["rollovers"] == index // stride

        messages.append({"role": "user", "content": [{"type": "text", "text": anchor}, image]})
        _, query_metadata = serializer.build_wire(messages)
        assert query_metadata["total_observations"] == index + 1
        assert query_metadata["rollovers"] == index // stride
        assert not query_metadata["rolled_over"]

    assert rollover_observations == [stride, 2 * stride]


@pytest.mark.skipif(not ARCHIVE.is_file(), reason="requires the local archived P2 pilot report")
def test_archived_stride_model_separates_replay_from_gpu_measurements() -> None:
    analysis = analyze(ARCHIVE, {})
    assert analysis["mode"] == "analytical_archived"
    empirical = analysis["empirical"]
    projected = analysis["model_projected"]
    assert set(empirical) == {"legacy", "6", "inf"}
    assert list(projected) == [stride_key(stride) for stride in STRIDES]
    peaks = [row["peak_prompt_tokens"] for row in projected.values()]
    assert all(a < b for a, b in zip(peaks[:-1], peaks[1:], strict=True))
    assert [row["rollovers_total"] for row in projected.values()] == [294, 142, 87, 67, 47, 36, 0]
    assert [projected[str(k)]["peak_images"] for k in (4, 6, 10)] == [14, 20, 34]
    assert all(0 <= row["kv_hit_rate"] <= 1 for row in projected.values())
    assert "strict_1_5s_release_rate" not in projected["6"]
    assert "peak_images" not in empirical["6"]

    report = json.loads(ARCHIVE.read_text())
    recorded_rollovers = {
        case["case_id"]: sum(
            session["stage_rollovers"] for session in case["arms"][STAGE]["sessions"]
        )
        for case in report["cases"]
    }
    assert {
        case_id: row["rollovers"] for case_id, row in projected["6"]["episodes"].items()
    } == recorded_rollovers
    assert empirical["6"]["peak_prompt_tokens"] == 36_303
    assert empirical["6"]["strict_1_5s_release_rate"] == pytest.approx(13 / 20)
    assert empirical["inf"]["scored"] == 18
    assert empirical["inf"]["strict_1_5s_release_rate"] == pytest.approx(12 / 20)
