"""Regression coverage for the multilingual LIBERO ambiguity split and preflight."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from dataclasses import replace

import pytest
from PIL import Image

from eta0.run import ChatEndpoint
from research.pragmatics import (
    DEFAULT_NEUTRAL_FALLBACK,
    SlotOracle,
    load_pragmatics_manifest,
)
from research.router import classify_route
from research.run_pilot import summarize_pilot
from scripts import preflight_multilingual_ambiguous as preflight

MANIFEST = load_pragmatics_manifest(preflight.MANIFEST_PATH)
SOURCE = load_pragmatics_manifest(preflight.SOURCE_PATH)
CASES = tuple(MANIFEST.cases.values())
PAIR_CASES = tuple(case for case in CASES if case.case_id.endswith("libero10-04"))
EXPECTED_ANSWERS = {
    "amb-zh-spatial-01": ("小烤碗旁边的黑碗。",),
    "amb-zh-spatial-06": ("饼干盒旁边的黑碗。",),
    "amb-zh-goal-00": ("中间那层抽屉。",),
    "amb-zh-libero10-06": ("白色的马克杯。",),
    "amb-zh-libero10-04": ("白色马克杯放左边的盘子。", "黄白相间的马克杯放右边的盘子。"),
    "amb-zh-libero10-05": ("收纳盒里靠后的那一格。",),
    "amb-ja-spatial-01": ("小さなココット皿の隣の黒いボウルです。",),
    "amb-ja-spatial-09": ("木製キャビネットの上にある黒いボウルです。",),
    "amb-ja-goal-00": ("真ん中の引き出しです。",),
    "amb-ja-libero10-09": ("黄色と白のマグカップです。",),
    "amb-ja-libero10-04": (
        "白いマグカップは左のお皿です。",
        "黄色と白のマグカップは右のお皿です。",
    ),
    "amb-ja-libero10-05": ("収納ボックスの奥の区画です。",),
}
QUESTIONS = {
    "source_bowl_location": (
        "Which of the black bowls do you mean?",
        "请问是哪个黑色的碗？",
        "黒いボウルのうちどれを使いますか？",
    ),
    "target_mug_identity": (
        "What color mug should I use?",
        "请问您要的是哪只杯子？",
        "どちらのカップのことですか？",
    ),
    "drawer_level": (
        "Which cabinet drawer did you want opened?",
        "请问抽屉要开哪一层？",
        "どの段の引き出しを開けますか？",
    ),
    "caddy_compartment": (
        "Where in the caddy should I put the book?",
        "书该放在收纳盒里哪一格？",
        "本はどの区画に入れればいいですか？",
    ),
    "left_plate_mug": (
        "Which plate for the white mug?",
        "白色马克杯放哪个盘？",
        "白いマグカップをどのお皿に置きますか？",
    ),
    "right_plate_mug": (
        "Which mug should go on the right plate?",
        "哪个杯子放到右边的盘子？",
        "どのマグカップを右のお皿に載せますか？",
    ),
}
UNRELATED = {
    "source_bowl_location": (
        "Which bowler dropped the ball?",
        "黑碗旁边的盘子在哪儿？",
        "黒いボウルの横にあるのはどの皿ですか？",
    ),
    "target_mug_identity": (
        "Which mugshot belongs in the photo album?",
        "要清理杯子旁边的什么东西？",
        "カップのそばにある本はどれですか？",
    ),
    "drawer_level": (
        "Which tool is already inside the drawer?",
        "抽屉里放了哪只碗？",
        "引き出しの中にあるのはどのボウルですか？",
    ),
    "caddy_compartment": (
        "Which book is already inside the compartment?",
        "收纳盒里的书是什么颜色？",
        "区画に入っているのはどの本ですか？",
    ),
    "left_plate_mug": (
        "Which plate does the white bowl go on?",
        "白色的碗要放在哪个盘子上？",
        "白いボウルはどのお皿に置きますか？",
    ),
    "right_plate_mug": (
        "Which plate does the yellow bowl next to the mug go on?",
        "黄白色盘子旁边是哪个杯子？",
        "黄色いお皿とマグカップの間に何がありますか？",
    ),
}


def test_manifest_schema_and_exact_pairing():
    payload = json.loads(preflight.MANIFEST_PATH.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "libero-pragmatics-v1"
    assert payload["version"] == 1
    assert Counter(case.category for case in CASES) == {"ambiguous_zh": 6, "ambiguous_ja": 6}
    for case in CASES:
        language, suffix = case.case_id.split("-", 2)[1:]
        assert case.category == f"ambiguous_{language}"
        parent = SOURCE.get(f"amb-{suffix}")
        control = SOURCE.get(f"ctrl-{suffix}")
        assert parent.category == "ambiguous"
        assert control.category == "unambiguous_control"
        for field in (
            "suite",
            "task_id",
            "initial_index",
            "canonical_english",
            "visible_candidates",
            "valid_targets",
            "unique_resolved_target",
        ):
            assert getattr(case, field) == getattr(parent, field), (case.case_id, field)
        assert len(set(case.valid_targets)) >= 2
        assert case.user_prompt != parent.user_prompt
        assert case.minimal_missing_slots


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.case_id)
def test_ambiguity_only_routes_every_case(case):
    assert classify_route(case.user_prompt, routing_mode="ambiguity_only")["route"] == (
        "upper_prepare"
    )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.case_id)
@pytest.mark.parametrize("language_idx", range(3), ids=("EN", "ZH", "JA"))
def test_trilingual_slot_matching_and_no_unrequested_bindings(case, language_idx):
    oracle = SlotOracle(case)
    for slot in case.minimal_missing_slots:
        assert oracle.answer_question(UNRELATED[slot][language_idx]) == DEFAULT_NEUTRAL_FALLBACK
        assert oracle.history[-1]["matched_slots"] == []
        assert oracle.history[-1]["leak_checked"] is True
    assert not oracle.revealed_slots

    for slot, answer in zip(
        case.minimal_missing_slots, EXPECTED_ANSWERS[case.case_id], strict=True
    ):
        question = QUESTIONS[slot][language_idx]
        assert oracle.answer_question(question) == answer
        assert oracle.history[-1]["matched_slots"] == [slot]
        assert oracle.history[-1]["newly_revealed_slots"] == [slot]
        assert oracle.ask(question) == answer
        assert oracle.history[-1]["newly_revealed_slots"] == []
        assert case.canonical_english not in oracle.history[-1]["answer"]
    assert oracle.summary()["all_required_resolved"] is True


@pytest.mark.parametrize("case", PAIR_CASES, ids=lambda case: case.case_id)
def test_pairing_distinguishes_overlapping_cjk_phrases_and_accepts_full_request(case):
    oracle = SlotOracle(case)
    slots = case.minimal_missing_slots
    assert oracle.ask("黄白色杯子放在哪个盘子上？") == slots["right_plate_mug"]["answer"]
    assert oracle.revealed_slots == {"right_plate_mug"}
    assert not oracle.summary()["all_required_resolved"]
    assert oracle.ask("どのマグカップをどのお皿に置きますか？") == " ".join(
        spec["answer"] for spec in slots.values()
    )
    assert oracle.history[-1]["newly_revealed_slots"] == ["left_plate_mug"]
    assert oracle.summary()["all_required_resolved"]


def test_slot_matching_normalizes_width_case_and_cjk_spacing():
    case = MANIFEST.get("amb-zh-spatial-01")
    oracle = SlotOracle(case)
    expected = "小烤碗旁边的黑碗。"
    assert oracle.ask(" ＷＨＩＣＨ　ＢＬＡＣＫ　ＢＯＷＬ do you mean？") == expected
    assert oracle.ask("请问您说的是哪只 黑碗？") == expected
    assert oracle.ask("どの黒いﾎﾞｳﾙですか？") == expected


@pytest.mark.parametrize("answer", ["Task_ID: 5", "座標は１、２です。", "akita_black_bowl_1"])
def test_multilingual_schema_and_oracle_guard_internal_metadata(answer):
    case = MANIFEST.get("amb-zh-spatial-01")
    slot_name = "source_bowl_location"
    slot = case.minimal_missing_slots[slot_name]
    with pytest.raises(ValueError, match="leaks"):
        replace(case, minimal_missing_slots={slot_name: dict(slot, answer=answer)})
    runtime_case = replace(case, minimal_missing_slots={slot_name: dict(slot)})
    runtime_case.minimal_missing_slots[slot_name]["answer"] = answer
    oracle = SlotOracle(runtime_case)
    with pytest.raises(RuntimeError, match="leak check failed"):
        oracle.answer_question("Which black bowl do you mean?")
    assert not oracle.revealed_slots


@pytest.mark.parametrize("option", [[], ["--offline"]], ids=["default", "explicit"])
def test_offline_preflight_script_smoke(option):
    result = subprocess.run(
        [sys.executable, "-m", "scripts.preflight_multilingual_ambiguous", *option],
        cwd=preflight.ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stderr == ""
    assert result.stdout.splitlines() == [
        "Schema and English source/control parity: 12/12",
        "ambiguity_only -> upper_prepare: 12/12",
        "SlotOracle EN/ZH/JA: 48 matched, 78 rejected without disclosure",
    ]


def test_preflight_rejects_source_scene_drift(tmp_path, monkeypatch):
    altered = json.loads(preflight.MANIFEST_PATH.read_text(encoding="utf-8"))
    altered["cases"][0]["valid_targets"].reverse()
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(altered), encoding="utf-8")
    monkeypatch.setattr(preflight, "MANIFEST_PATH", path)
    with pytest.raises(ValueError, match="differs.*in valid_targets"):
        preflight.offline_preflight()


def test_pilot_report_counts_resolved_chinese_and_japanese_cases(tmp_path):
    config = preflight.ROOT / "research/configs/arm1_selective_prepare.json"
    arm = json.loads(config.read_text())["arm_name"]
    for language in ("zh", "ja"):
        result = tmp_path / f"amb-{language}-spatial-01" / arm / "rollout/RESULT.json"
        result.parent.mkdir(parents=True)
        result.write_text(
            json.dumps(
                {
                    "success": True,
                    "actions": 4,
                    "elapsed_s": 10,
                    "oracle_summary": {"all_required_resolved": True},
                }
            )
        )
    report = summarize_pilot(tmp_path, preflight.MANIFEST_PATH, [config])
    assert report["summary"][arm]["ambiguous_slots_resolved"] == 2


@pytest.mark.parametrize("protocol", ["xml", "json"])
def test_live_preflight_reuses_initial_pngs_and_production_preparation(
    protocol, tmp_path, monkeypatch, capsys
):
    case = MANIFEST.get("amb-ja-spatial-01")
    for episode, initial_index in (("a-wrong-scene", 0), ("b-matched-scene", 5)):
        metadata = tmp_path / episode / "simulation" / "task.json"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(
            json.dumps(
                {
                    "suite": case.suite,
                    "task_id": case.task_id,
                    "initial_index": initial_index,
                }
            )
        )
        frames = tmp_path / episode / "rollout" / "session-01" / "observation-000"
        frames.mkdir(parents=True)
        color = "black" if initial_index == 0 else "white"
        for name in ("external.png", "wrist_raw.png"):
            Image.new("RGB", (4, 4), color=color).save(frames / name)

    frames = preflight.recorded_initial_views(tmp_path)
    pair = preflight.find_frames(case, tmp_path, frames)
    assert pair is not None and all("b-matched-scene" in str(path) for path in pair)

    question = "どの黒いボウルを取ればいいですか？"
    if protocol == "xml":
        responses = [
            "<tool_call><function=ask_clarification>"
            f"<parameter=question>{question}</parameter></function></tool_call>",
            "<tool_call><function=handoff_task>"
            f"<parameter=instruction>{case.canonical_english}</parameter></function></tool_call>",
        ]
    else:
        responses = [
            json.dumps({"question": question}, ensure_ascii=False),
            json.dumps({"instruction": case.canonical_english}),
        ]
    sent = []

    def mock_post(self, url, payload):
        assert url == "https://example.invalid/v1/chat/completions"
        assert payload["model"] == "vision-test"
        user_content = payload["messages"][1]["content"]
        user_packet = json.loads(user_content[0]["text"])
        assert user_packet["original_goal"] == case.user_prompt
        assert set(user_packet) == {"original_goal", "dialogue", "reference_frame", "camera_notice"}
        assert sum(part["type"] == "image_url" for part in user_content) == 2
        sent.append(user_packet)
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": responses[len(sent) - 1]},
                }
            ]
        }

    monkeypatch.setattr(ChatEndpoint, "post", mock_post)
    assert (
        preflight.main(
            [
                "--live-api",
                "--base-url",
                "https://example.invalid/v1",
                "--model",
                "vision-test",
                "--outputs-dir",
                str(tmp_path),
                "--case-id",
                case.case_id,
                "--protocol",
                protocol,
            ]
        )
        == 0
    )
    assert sent[0]["dialogue"] == []
    assert sent[1]["dialogue"] == [
        {
            "question": question,
            "answer": "小さなココット皿の隣の黒いボウルです。",
        }
    ]
    assert "Live upper preparation: 1/1 resolved, 0 skipped" in capsys.readouterr().out


def test_live_preflight_skips_missing_pngs_without_request(tmp_path, monkeypatch, capsys):
    def reject_post(*_args, **_kwargs):
        pytest.fail("live preflight sent a request without matched initial views")

    monkeypatch.setattr(ChatEndpoint, "post", reject_post)
    assert (
        preflight.main(
            [
                "--live-api",
                "--base-url",
                "https://example.invalid/v1",
                "--model",
                "vision-test",
                "--outputs-dir",
                str(tmp_path),
                "--case-id",
                "amb-zh-spatial-01",
            ]
        )
        == 1
    )
    assert "0/0 resolved, 1 skipped" in capsys.readouterr().out
