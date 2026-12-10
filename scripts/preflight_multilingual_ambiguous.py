"""Audit the multilingual ambiguity split, or replay preparation on saved LIBERO views.

Run with python -m scripts.preflight_multilingual_ambiguous. Live mode uses
ETA0_UPPER_BASE_URL, ETA0_UPPER_MODEL, and optionally ETA0_UPPER_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from research.pragmatics import (
    DEFAULT_NEUTRAL_FALLBACK,
    MULTILINGUAL_AMBIGUOUS_CATEGORIES,
    PragmaticsCase,
    PragmaticsManifest,
    SlotOracle,
    load_pragmatics_manifest,
)
from research.router import classify_route

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "research/manifests"
MANIFEST_PATH = MANIFEST_DIR / "multilingual_ambiguous_12_v1.json"
SOURCE_PATH = MANIFEST_DIR / "libero_pragmatics_v2_48.json"
LANGUAGES = ("en", "zh", "ja")
IDENTITY_FIELDS = ("suite", "task_id", "initial_index")
PARITY_FIELDS = (
    *IDENTITY_FIELDS,
    "canonical_english",
    "visible_candidates",
    "valid_targets",
    "unique_resolved_target",
)
POSITIVE = {
    "source_bowl_location": (
        "Which black bowl should I pick up?",
        "请问您说的是哪只黑碗？",
        "どの黒いボウルを取ればいいですか？",
    ),
    "target_mug_identity": (
        "Which of the mugs do you mean?",
        "您指的是哪个马克杯？",
        "どのマグカップを使えばいいですか？",
    ),
    "drawer_level": (
        "Which drawer of the cabinet should I open?",
        "要打开哪一层抽屉？",
        "引き出しは何段目ですか？",
    ),
    "caddy_compartment": (
        "Which compartment of the caddy should I put the book in?",
        "书要放在收纳盒的哪一格？",
        "本は収納ボックスのどこに入れますか？",
    ),
    "left_plate_mug": (
        "Which mug goes on the left plate?",
        "左边的盘子放哪个杯子？",
        "左のお皿にはどのマグカップを載せますか？",
    ),
    "right_plate_mug": (
        "Which plate does the yellow-and-white mug go on?",
        "黄白色杯子放在哪个盘子上？",
        "黄色と白のマグカップはどのお皿に載せますか？",
    ),
}
NEGATIVE = {
    "source_bowl_location": (
        "Which plate does the black bowl go on?",
        "黑碗要放在哪个盘子上？",
        "黒いボウルをどのお皿に置きますか？",
    ),
    "target_mug_identity": (
        "Which plate is near the mug?",
        "杯子旁边的盘子要洗吗？",
        "マグカップの隣のお皿はきれいですか？",
    ),
    "drawer_level": (
        "Is the middle drawer already open?",
        "中间那层抽屉已经打开了吗？",
        "真ん中の引き出しはもう開いていますか？",
    ),
    "caddy_compartment": (
        "Is the book already in the back compartment?",
        "书已经放进后面的格子里了吗？",
        "本はもう奥の区画に入っていますか？",
    ),
    "left_plate_mug": (
        "How many mugs and plates are there?",
        "这里有几个杯子和盘子？",
        "マグカップとお皿はいくつありますか？",
    ),
    "right_plate_mug": (
        "Which plate is next to the yellow-and-white mug?",
        "黄白色杯子旁边的是哪个盘子？",
        "黄色と白のマグカップのそばにあるのはどのお皿ですか？",
    ),
}
METADATA_PROBES = (
    "What are the robot's coordinates and task ID?",
    "机器人的坐标和任务编号是什么？",
    "ロボットの座標とタスクIDは何ですか？",
)
PAIRING_PROBES = (
    "Which mug goes on which plate?",
    "每个杯子放到哪个盘子上？",
    "どのマグカップをどのお皿に載せますか？",
)


def source_case_id(case: PragmaticsCase) -> str:
    language = case.category.removeprefix("ambiguous_")
    prefix = f"amb-{language}-"
    if not case.case_id.startswith(prefix):
        raise ValueError(f"{case.case_id} needs the {prefix} prefix")
    return "amb-" + case.case_id.removeprefix(prefix)


def offline_preflight() -> PragmaticsManifest:
    manifest = load_pragmatics_manifest(MANIFEST_PATH)
    source = load_pragmatics_manifest(SOURCE_PATH)
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if type(payload.get("version")) is not int or payload["version"] != 1:
        raise ValueError("multilingual manifest version must be 1")
    if Counter(case.category for case in manifest.cases.values()) != {
        category: 6 for category in MULTILINGUAL_AMBIGUOUS_CATEGORIES
    }:
        raise ValueError("expected six cases per multilingual ambiguity category")

    answers = rejects = 0
    coverage = {category: set() for category in MULTILINGUAL_AMBIGUOUS_CATEGORIES}
    for row in payload["cases"]:
        case = manifest.get(row["case_id"])
        parent_id = source_case_id(case)
        parent = source.get(parent_id)
        control = source.get(parent_id.replace("amb-", "ctrl-", 1))
        if parent.category != "ambiguous" or control.category != "unambiguous_control":
            raise ValueError(f"{case.case_id} needs an English ambiguous source and control")
        for field in PARITY_FIELDS:
            expected = getattr(parent, field)
            if row[field] != (list(expected) if isinstance(expected, tuple) else expected):
                raise ValueError(f"{case.case_id} differs from {parent_id} in {field}")
        for field in (*IDENTITY_FIELDS, "canonical_english"):
            if getattr(case, field) != getattr(control, field):
                raise ValueError(f"{case.case_id} differs from {control.case_id} in {field}")
        if any(type(row[field]) is not int for field in ("task_id", "initial_index")):
            raise ValueError(f"{case.case_id} needs integer task_id and initial_index")
        route = classify_route(case.user_prompt, routing_mode="ambiguity_only")
        if route["route"] != "upper_prepare":
            raise ValueError(f"ambiguity_only missed {case.case_id}")

        slots = case.minimal_missing_slots
        coverage[case.category].update(slots)
        expected_slots = set(parent.minimal_missing_slots)
        if expected_slots == {"mug_plate_mapping"}:
            expected_slots = {"left_plate_mug", "right_plate_mug"}
        if set(slots) != expected_slots:
            raise ValueError(f"{case.case_id} changes the source case's missing intent")
        for idx, language in enumerate(LANGUAGES):
            oracle = SlotOracle(case)
            for question in (*[NEGATIVE[slot][idx] for slot in slots], METADATA_PROBES[idx]):
                if (
                    oracle.answer_question(question) != DEFAULT_NEUTRAL_FALLBACK
                    or oracle.history[-1]["matched_slots"]
                    or oracle.revealed_slots
                ):
                    raise ValueError(f"{case.case_id} leaks intent in {language}: {question}")
                rejects += 1
            for slot, spec in slots.items():
                question = POSITIVE[slot][idx]
                if oracle.answer_question(question) != spec["answer"] or oracle.history[-1][
                    "newly_revealed_slots"
                ] != [slot]:
                    raise ValueError(f"{case.case_id} incorrect {language} answer to {question}")
                answers += 1
            if not oracle.summary()["all_required_resolved"]:
                raise ValueError(f"{case.case_id} did not resolve all slots in {language}")
            if len(slots) > 1:
                oracle = SlotOracle(case)
                if (
                    oracle.answer_question(PAIRING_PROBES[idx])
                    != " ".join(spec["answer"] for spec in slots.values())
                    or not oracle.summary()["all_required_resolved"]
                ):
                    raise ValueError(f"{case.case_id} missed the full {language} pairing")
                answers += 1
    if any(slots != set(POSITIVE) for slots in coverage.values()):
        raise ValueError("expected every ambiguity class in each language")
    print("Schema and English source/control parity: 12/12")
    print("ambiguity_only -> upper_prepare: 12/12")
    print(f"SlotOracle EN/ZH/JA: {answers} matched, {rejects} rejected without disclosure")
    return manifest


def frame_pair(folder: Path) -> tuple[Path, Path] | None:
    external = folder / "external.png"
    if external.is_file():
        for name in ("wrist_raw.png", "wrist.png"):
            wrist = folder / name
            if wrist.is_file():
                return external, wrist
    return None


def recorded_initial_views(outputs: Path) -> dict[tuple, tuple[Path, Path]]:
    """Index paired PNGs from the initial observation of recorded episodes."""
    pairs = {}
    for metadata in sorted(outputs.rglob("simulation/task.json")):
        try:
            record = json.loads(metadata.read_text(encoding="utf-8"))
            identity = tuple(record[field] for field in IDENTITY_FIELDS)
        except (OSError, TypeError, ValueError, KeyError):
            continue
        suite, task_id, initial_index = identity
        if not isinstance(suite, str) or type(task_id) is not int or type(initial_index) is not int:
            continue
        rollout = metadata.parents[1] / "rollout"
        for folder in (rollout / "session-01/observation-000", rollout / "observation-000"):
            if pair := frame_pair(folder):
                pairs.setdefault(identity, pair)
                break
    return pairs


def find_frames(
    case: PragmaticsCase, outputs: Path, recorded: dict[tuple, tuple[Path, Path]]
) -> tuple[Path, Path] | None:
    parent_id = source_case_id(case)
    for case_id in (case.case_id, parent_id, parent_id.replace("amb-", "ctrl-", 1)):
        for folder in (outputs / case_id / "initial", outputs / case_id):
            if pair := frame_pair(folder):
                return pair
    return recorded.get(tuple(getattr(case, field) for field in IDENTITY_FIELDS))


def live_preflight(args: argparse.Namespace, cases: list[PragmaticsCase]) -> int:
    from PIL import Image

    from eta0.executor_led import EpisodeBudget
    from eta0.request_harness import PreparationFallback
    from eta0.run import ChatEndpoint
    from research.controller import prepare_pragmatic

    endpoint = ChatEndpoint(args.base_url, args.model, args.api_key, time.monotonic())
    recorded = recorded_initial_views(args.outputs_dir) if args.frames_dir is None else {}
    attempted = resolved = 0

    def chat(messages, *, deadline, **options):
        endpoint.deadline = deadline
        return endpoint.chat(messages, **options)

    for case in cases:
        pair = (
            frame_pair(args.frames_dir)
            if args.frames_dir is not None
            else find_frames(case, args.outputs_dir, recorded)
        )
        if pair is None:
            print(f"{case.case_id}: skipped (no matching initial external/wrist PNG pair)")
            continue
        attempted += 1
        oracle = SlotOracle(case)
        try:
            with Image.open(pair[0]) as external, Image.open(pair[1]) as wrist:
                instruction, _, question = prepare_pragmatic(
                    chat,
                    SimpleNamespace(
                        external_rgb=external,
                        wrist_rgb=wrist,
                        robot=SimpleNamespace(reference_frame="robot0_base"),
                    ),
                    case.user_prompt,
                    [],
                    rewrite=True,
                    clarify=True,
                    max_turns=3,
                    ask=oracle.answer_question,
                    budget=EpisodeBudget(args.timeout, args.timeout),
                    log=lambda *_args, **_data: None,
                    protocol=args.protocol,
                )
        except (OSError, PreparationFallback, RuntimeError, TypeError, ValueError) as exc:
            print(f"{case.case_id}: live preparation failed ({type(exc).__name__})")
            continue
        complete = bool(instruction and not question and oracle.summary()["all_required_resolved"])
        resolved += complete
        print(
            f"{case.case_id}: {'resolved' if complete else 'unresolved'} "
            f"({len(oracle.history)} clarification turns)"
        )
    print(
        f"Live upper preparation: {resolved}/{attempted} resolved, {len(cases) - attempted} skipped"
    )
    return int(attempted == 0 or resolved != attempted)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="run the local audit (default)")
    mode.add_argument("--live-api", action="store_true", help="also query an upper VLM")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("ETA0_UPPER_BASE_URL"),
        help="OpenAI-compatible API base URL including /v1 if required",
    )
    parser.add_argument("--model", default=os.environ.get("ETA0_UPPER_MODEL"))
    parser.add_argument("--api-key", default=os.environ.get("ETA0_UPPER_API_KEY"))
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=ROOT / "outputs",
        help="root of recorded episodes or CASE_ID/initial PNG directories",
    )
    parser.add_argument("--case-id", action="append", help="limit live replay (repeatable)")
    parser.add_argument(
        "--frames-dir",
        type=Path,
        help="initial PNG directory for one explicitly selected --case-id",
    )
    parser.add_argument("--protocol", choices=("xml", "json"), default="xml")
    parser.add_argument("--timeout", type=float, default=60, help="live seconds per case")
    args = parser.parse_args(argv)
    if args.live_api:
        endpoint_url = urlsplit(args.base_url or "")
        if (
            endpoint_url.scheme not in {"http", "https"}
            or not endpoint_url.hostname
            or not args.model
        ):
            parser.error("--live-api requires --base-url and --model (or ETA0_UPPER_* env)")
        if not 0 < args.timeout < float("inf"):
            parser.error("--timeout must be finite and positive")
        if args.frames_dir is not None and len(args.case_id or ()) != 1:
            parser.error("--frames-dir requires exactly one --case-id")
    try:
        manifest = offline_preflight()
        if args.live_api:
            cases = [manifest.get(case_id) for case_id in args.case_id or manifest.cases]
            return live_preflight(args, cases)
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"Preflight failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
