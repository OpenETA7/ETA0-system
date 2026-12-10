"""Multilingual paraphrase evaluation and pilot routing compatibility."""

import json
from pathlib import Path

import pytest

from research.controller import classify_route
from scripts.summarize_router import evaluate, load_corpus, precision_recall

CORPUS = load_corpus()
MANIFESTS = Path(__file__).resolve().parents[1] / "research/manifests"


def test_corpus_is_balanced_and_unseen():
    prompts = [prompt for cases in CORPUS.values() for group in cases.values() for prompt in group]
    assert len(set(prompts)) == len(prompts) >= 60
    pilot_prompts = {
        case["user_prompt"]
        for name in ("pilot_libero20_v1.json", "libero_pragmatics_v2_48.json")
        for case in json.loads((MANIFESTS / name).read_text(encoding="utf-8"))["cases"]
    }
    def normalize(prompt):
        return prompt.casefold().rstrip(".。!?")

    assert {normalize(prompt) for prompt in prompts}.isdisjoint(map(normalize, pilot_prompts))
    for cases in CORPUS.values():
        assert len(cases["ambiguous"]) == len(cases["unambiguous"]) >= 10


@pytest.mark.parametrize("language", CORPUS)
def test_ambiguity_only_precision_and_recall(language):
    matrix, errors = evaluate(CORPUS[language])
    precision, recall = precision_recall(matrix)
    assert min(precision, recall) >= 0.95, "\n".join(errors)


def test_ambiguity_only_pilot_compatibility():
    manifest = json.loads((MANIFESTS / "pilot_libero20_v1.json").read_text(encoding="utf-8"))
    for case in manifest["cases"]:
        expected = "upper_prepare" if case["category"] == "ambiguous" else "direct_pass_through"
        route = classify_route(case["user_prompt"], routing_mode="ambiguity_only")
        assert route["route"] == expected, (case["case_id"], route)
