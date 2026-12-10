"""Print router confusion matrices with python -m scripts.summarize_router."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from research.router import classify_route

CORPUS_PATH = Path(__file__).resolve().parents[1] / "tests/fixtures/router_generalization.json"


def load_corpus() -> dict[str, dict[str, list[str]]]:
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def evaluate(cases: dict[str, list[str]]) -> tuple[Counter[tuple[bool, bool]], list[str]]:
    matrix = Counter()
    errors = []
    for label, prompts in cases.items():
        expected = label == "ambiguous"
        for prompt in prompts:
            route = classify_route(prompt, routing_mode="ambiguity_only")["route"]
            actual = route == "upper_prepare"
            matrix[expected, actual] += 1
            if actual != expected:
                errors.append(f"Expected {label}, got {route} for {prompt!r}")
    return matrix, errors


def precision_recall(matrix: Counter[tuple[bool, bool]]) -> tuple[float, float]:
    tp = matrix[True, True]
    return tp / ((tp + matrix[False, True]) or 1), tp / ((tp + matrix[True, False]) or 1)


def main() -> None:
    combined = Counter()
    results = {}
    for language, cases in load_corpus().items():
        matrix, _ = evaluate(cases)
        results[language] = matrix
        combined.update(matrix)
    results["Combined"] = combined
    print("Language          TP  FP  FN  TN  Precision  Recall")
    for language, matrix in results.items():
        precision, recall = precision_recall(matrix)
        print(
            f"{language:16s} {matrix[True, True]:3d} {matrix[False, True]:3d}"
            f" {matrix[True, False]:3d} {matrix[False, False]:3d}"
            f" {precision:10.1%} {recall:7.1%}"
        )


if __name__ == "__main__":
    main()
