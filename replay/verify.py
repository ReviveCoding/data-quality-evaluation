"""Replay the primary release numbers with Python's standard library."""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "dqv2" / "results"


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        yield from csv.DictReader(source)


def require(actual, expected):
    if actual != expected:
        raise ValueError(f"Observed {actual}, expected {expected}")


def classifier(split, baseline, proposed, expected):
    seen = set()
    row_count = baseline_correct = proposed_correct = 0
    for row in rows(ROOT / "replay" / f"{split}.csv"):
        seen.add(row["image_index"])
        row_count += 1
        reference = row["reference_label"]
        baseline_correct += row[baseline] == reference
        proposed_correct += row[proposed] == reference
    require(len(seen), row_count)
    require((row_count, baseline_correct, proposed_correct), expected)
    print(f"{split}: {baseline_correct} to {proposed_correct} correct out of {row_count}")


def routing():
    targets = {"10": 3.82, "100": 1.03}
    estimates = {classes: {} for classes in targets}
    for row in rows(RESULTS / "routing_primary.csv"):
        classes = row["classes"]
        if classes not in targets or (row["head"], row["hr"], row["mr"], row["lambda_harm"]) != ("joint", "0.05", "0.1", "1.0"):
            continue
        key = (row["route"], row["seed"])
        if key in estimates[classes]:
            raise ValueError(f"Duplicate routing record: {key}")
        estimates[classes][key] = 1000 * (int(row["fixed"]) - int(row["harmed"])) / int(row["eligible"])
    for classes, expected in targets.items():
        scores = estimates[classes]
        difference = mean(scores["uncertain", seed] - scores["random", seed]
                          for seed in ("17", "29", "43"))
        require(round(difference, 2), expected)
        print(f"CIFAR-{classes}N: {difference:+.2f} net corrections per 1,000")


def tool_calls():
    targets = {"context_and_execution_rule": 513, "learned_same_signals": 535}
    seen = {method: set() for method in targets}
    correct = dict.fromkeys(targets, 0)
    for row in rows(RESULTS / "tool_fixture_rows.csv"):
        method = row["method"]
        if method in targets:
            case = row["case_hash"]
            if case in seen[method]:
                raise ValueError(f"Duplicate tool case for {method}: {case}")
            seen[method].add(case)
            correct[method] += row["final_ok"] == "True"
    for method, expected in targets.items():
        require(len(seen[method]), 600)
        require(correct[method], expected)
        print(f"{method}: {correct[method]}/600 correct")


if __name__ == "__main__":
    classifier("cifar101", "original", "curated", (2000, 1238, 1384))
    classifier("cifar100", "drop", "adaptive", (9988, 4594, 4733))
    routing()
    tool_calls()
