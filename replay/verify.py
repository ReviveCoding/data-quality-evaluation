"""Replay the primary release numbers with Python's standard library."""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "dqv2" / "results"


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def require(actual, expected):
    if actual != expected:
        raise ValueError(f"Observed {actual}, expected {expected}")


def classifier(split, baseline, proposed, expected):
    records = rows(ROOT / "replay" / f"{split}.csv")
    require(len({row["image_index"] for row in records}), len(records))
    counts = tuple(sum(row[arm] == row["reference_label"] for row in records)
                   for arm in (baseline, proposed))
    require((len(records), *counts), expected)
    print(f"{split}: {counts[0]} to {counts[1]} correct out of {len(records)}")


def routing():
    for classes, expected in [("10", 3.82), ("100", 1.03)]:
        estimates = {}
        for row in rows(RESULTS / "routing_primary.csv"):
            if (row["classes"], row["head"], row["hr"], row["mr"], row["lambda_harm"]) != (classes, "joint", "0.05", "0.1", "1.0"):
                continue
            key = (row["route"], row["seed"])
            if key in estimates:
                raise ValueError(f"Duplicate routing record: {key}")
            estimates[key] = 1000 * (int(row["fixed"]) - int(row["harmed"])) / int(row["eligible"])
        difference = mean(estimates["uncertain", seed] - estimates["random", seed]
                          for seed in ("17", "29", "43"))
        require(round(difference, 2), expected)
        print(f"CIFAR-{classes}N: {difference:+.2f} net corrections per 1,000")


def tool_calls():
    records = rows(RESULTS / "tool_fixture_rows.csv")
    for method, expected in [("context_and_execution_rule", 513), ("learned_same_signals", 535)]:
        cases = [row for row in records if row["method"] == method]
        require((len(cases), len({r["case_hash"] for r in cases})), (600, 600))
        correct = sum(row["final_ok"] == "True" for row in cases)
        require(correct, expected)
        print(f"{method}: {correct}/600 correct")


if __name__ == "__main__":
    classifier("cifar101", "original", "curated", (2000, 1238, 1384))
    classifier("cifar100", "drop", "adaptive", (9988, 4594, 4733))
    routing()
    tool_calls()
