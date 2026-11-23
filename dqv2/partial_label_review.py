"""Evaluate label-set proposals against archived decisions. No classifier is fitted."""
from datetime import datetime
import csv
import hashlib
import json
import pickle
import platform
from pathlib import Path
import sys
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results" / "structural_revision"
sys.path.insert(0, str(BASE.parent / "audit"))
from fetch import DATA, HUMAN_SHA256

BOOT_SEED = 20261122
REPLICATES = 5000


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def coverage(slice_mask, groups, match):
    weights = slice_mask.sum(axis=1)
    original, first, second, third = match.T
    options = {
        "original": original, "first": first, "first_two": first | second,
        "first_three": first | second | third, "original_and_first": original | first,
        "original_and_first_two": original | first | second,
        "original_and_first_three": original | first | second | third,
        "all_except_original": ~original, "neither_original_nor_first": ~(original | first),
    }
    return {
        "decisions": int(weights.sum()), "unique_images": int((weights > 0).sum()),
        "unique_groups": len(np.unique(groups[weights > 0])),
        "counts": {name: int(weights[flag].sum()) for name, flag in options.items()},
    }


def paired_intervals(low, groups, match):
    """Decision-weighted set coverage and population-denominated rollback effects."""
    original = match[:, 0]
    seed_count = low.shape[1]
    columns = [low, *(low & indicator[:, None] for indicator in match.T),
               np.ones(len(groups), dtype=bool), original]
    group_index = np.unique(groups, return_inverse=True)[1]
    grouped = np.zeros((group_index.max() + 1, 5 * seed_count + 2), dtype=np.int64)
    np.add.at(grouped, group_index, np.column_stack(columns))
    patterns, frequencies = np.unique(grouped, axis=0, return_counts=True)
    rng = np.random.default_rng(BOOT_SEED)
    draws = []

    def metrics(counts, population, initially_correct):
        total, old, one, two, three = counts.T
        return np.column_stack((
            100 * (old - three) / total, 100 * (old - two) / total,
            100 * three / total, 100 * (one + two + three) / total,
            100 * (one + two + old) / total, 100 * (total - old) / total,
            1000 * (old - one) / (seed_count * population),
            -1000 * old / (seed_count * initially_correct),
        ))

    for start in range(0, REPLICATES, 100):
        size = min(100, REPLICATES - start)
        seed_draw = rng.multinomial(seed_count, np.full(seed_count, 1 / seed_count), size=size)
        group_draw = rng.multinomial(len(grouped), frequencies / len(grouped), size=size) @ patterns
        events = group_draw[:, :-2].reshape(size, 5, seed_count)
        counts = (events * seed_draw[:, None, :]).sum(axis=2)
        draws.append(metrics(counts, group_draw[:, -2], group_draw[:, -1]))

    totals = grouped.sum(axis=0)
    point = metrics(totals[:-2].reshape(1, 5, seed_count).sum(axis=2), totals[-2], totals[-1])[0]
    lower, upper = np.quantile(np.vstack(draws), [.025, .975], axis=0)
    names = ["original_minus_third_pp", "original_minus_second_pp", "third_only_pp",
             "first_three_pct", "original_and_first_two_pct", "all_except_original_pct",
             "keep_original_delta_net_per_1000", "keep_original_delta_harm_per_1000_initially_correct"]
    return {name: {"estimate": estimate, "lo": lo, "hi": hi}
            for name, estimate, lo, hi in zip(names, point, lower, upper)}


def evaluate(classes, protocol, archived_counts):
    annotation = DATA / f"CIFAR-{classes}_human.pt"
    annotation_hash = sha256(annotation)
    if annotation_hash != HUMAN_SHA256[annotation.name]:
        raise ValueError(f"Unexpected annotation digest for {annotation.name}")
    with ZipFile(annotation) as archive:
        member, = (name for name in archive.namelist() if name.endswith("/data.pkl"))
        labels = pickle.loads(archive.read(member))
    score_file = BASE / "cache" / f"v2_{classes}.npz"
    decision_file = RESULTS / f"exchange_decisions_{classes}.npz"
    with np.load(score_file) as data, np.load(decision_file) as record:
        ids, groups = data["ids"], data["groups"]
        candidates = np.column_stack([data[k] for k in ("y", "c", "next1", "next2")])
        reference = np.asarray(labels["clean_label"])[ids]
        match = candidates == reference[:, None]
        original, first = match[:, 0], match[:, 1]
        initial_key = "random_label1" if classes == 10 else "noisy_label"
        np.testing.assert_array_equal(candidates[:, 0], np.asarray(labels[initial_key])[ids])
        np.testing.assert_array_equal(ids, record["id"])
        np.testing.assert_array_equal(groups, record["group"])
        np.testing.assert_array_equal(original, record["initial_correct"])
        assert (np.diff(np.sort(candidates, axis=1), axis=1) > 0).all()
        seeds = protocol["new_seeds"]
        audits = {s: record[f"s{s}_A_act"] == 2 for s in [*protocol["old_seeds"], *seeds]}
        for s, mask in audits.items():
            np.testing.assert_array_equal(record[f"s{s}_A_out"][mask], reference[mask])
        arm = "A" if classes == 10 else "A_other_cost"
        auto = np.zeros((len(ids), len(seeds)), dtype=bool)
        low, other_audit_low = auto.copy(), auto.copy()
        per_seed = []
        scores = data["x"]
        for col, seed in enumerate(seeds):
            key = f"s{seed}_{arm}"
            action, output, bought = (record[f"{key}_{field}"] for field in ("act", "out", "used"))
            edited = action == 1
            idx = np.flatnonzero(edited)
            # The selection uses only archived actions and the cheap alternatives' score gap.
            ranked = idx[np.argsort(scores[idx, 3], kind="stable")]
            low[ranked[:len(idx) // 4], col] = True
            auto[:, col] = edited
            other_audit_low[:, col] = low[:, col] & np.logical_or.reduce(
                [mask for s, mask in audits.items() if s != seed])
            np.testing.assert_array_equal(output[idx], candidates[idx, 1])
            correct = output == reference
            row = archived_counts[classes, seed]
            assert (len(idx), np.sum(~original & correct), np.sum(original & ~correct),
                    np.sum(action >= 2), bought.sum()) == tuple(int(row[k]) for k in
                    ("automatic_edits", "fixed", "harmed", "review_queries", "model_calls"))
            lo = low[:, col]
            harmful_disagreement = edited & original & bought & (data["extra"] != candidates[:, 1])
            per_seed.append({"seed": seed, "low_decisions": int(lo.sum()),
                             "all_wrong_to_wrong": int(np.sum(edited & ~(original | first))),
                             "low_wrong_to_wrong": int(np.sum(lo & ~(original | first))),
                             "low_fixes": int(np.sum(lo & first)), "low_harms": int(np.sum(lo & original)),
                             "purchased_disagreement_harms": int(harmful_disagreement.sum())})
        weights = low.sum(axis=1)
        observed_prob = np.repeat(scores[:, 0], weights).astype(np.float64)
        result = {
            "eligible": len(ids), "originally_correct": int(original.sum()), "comparison_arm": arm,
            "sha256": {p.name: sha256(p) for p in (score_file, decision_file)},
            "annotation_sha256": annotation_hash, "per_seed": per_seed,
            "subsets": {name: coverage(mask, groups, match) for name, mask in (
                ("all_automatic", auto), ("low_quartile", low), ("remaining", auto & ~low),
                ("low_other_random_audits", other_audit_low))},
            "paired": paired_intervals(low, groups, match),
            "source_p_original_median": float(np.median(observed_prob)),
            "mean_negative_only_loss_at_source": float(-np.log1p(-observed_prob).mean()),
        }
        return result


def main():
    protocol = json.loads((RESULTS / "protocol_lock.json").read_text())
    with (RESULTS / "posthoc_policy_counts.csv").open() as f:
        counts = {(int(row["classes"]), int(row["seed"])): row for row in csv.DictReader(f)
                  if row["policy"] == "weight_2"}
    result = {"cohorts": {str(k): evaluate(k, protocol, counts) for k in (10, 100)},
              "seeds": protocol["new_seeds"], "ci_seed": BOOT_SEED, "ci_replicates": REPLICATES,
              "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
              "script_sha256": sha256(Path(__file__)),
              "as_of_et": datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds")}
    path = RESULTS / "partial_label_review.json"
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    main()
