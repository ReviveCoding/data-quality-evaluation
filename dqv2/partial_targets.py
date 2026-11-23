"""Budgeted target construction and routing for the section 9.8 experiments."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from routing import Gold, acquire, decide, prepare, select
from policy import proba
from images import human

BASE = Path(__file__).resolve().parent
OUT = BASE / "results" / "partial_training"
MANIFEST = OUT / "protocol.json"
DIGEST = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
assert DIGEST == json.loads((OUT / "protocol_sha256.json").read_text())["sha256"]
PLAN = json.loads(MANIFEST.read_text())
ROUTES = ("uncertainty", "size", "value")


def atomic_json(path, obj):
    temp = path.with_name(f"{path.name}.{os.getpid()}.pending")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_npz(path, **values):
    temp = path.with_name(f"{path.name}.{os.getpid()}.pending")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temp.replace(path)


def bank(classes):
    with np.load(BASE / "cache" / f"v2_{classes}.npz") as source:
        return {k: source[k] for k in source.files}


def target_path(classes, audit, route):
    return OUT / f"targets_{classes}_{audit}_{route}.npz"


def set_masses(states):
    old, one, two, three, other = states.T
    return np.column_stack((one + two, one + two + three, old + one + two, 1 - old)).clip(0, 1)


def membership(state):
    return set_masses(np.eye(5)[state])


def model(x, y):
    if len(np.unique(y)) == 1:
        return DummyClassifier(strategy="prior").fit(x, y)
    return make_pipeline(StandardScaler(), LogisticRegression(C=PLAN["posterior_C"], max_iter=500)).fit(x, y)


def choose(raw, calibration, outcomes, classes):
    # Calibration bins and support are estimated only on paid OOF audit predictions.
    sizes = np.array([2, 3, 3, classes - 1])
    fitted = np.empty_like(raw)
    valid = np.zeros_like(raw, dtype=bool)
    for j in range(4):
        edges = [.5, .7, .85]
        calibration_bin = np.digitize(calibration[:, j], edges)
        target_bin = np.digitize(raw[:, j], edges)
        n = np.bincount(calibration_bin, minlength=4)
        hits = np.bincount(calibration_bin, weights=outcomes[:, j], minlength=4)
        prior = PLAN["pseudo_count"]
        fitted[:, j] = (hits[target_bin] + .5 + prior * raw[:, j]) / (n[target_bin] + 1 + prior)
        total = np.maximum(n, 1)
        fraction = hits / total
        z = 1.645
        lower = (fraction + z*z/(2*total) - z*np.sqrt(fraction*(1-fraction)/total + z*z/(4*total**2))) / (1+z*z/total)
        valid[:, j] = ((n[target_bin] >= PLAN["min_bin_n"]) &
                       (lower[target_bin] >= PLAN["min_bin_wilson_lower"]) &
                       (fitted[:, j] >= PLAN["probability_threshold"]))
    order = np.where(valid, sizes[None, :] - .1 * fitted, np.inf)
    choice = order.argmin(1).astype("uint8")
    chosen_prob = fitted[np.arange(len(raw)), choice]
    choice[~valid.any(1)] = 4
    chosen_prob[choice == 4] = 0.
    return choice, chosen_prob.astype("float32")


class PaidReference:
    def __init__(self, gold, audit_ids, limit):
        self.gold, self.audit, self.limit = gold, np.sort(audit_ids), limit
        self.reviewed = None

    def packet(self, ids):
        np.testing.assert_array_equal(np.sort(ids), self.audit)
        return self.gold.packet(ids)

    def reply(self, ids, y):
        assert self.reviewed is None and len(np.unique(ids)) == self.limit and np.isin(self.audit, ids).all()
        self.reviewed = np.sort(ids)
        return self.gold.reply(ids, y)


def outcome_value(choice, events, classes):
    sizes = np.array([2, 3, 3, classes-1, classes])
    good = np.column_stack((events, np.ones(len(events))))[np.arange(len(choice)), choice]
    return good * (1 - np.log(sizes[choice]) / np.log(classes)) - 2 * (1 - good)


def fit_opinions(x0, x1, state, groups, classes, seed):
    folds = list(GroupKFold(5, shuffle=True, random_state=seed + 11).split(x0, groups=groups))
    models, banks, oof_choices, oof_rates = [], [], [], []
    events = membership(state)
    for x in (x0, x1):
        raw = np.empty((len(x), 4))
        for train, valid in folds:
            assert not np.intersect1d(groups[train], groups[valid]).size
            raw[valid] = set_masses(proba(model(x[train], state[train]), x[valid], 5))
        choices = np.empty(len(x), "uint8")
        rates = np.empty(len(x), "float32")
        for train, valid in folds:
            # Nested OOF calibrators exclude outer labels even from inner-model training.
            inner = np.empty((len(train), 4))
            for fit_idx, cal_idx in GroupKFold(4, shuffle=True, random_state=seed+7).split(
                    x[train], groups=groups[train]):
                fit_rows, cal_rows = train[fit_idx], train[cal_idx]
                inner[cal_idx] = set_masses(proba(model(x[fit_rows], state[fit_rows]), x[cal_rows], 5))
            choices[valid], rates[valid] = choose(raw[valid], inner, events[train], classes)
        models.append(model(x, state))
        banks.append(raw)
        oof_choices.append(choices)
        oof_rates.append(rates)
    value = outcome_value(oof_choices[1], events, classes) - outcome_value(oof_choices[0], events, classes)
    return models, banks, events, value, oof_choices, oof_rates


def routes(data, w, baseline, first, gain, exploration_delta):
    initial = np.r_[w["a"], w["explore"]]
    pool = np.setdiff1d(w["pool"], w["explore"])
    ranked = select(pool, w["r"], len(pool))
    k = len(baseline) - len(initial)
    np.testing.assert_array_equal(np.sort(np.r_[initial, ranked[:k]]), np.sort(baseline))
    width = min(round(PLAN["routing_boundary_fraction"] * k), k, len(ranked)-k)
    cap = min(width, round(PLAN["routing_swap_fraction"] * k))
    before, after = ranked[k-width:k], ranked[k:k+width]
    margin = data["x"][:, 3]
    bins = np.digitize(margin, np.quantile(margin, [.25, .5, .75]))
    level = np.zeros(4)
    support = []
    for cell in range(4):
        measured = gain[bins[w["a"]] == cell]
        proxy = exploration_delta[bins[w["explore"]] == cell]
        support.append([int(len(measured)), int(len(proxy)), int((measured>0).sum()), int((measured<0).sum())])
        if len(measured) >= 15 and len(proxy) >= 15:
            # Signed empirical audit gain dominates. Exploration uses estimated, not hidden, correctness.
            level[cell] = (measured.sum() + 10 * proxy.mean()) / (len(measured) + 10)
    sizes = np.array([2, 3, 3, int(data["classes"])-1, int(data["classes"])])
    plans = {"uncertainty": baseline}
    for name, score in (("size", sizes[first]), ("value", level[bins])):
        drop = before[np.argsort(score[before], kind="stable")[:cap]]
        add = after[np.argsort(-score[after], kind="stable")[:cap]]
        better = score[add] > score[drop]
        plans[name] = np.r_[baseline[~np.isin(baseline, drop[better])], add[better]]
        assert len(np.unique(plans[name])) == len(baseline) and np.isin(initial, plans[name]).all()
    return plans, support


def build(classes, seed, *, diagnostic=False):
    data = bank(classes)
    data["classes"] = classes
    n = len(data["y"])
    initial = np.sort(np.random.default_rng(seed).choice(n, 250, replace=False))
    labels = human(classes)["clean_label"][data["ids"]]
    gold = Gold.single(labels, classes)
    source = PaidReference(gold, initial, round(.05*n))
    scoped = dict(data, high=np.full_like(data["high"], np.nan))
    scoped["high"][initial] = data["high"][initial]
    w = prepare(scoped, source, seed, damage=2., compute_gain=False)
    base, _ = acquire(scoped, w, "uncertain", 100)
    candidates = np.column_stack([data[k] for k in ("y","c","next1","next2")])
    # Only these 250 rows may enter fitting, calibration, or realized gain estimation.
    audit_truth = source.packet(initial).argmax(1)
    hits = candidates[initial] == audit_truth[:, None]
    state = np.where(hits.any(1), hits.argmax(1), 4)
    cheap = data["x"]
    high = data["high"]
    models, banks, events, gain, oof_choice, oof_r = fit_opinions(
        cheap[initial], np.column_stack((cheap[initial], scoped["high"][initial])), state,
        data["groups"][initial], classes, seed)
    def from_paid(which, x):
        return choose(set_masses(proba(models[which], x, 5)), banks[which], events, classes)
    first, r0 = from_paid(0, cheap)
    explore = w["explore"]
    extra_e, r1 = from_paid(1, np.column_stack((cheap[explore], high[explore])))
    if diagnostic:
        atomic_npz(OUT/f"purchased_{classes}_{seed}.npz",protocol=np.array(DIGEST),
            audit=initial,explore=explore,probability=np.array(len(explore)/(n-len(initial))),
            before=first[explore],after=extra_e,r_before=r0[explore],r_after=r1,
            audit_before=oof_choice[0],audit_after=oof_choice[1],audit_r_before=oof_r[0],
            audit_r_after=oof_r[1],audit_realized_gain=gain)
    sizes = np.array([2,3,3,classes-1,classes])
    def estimated(c, r):
        return np.where(c==4, 0., r*(1-np.log(sizes[c])/np.log(classes))-2*(1-r))
    plans, support = routes(data, w, base, first, gain, estimated(extra_e,r1)-estimated(first[explore],r0[explore]))
    old_arm = "A" if classes == 10 else "A_other_cost"
    with np.load(BASE/"results"/"structural_revision"/f"exchange_decisions_{classes}.npz") as previous:
        old = {k:previous[f"s{seed}_{old_arm}_{k}"] for k in ("act","out","used")}
    for route, selection in plans.items():
        visible = dict(data, high=np.full_like(high, np.nan))
        visible["high"][selection] = high[selection]
        ledger = PaidReference(gold, initial, w["H"])
        result = decide(visible, ledger, w, selection)
        assert np.array_equal(ledger.reviewed, np.flatnonzero(result["act"]>=2))
        if route == "uncertainty":
            for key in old: np.testing.assert_array_equal(result[key], old[key])
        choice, r = first.copy(), r0.copy()
        choice[selection], r[selection] = from_paid(1, np.column_stack((cheap[selection], visible["high"][selection])))
        auto = np.flatnonzero(result["act"]==1)
        focal = np.zeros(n, bool)
        focal[auto[np.argsort(cheap[auto,3],kind="stable")[:len(auto)//4]]] = True
        fields=dict(ids=data["ids"],out=result["out"].astype("uint8"),act=result["act"],
                    used=result["used"],focal=focal,choice=choice,r=r,audit=initial,explore=explore,
                    protocol=np.array(DIGEST))
        if diagnostic:
            with np.load(target_path(classes,seed,route)) as sealed:
                for k,value in fields.items(): np.testing.assert_array_equal(value,sealed[k])
        else:
            atomic_npz(target_path(classes,seed,route),**fields)
    return {"classes":classes,"audit":seed,"fit_audit":len(initial),"explored":len(explore),
            "strata_audit_exploration_positive_negative":support,
            "oof_chosen":np.bincount(oof_choice[0],minlength=5).tolist(),
            "oof_signed_gain":float(gain.mean()),"archive_baseline_identical":True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", nargs="+", type=int, default=PLAN["datasets"])
    parser.add_argument("--purchased-diagnostics",action="store_true")
    args=parser.parse_args()
    for classes in args.classes:
        for seed in PLAN["audits"]:
            marker=OUT/f"target_check_{classes}_{seed}.json"
            if args.purchased_diagnostics:
                build(classes,seed,diagnostic=True)
                continue
            if marker.exists() and all(target_path(classes,seed,route).exists() for route in ROUTES):
                continue
            result=build(classes,seed)
            atomic_json(marker,dict(protocol=DIGEST,**result))
            print("Verified target policies",classes,seed,flush=True)
