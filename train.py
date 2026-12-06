#!/usr/bin/env python3
"""Training + LOKO validation for Undervisited Radar.

Reads the kit's reference snapshots internally (files are never printed;
only aggregate metrics are). Modes:
  python3 train.py loko   -> leave-one-kind-out validation, prints points
  python3 train.py final  -> train on all 12 snapshots, write weights.json
  python3 train.py        -> loko, then final (writes weights.json)
"""
import bisect
import glob
import json
import math
import os
import sys

import main as M

KIT = os.path.expanduser(
    "~/workspace/makefun/undervisited-kit/"
    "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit"
)
REF = os.path.join(KIT, "examples", "reference")
EXAMPLES = os.path.join(KIT, "examples")

N_TREES = 220
DEPTH = 3
LR = 0.1
MIN_LEAF = 20
LAM = 1.0
N_BINS = 48
PASS_BAR = 0.4

KINDS = {
    "quiet": ["p01", "p02", "p03"],
    "normal": ["p04", "p05", "p06"],
    "viral": ["p07", "p08", "p09"],
    "none": ["p10", "p11", "p12"],
}


# ---------------- reference loading (internal only) ----------------

def _outcome_map(ref):
    if not isinstance(ref, dict):
        return {}
    oc = ref.get("outcomes")
    out = {}
    if isinstance(oc, dict):
        for k, v in oc.items():
            if isinstance(v, dict):
                out[k] = float(v.get("visits", v.get("final_visits", 0)))
            else:
                out[k] = float(v)
    elif isinstance(oc, list):
        for e in oc:
            if isinstance(e, dict) and "id" in e:
                out[e["id"]] = float(e.get("visits", e.get("final_visits", 0)))
    return out


def _load_pair(in_path):
    stem = os.path.splitext(os.path.basename(in_path))[0]
    folder = os.path.dirname(in_path)
    with open(in_path) as f:
        snap = json.load(f)
    outcomes = {}
    ranked_ref = None
    for cand in (os.path.join(folder, stem + ".out"),
                 os.path.join(folder, stem + ".json")):
        if os.path.exists(cand):
            with open(cand) as f:
                ref = json.load(f)
            outcomes = _outcome_map(ref)
            if isinstance(ref, dict) and isinstance(ref.get("ranked"), list):
                ranked_ref = ref["ranked"]
            break
    return stem, snap.get("games", []), outcomes, ranked_ref


def load_reference():
    data = {}
    paths = sorted(glob.glob(os.path.join(REF, "*.in")))
    if len(paths) < 12:
        seen = {os.path.basename(p) for p in paths}
        for p in sorted(glob.glob(os.path.join(EXAMPLES, "**", "*.in"),
                                  recursive=True)):
            if os.path.basename(p) not in seen:
                paths.append(p)
    for p in paths:
        stem, games, outcomes, ranked_ref = _load_pair(p)
        data[stem] = (games, outcomes, ranked_ref)
    return data


# ---------------- GBM ----------------

def _build_bins(X):
    n = len(X)
    nfeat = len(X[0])
    bounds = []
    for f in range(nfeat):
        vals = sorted(X[i][f] for i in range(n))
        b = []
        for k in range(1, N_BINS):
            v = vals[min(n - 1, (k * n) // N_BINS)]
            if not b or v > b[-1]:
                b.append(v)
        bounds.append(b)
    return bounds


def _bin_of(bounds_f, v):
    return bisect.bisect_left(bounds_f, v)


def _fit_tree(XB, r, idxs, bounds, depth):
    s = 0.0
    for i in idxs:
        s += r[i]
    n = len(idxs)
    if depth == 0 or n < 2 * MIN_LEAF:
        return {"v": s / (n + LAM)}
    nfeat = len(bounds)
    best_gain = None
    best_f = None
    best_b = None
    for f in range(nfeat):
        nb = len(bounds[f]) + 1
        if nb < 2:
            continue
        cnt = [0] * nb
        ssum = [0.0] * nb
        for i in idxs:
            b = XB[i][f]
            cnt[b] += 1
            ssum[b] += r[i]
        cl = 0
        sl = 0.0
        for b in range(nb - 1):
            cl += cnt[b]
            sl += ssum[b]
            cr = n - cl
            sr = s - sl
            if cl < MIN_LEAF or cr < MIN_LEAF:
                continue
            gain = sl * sl / cl + sr * sr / cr
            if best_gain is None or gain > best_gain:
                best_gain = gain
                best_f = f
                best_b = b
    if best_f is None:
        return {"v": s / (n + LAM)}
    thr = bounds[best_f][best_b]
    left = [i for i in idxs if XB[i][best_f] <= best_b]
    right = [i for i in idxs if XB[i][best_f] > best_b]
    if not left or not right:
        return {"v": s / (n + LAM)}
    return {
        "f": best_f,
        "t": thr,
        "l": _fit_tree(XB, r, left, bounds, depth - 1),
        "r": _fit_tree(XB, r, right, bounds, depth - 1),
    }


def train_gbm(X, y):
    n = len(X)
    nfeat = len(X[0])
    base = sum(y) / n
    bounds = _build_bins(X)
    XB = [[_bin_of(bounds[f], X[i][f]) for f in range(nfeat)] for i in range(n)]
    p = [base] * n
    trees = []
    for _ in range(N_TREES):
        r = [y[i] - p[i] for i in range(n)]
        tree = _fit_tree(XB, r, list(range(n)), bounds, DEPTH)
        trees.append(tree)
        for i in range(n):
            p[i] += LR * M._tree_predict(tree, X[i])
            if p[i] < 0.0:
                p[i] = 0.0
            elif p[i] > 1.0:
                p[i] = 1.0
    return {"base": base, "lr": LR, "trees": trees}


# ---------------- dataset / evaluation ----------------

def build_xy(data, names):
    X = []
    y = []
    for name in names:
        games, outcomes, _ = data[name]
        cands, _drift = M.snapshot_features(games)
        for gid, feats in cands:
            X.append(feats)
            y.append(1 if outcomes.get(gid, 0) >= M.BREAKOUT else 0)
    return X, y


def ndcg(ranked, outcomes, eligible_ids):
    nrel = sum(1 for g in eligible_ids if outcomes.get(g, 0) >= M.BREAKOUT)
    if nrel == 0:
        return 1.0 if not ranked else 0.0
    if not ranked:
        return 0.0
    dcg = 0.0
    for i, g in enumerate(ranked):
        if outcomes.get(g, 0) >= M.BREAKOUT:
            dcg += 1.0 / math.log2(i + 2)
    idcg = 0.0
    for i in range(min(nrel, len(ranked))):
        idcg += 1.0 / math.log2(i + 2)
    return dcg / idcg if idcg > 0 else 0.0


def eval_snapshot(model, games, outcomes):
    cands, drift = M.snapshot_features(games)
    scored = [(gid, M.predict(model, x)) for gid, x in cands]
    ranked = M.select_ranked(scored, drift)
    return ndcg(ranked, outcomes, [gid for gid, _ in cands]), ranked


def run_loko(data):
    total = 0
    for kind, test_names in KINDS.items():
        train_names = [n for k, ns in KINDS.items() if k != kind for n in ns]
        X, y = build_xy(data, train_names)
        model = train_gbm(X, y)
        pts = 0
        for name in test_names:
            games, outcomes, _ = data[name]
            score, _ranked = eval_snapshot(model, games, outcomes)
            if score >= PASS_BAR:
                pts += 8
        print("fold %s: %d/24" % (kind, pts))
        total += pts
    print("LOKO total: %d/96" % total)
    return total


def run_final(data):
    names = [n for ns in KINDS.values() for n in ns]
    X, y = build_xy(data, names)
    model = train_gbm(X, y)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json"), "w") as f:
        json.dump(model, f)
    pts = 0
    for name in names:
        games, outcomes, _ = data[name]
        score, _ranked = eval_snapshot(model, games, outcomes)
        if score >= PASS_BAR:
            pts += 8
    print("train-set points: %d/96 (positives=%d, samples=%d)"
          % (pts, sum(y), len(y)))
    if "ex1" in data:
        games, _oc, ranked_ref = data["ex1"]
        cands, drift = M.snapshot_features(games)
        scored = [(gid, M.predict(model, x)) for gid, x in cands]
        got = M.select_ranked(scored, drift)
        print("ex1 match: %s (picks=%d)" % (got == ranked_ref, len(got)))
    return model


if __name__ == "__main__":
    data = load_reference()
    have = [n for n in
            ["p%02d" % i for i in range(1, 13)] if n in data]
    print("snapshots loaded: %d (with outcomes: %d)"
          % (len(have), sum(1 for n in have if data[n][1])))
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "loko":
        run_loko(data)
    elif mode == "final":
        run_final(data)
    elif mode == "all":
        run_loko(data)
        run_final(data)
