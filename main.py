#!/usr/bin/env python3
"""Undervisited Radar - rank games most likely to break out.

Reads <input>/<id>.in JSON snapshots, writes <output>/<id>.out as
{"ranked": [...]}. Model: hand-rolled GBM (220 trees, depth 3, squared
loss in probability space) over 24 per-candidate features, shipped as
weights.json next to this file.
"""
import glob
import json
import math
import os
import sys

ELIGIBLE_MAX = 25000
BREAKOUT = 100000

THETA = 0.10
RHO = 0.30
TOP_MIN = 0.15
DEAD_DRIFT = -0.05
MAX_PICKS = 10


# ---------------- feature engineering ----------------

def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs):
    if not xs:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _slope(d):
    n = len(d)
    mt = (n - 1) / 2.0
    md = _mean(d)
    num = 0.0
    den = 0.0
    for t, v in enumerate(d):
        num += (t - mt) * (v - md)
        den += (t - mt) * (t - mt)
    return num / den if den else 0.0


def _percentiles(values):
    n = len(values)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: values[i])
    pct = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            pct[order[k]] = avg / (n - 1) if n > 1 else 0.5
        i = j + 1
    return pct


def snapshot_features(games):
    """Return (candidates, drift).

    candidates: list of (game_id, [24 features]) for eligible games
    (visits < 25000). drift: platform drift of the established games
    (visits >= 25000): the regression slope of their combined daily
    visits over the snapshot window, scaled to a half-window change
    relative to their mean daily level. Established games are the
    platform baseline; eligible games are too noisy to measure it.
    """
    base_games = [g for g in games if g["visits"] >= ELIGIBLE_MAX] or games
    ndays = len(base_games[0]["daily_visits"]) if base_games else 0
    if ndays >= 2:
        tot = [float(sum(g["daily_visits"][t] for g in base_games))
               for t in range(ndays)]
        drift = _slope(tot) * (ndays / 2.0) / (_mean(tot) + 1.0)
    else:
        drift = 0.0

    elig = [g for g in games if g["visits"] < ELIGIBLE_MAX]
    raw = []
    for g in elig:
        d = [float(x) for x in g["daily_visits"]]
        md = _mean(d)
        sl = _slope(d)
        raw.append({
            "id": g["id"],
            "visits": float(g["visits"]),
            "favorites": float(g["favorites"]),
            "session": float(g["avg_session_min"]),
            "age": float(g["days_since_release"]),
            "d": d,
            "md": md,
            "slope": sl,
            "rel_slope": sl / (md + 1.0),
            "recent": _mean(d[-3:]),
        })
    if not raw:
        return [], drift

    pct_visits = _percentiles([r["visits"] for r in raw])
    pct_slope = _percentiles([r["rel_slope"] for r in raw])
    pct_fav = _percentiles([math.log1p(r["favorites"]) for r in raw])
    pct_recent = _percentiles([r["recent"] for r in raw])
    pct_age = _percentiles([r["age"] for r in raw])
    pct_all = _percentiles([float(g["visits"]) for g in games])
    all_pct = {games[i]["id"]: pct_all[i] for i in range(len(games))}
    mean_slope_elig = _mean([r["rel_slope"] for r in raw])
    frac_pos = sum(1 for r in raw if r["slope"] > 0) / len(raw)

    out = []
    for i, r in enumerate(raw):
        d = r["d"]
        md = r["md"]
        visits = r["visits"]
        early = _mean(d[:3])
        feats = [
            math.log1p(visits),                    # 1
            visits / ELIGIBLE_MAX,                 # 2
            math.log1p(r["favorites"]),            # 3
            r["favorites"] / (visits + 1.0),       # 4
            r["session"],                          # 5
            math.log1p(r["age"]),                  # 6
            r["slope"],                            # 7
            r["rel_slope"],                        # 8
            r["recent"] / (early + 1.0),           # 9
            d[-1] / (md + 1.0),                    # 10
            sum(d) / (visits + 1.0),               # 11
            d[-1] / (d[0] + 1.0),                  # 12
            _std(d) / (md + 1.0),                  # 13
            max(d) / (md + 1.0),                   # 14
            pct_visits[i],                         # 15
            pct_slope[i],                          # 16
            pct_fav[i],                            # 17
            pct_recent[i],                         # 18
            mean_slope_elig,                       # 19
            drift,                                 # 20
            frac_pos,                              # 21
            all_pct[r["id"]],                      # 22
            pct_age[i],                            # 23
            r["rel_slope"] * (visits / ELIGIBLE_MAX),  # 24
        ]
        out.append((r["id"], feats))
    return out, drift


# ---------------- model ----------------

def _tree_predict(node, x):
    while "v" not in node:
        node = node["l"] if x[node["f"]] <= node["t"] else node["r"]
    return node["v"]


def predict(model, x):
    p = model["base"]
    lr = model["lr"]
    for t in model["trees"]:
        p += lr * _tree_predict(t, x)
    if p < 0.0:
        return 0.0
    if p > 1.0:
        return 1.0
    return p


def select_ranked(scored, drift):
    """scored: list of (game_id, p). Returns ordered list of picked ids."""
    if drift <= DEAD_DRIFT:
        return []
    scored = sorted(scored, key=lambda z: (-z[1], z[0]))
    if not scored:
        return []
    pmax = scored[0][1]
    thr = max(THETA, RHO * pmax)
    sel = [z for z in scored if z[1] >= thr]
    if not sel:
        if pmax >= TOP_MIN:
            sel = [scored[0]]
        else:
            return []
    cap = int(round(sum(z[1] for z in scored) * (1.0 + max(0.0, drift)))) + 1
    cap = max(1, min(MAX_PICKS, cap))
    return [z[0] for z in sel[:cap]]


# ---------------- IO ----------------

def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json")) as f:
        return json.load(f)


def process_snapshot(model, snap):
    games = snap["games"]
    cands, drift = snapshot_features(games)
    scored = [(gid, predict(model, x)) for gid, x in cands]
    return select_ranked(scored, drift)


def process_file(model, in_path, out_path):
    with open(in_path) as f:
        snap = json.load(f)
    ranked = process_snapshot(model, snap)
    with open(out_path, "w") as f:
        json.dump({"ranked": ranked}, f)


def resolve_dirs(argv):
    inp = None
    outp = None
    pos = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--input", "--input-dir", "--in") and i + 1 < len(argv):
            inp = argv[i + 1]
            i += 2
        elif a in ("--output", "--output-dir", "--out") and i + 1 < len(argv):
            outp = argv[i + 1]
            i += 2
        elif a.startswith("--input="):
            inp = a.split("=", 1)[1]
            i += 1
        elif a.startswith("--output="):
            outp = a.split("=", 1)[1]
            i += 1
        elif a.startswith("--"):
            i += 1
        else:
            pos.append(a)
            i += 1
    if inp is None and pos:
        inp = pos[0]
    if outp is None and len(pos) > 1:
        outp = pos[1]
    if inp is None:
        inp = os.environ.get("MAKEFUN_INPUT_DIR")
    if outp is None:
        outp = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if inp is None:
        inp = "/input"
    if outp is None:
        outp = "/output"
    return inp, outp


def main():
    inp, outp = resolve_dirs(sys.argv[1:])
    model = load_model()
    if os.path.isfile(inp):
        os.makedirs(outp, exist_ok=True)
        stem = os.path.splitext(os.path.basename(inp))[0]
        process_file(model, inp, os.path.join(outp, stem + ".out"))
        return
    os.makedirs(outp, exist_ok=True)
    for in_path in sorted(glob.glob(os.path.join(inp, "*.in"))):
        stem = os.path.splitext(os.path.basename(in_path))[0]
        process_file(model, in_path, os.path.join(outp, stem + ".out"))


if __name__ == "__main__":
    main()
