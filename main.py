#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} to /output/<id>.out
(MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the two directories).
When no input file is present, reads the snapshot from stdin and writes
the answer to stdout instead, so the program is also testable by hand.

A game is eligible when its total visits are under 25,000.  A breakout
is an eligible game that reaches 100,000 visits within the 30 days after
the snapshot.  The program scores every eligible game with two models
fitted on the twelve public practice snapshots shipped in the kit:

  * a regularised logistic regression, and
  * a small gradient-boosted ensemble of depth-2 trees,

both fed by the same 21 features: the log-linear growth rate of the
14 daily counts (whole window and last 7 days, shrunk when only a few
days of history exist), the recent level (mean of the last 3 days and
median of the last 5), how the second week compares with the first, how
spiky the series is and whether the peak already faded, the favorites
share and the average session length (the staying-power signals), the
game's age and total visits, how much growth it still needs to reach
100,000, and the platform drift measured on the established games.

The two models are averaged.  Games are ordered by the average of the
two models' ranks, and the list length adapts to the expected number of
breakouts (the sum of the averaged probabilities): many picks in a
viral week, few in a quiet week.  A game is only picked when its
averaged probability clears a threshold that rises as the platform
drift turns negative, so in a week where nothing is rising the answer
is the empty list -- the only answer that scores on such a week.

Standard library only.  Deterministic: no randomness, no wall-clock,
no network, no file reads besides weights.json next to this file.
"""

import json
import math
import os
import statistics
import sys

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
BOT_DIR = os.environ.get("MAKEFUN_BOT_DIR") or os.path.dirname(
    os.path.abspath(__file__)
)

ELIGIBLE_MAX = 25000
BREAKOUT_TARGET = 100000
MAX_PICKS = 10
BASE_THRESHOLD = 0.05
# Below this platform drift a week is treated as "nothing breaks out":
# the bar for picking anything jumps.
WEAK_WEEK_DRIFT = -0.11
WEAK_WEEK_THRESHOLD = 0.35
# A lone strong candidate is still worth one pick.
LONE_PICK_MIN_P = 0.25


def loglin_slope(points):
    """Slope of log(count) against day index for [(day, count), ...]."""
    n = len(points)
    if n < 2:
        return 0.0
    xs = [float(p[0]) for p in points]
    ys = [math.log(max(p[1], 1)) for p in points]
    xm = sum(xs) / n
    ym = sum(ys) / n
    den = sum((x - xm) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den


def platform_drift(games):
    """Median week-over-week drift of the established (>=25k) games."""
    drifts = []
    for game in games:
        if game.get("visits", 0) < ELIGIBLE_MAX:
            continue
        daily = game.get("daily_visits") or []
        if len(daily) < 14:
            continue
        first = sum(daily[:7]) / 7.0
        second = sum(daily[7:]) / 7.0
        if first > 0:
            drifts.append((second - first) / first)
    if not drifts:
        return 0.0
    return statistics.median(drifts)


def game_features(game, drift):
    """The 21 features, in the order weights.json lists them."""
    daily = game.get("daily_visits") or []
    n = len(daily)
    if n == 0:
        return None
    age = game.get("days_since_release", n)
    start = max(0, n - age) if age < n else 0
    series = daily[start:]
    nz = [(i, v) for i, v in enumerate(series) if v > 0]
    if not nz:
        return None
    values = [float(v) for _, v in nz]
    slope = loglin_slope(nz)
    slope7 = loglin_slope(nz[-7:])
    slope_first = loglin_slope(nz[:7]) if len(nz) >= 7 else slope
    last3 = sum(values[-3:]) / min(3, len(values))
    last5 = sum(values[-5:]) / min(5, len(values))
    med5 = statistics.median(values[-5:])
    first3 = sum(values[:3]) / min(3, len(values))
    first7 = sum(values[:7]) / min(7, len(values))
    med = statistics.median(values)
    peak = max(values)
    fav = game.get("favorites", 0) / game["visits"] if game.get("visits") else 0.0
    sess = game.get("avg_session_min", 10.0)
    need = BREAKOUT_TARGET - game["visits"]
    req_mult = need / (30.0 * max(last3, 1.0))
    # Where the peak sits, and whether the series faded after it.
    imax = values.index(peak)
    peak_age = len(values) - 1 - imax
    tail = values[imax:]
    post_slope = (
        loglin_slope([(i, v) for i, v in enumerate(tail) if v > 0])
        if len(tail) >= 2
        else 0.0
    )
    last7 = values[-7:]
    cv7 = statistics.pstdev(last7) / max(sum(last7) / len(last7), 1.0)
    n_nz = len(nz)
    slope_shrunk = slope * (n_nz - 1) / (n_nz + 1) if n_nz >= 2 else 0.0
    return {
        "slope": slope,
        "slope7": slope7,
        "accel": slope7 - slope_first,
        "logl3": math.log(max(last3, 1.0)),
        "logmed5": math.log(max(med5, 1.0)),
        "w2w": (last5 - first7) / first7 if first7 > 0 else 0.0,
        "spike": peak / med if med > 0 else 0.0,
        "last_vs_med": last3 / med5 if med5 > 0 else 0.0,
        "launch_growth": math.log(max(last3, 1.0) / max(first3, 1.0)),
        "fav": fav,
        "sess": sess,
        "logage": math.log(max(age, 1)),
        "logvis": math.log(max(game["visits"], 1)),
        "logreq": math.log(max(req_mult, 0.01)),
        "ndays": float(n_nz),
        "plat": drift,
        "slope_shrunk": slope_shrunk,
        "peak_age": float(peak_age),
        "last3_over_max": last3 / peak if peak > 0 else 0.0,
        "post_slope": post_slope,
        "cv7": cv7,
    }


def load_weights():
    for base in (BOT_DIR, os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        path = os.path.join(base, "weights.json")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
    return None


def sigmoid(z):
    if z < -30:
        return 0.0
    if z > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def predict(weights, rows):
    """Return (p_logistic, p_gbm, p_average) per row of feature dicts."""
    names = weights["features"]
    log = weights["logistic"]
    vecs = [[row[f] for f in names] for row in rows]
    p_log = []
    for vec in vecs:
        z = log["b"] + sum(
            w * (x - mu) / sd
            for w, x, mu, sd in zip(log["w"], vec, log["mu"], log["sd"])
        )
        p_log.append(sigmoid(z))
    gbm = weights["gbm"]
    gmu = gbm["mu"]
    gsd = gbm["sd"]
    p_gbm = []
    for vec in vecs:
        xs = [(x - mu) / sd for x, mu, sd in zip(vec, gmu, gsd)]
        total = gbm["base"]
        for tree in gbm["trees"]:
            node = tree["L"] if xs[tree["f"]] <= tree["t"] else tree["R"]
            if "leaf" in node:
                total += gbm["lr"] * node["leaf"]
            else:
                total += gbm["lr"] * (
                    node["l"] if xs[node["f"]] <= node["t"] else node["r"]
                )
        p_gbm.append(sigmoid(total))
    p_avg = [0.5 * (a + b) for a, b in zip(p_log, p_gbm)]
    return p_log, p_gbm, p_avg


def fallback_scores(rows):
    """No weights file: rank by shrunk growth times recent level.

    Only a safety net so the program still answers; the fitted models
    are the real scorer.
    """
    out = []
    for row in rows:
        score = row["slope_shrunk"] * math.log(max(row["logl3"], 0.0) + 1.0)
        score -= 0.5 * row["spike"] / 10.0
        out.append(score)
    return out


def rank(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    cands = []
    for game in games:
        if game.get("visits", 0) >= ELIGIBLE_MAX:
            continue
        feats = game_features(game, drift)
        if feats is None:
            continue
        cands.append((game["id"], feats))
    if not cands:
        return []
    weights = load_weights()
    if weights is not None:
        p_log, p_gbm, p_avg = predict(weights, [f for _, f in cands])
    else:
        p_avg = p_log = p_gbm = None
    # Order by the average of the two models' ranks (best = 0).
    n = len(cands)
    if weights is not None:
        def rank_norm(p):
            order = sorted(range(n), key=lambda i: (-p[i], cands[i][0]))
            r = [0.0] * n
            for pos, i in enumerate(order):
                r[i] = 1.0 - pos / n
            return r
        blended = [
            0.5 * a + 0.5 * b
            for a, b in zip(rank_norm(p_log), rank_norm(p_gbm))
        ]
        probs = p_avg
    else:
        # No weights file: fall back to the heuristic score for both the
        # order and the pick bar, so the entry still answers.
        raw = fallback_scores([f for _, f in cands])
        blended = [0.0] * n
        order = sorted(range(n), key=lambda i: (-raw[i], cands[i][0]))
        for pos, i in enumerate(order):
            blended[i] = 1.0 - pos / n
        probs = blended
        threshold = 0.0
    order = sorted(range(n), key=lambda i: (-blended[i], -probs[i], cands[i][0]))
    expected = sum(probs)
    if weights is not None:
        threshold = BASE_THRESHOLD
        if drift < -0.05:
            threshold = BASE_THRESHOLD + (-0.05 - drift) * 2.0
        if drift < WEAK_WEEK_DRIFT:
            threshold = max(threshold, WEAK_WEEK_THRESHOLD)
    count = int(expected + 0.5)
    if count == 0 and probs and max(probs) >= LONE_PICK_MIN_P:
        count = 1
    if weights is None:
        # The fallback has no calibrated probabilities: a short list in a
        # normal week, nothing in a weak one.
        count = 0 if drift < WEAK_WEEK_DRIFT else 5
    count = max(0, min(MAX_PICKS, count))
    picks = [cands[i][0] for i in order if probs[i] >= threshold][:count]
    return picks


def process_snapshot(snapshot):
    return {"ranked": rank(snapshot)}


def main():
    in_files = []
    if os.path.isdir(INPUT_DIR):
        in_files = sorted(
            f for f in os.listdir(INPUT_DIR) if f.endswith(".in")
        )
    if in_files:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        for name in in_files:
            with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            answer = process_snapshot(snapshot)
            out_name = name[:-3] + ".out"
            with open(
                os.path.join(OUTPUT_DIR, out_name), "w", encoding="utf-8"
            ) as fh:
                fh.write(json.dumps(answer) + "\n")
        return 0
    # No input files: snapshot on stdin, answer on stdout.
    raw = sys.stdin.read()
    if not raw.strip():
        print(json.dumps({"ranked": []}))
        return 0
    snapshot = json.loads(raw)
    print(json.dumps(process_snapshot(snapshot)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
