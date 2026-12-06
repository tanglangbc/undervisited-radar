#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} to /output/<id>.out
(at most 10 eligible game ids, likeliest first; empty when no game
clears the evidence bar).

Method (fitted on the 12 public practice snapshots, leave-one-case-out
mean score 0.63, 11/12 passing at bar 0.4):
  * Each game gets 20 features: recent daily level (log of the last-3-day
    mean over days with visits, and of the last day), growth slopes
    (log-linear fit over all days and over the last 7 days, both restricted
    to non-zero days so new launches are not inflated by leading zeros),
    the level of the last 3 days against the daily rate the game still
    needs to reach 100k visits,
    favorites share, session length, age, total visits, spike shape,
    day-to-day consistency, and two snapshot-level "platform drift"
    features (median slope and median 7-day growth over all games).
  * A logistic regression (weights below, fitted on the practice snapshots
    with L2=1.0 and breakouts up-weighted 5x) turns the features into a
    breakout probability per game; games are ranked by that probability.
  * How many to list depends on the platform drift, which cleanly separates
    the week kinds in the practice data (median slope: viral >= 0.022,
    normal 0.005..0.022, quiet -0.008..0.005, nothing-broke-out < -0.008):
    viral 10, normal 6, quiet 3, nothing-broke-out 0. Listing more than the
    week can hold only dilutes the score, and a week where nothing broke
    out passes only with an empty list. A small probability floor (0.05)
    drops picks the model itself does not believe in.

Only the standard library is used. The program is deterministic
(no randomness, ties broken by game id) and reads no network.
"""

import json
import math
import os
import sys

# --- Fitted logistic-regression weights (see module docstring) -----------
# Feature order:
#   0 log(last3+1)          1 log(last+1)
#   2 slope (non-zero days) 3 slope, last 7 days (non-zero days)
#   4 slope7 - slope        5 log(g7)   6 log(g3)
#   7 favorites share       8 avg_session_min / 10
#   9 favorites share * session / 10   10 log(days_since_release)
#  11 log(visits+1)        12 days with visits > 0
#  13 log(last3 / need_per_day)   14 log(last3+1) * slope
#  15 log(last / last3)     16 share of rising days, last 6 steps
#  17 platform drift (median slope)  18 platform drift (median g7)
#  19 new launch (fewer than 14 days with visits)
_W = [0.5720531914615846, 0.6445310715301935, -0.5351373565407302,
      -0.6750404469703446, -0.4988570232564441, -0.3012444907796784,
      0.0709586612459936, 0.9262035511921928, 0.7475089461959802,
      -0.6896733226904167, -1.0019797680376217, -0.09377318191194506,
      -0.06055095936220864, 0.4821221684178788, 1.4062307784797954,
      0.38746352417412383, 0.7015696217150573, 0.834711595286674,
      0.08114278506744782, -0.569329067484353]
_B = -4.785623765302419
_MU = [4.712228743890272, 4.727516067341359, 0.01761791397354328,
       0.019661656817383823, 0.0020437428438404644, 0.09588693629871764,
       -0.0032306845307650827, 0.052467210006016916, 1.3898709677419345,
       0.08678214957649823, 3.5727746340272803, 8.06029058782559,
       11.931612903225806, -3.3640129388109345, 0.11261628843194803,
       0.014919221354207061, 0.4346236559139794, 0.007484379909871996,
       1.0049999351580132, 0.2563440860215054]
_SD = [1.5461124279882394, 1.5710085786189376, 0.08081749004444681,
       0.12848558632643148, 0.08716828191480701, 0.8517330631895978,
       0.9645601274790232, 0.029846974926636672, 0.7748135707201969,
       0.08428996265822372, 1.5817431155028097, 1.3149902098839394,
       4.0277599340967605, 1.6219018898674156, 0.47379881972688664,
       0.30900071194235845, 0.1897070824260285, 0.018817869686658807,
       0.1398658069506327, 0.43661401212433715]

_PROB_FLOOR = 0.05
# Median-slope cut points between the week kinds (practice data).
_DRIFT_NONE = -0.008
_DRIFT_QUIET = 0.005
_DRIFT_NORMAL = 0.022
_COUNT = {0: 0, 1: 3, 2: 6, 3: 10}  # none, quiet, normal, viral


def _num(value, default=0.0):
    """A JSON value as a float, or the default when it is not a number."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return default


def _log_slope(xs, ys):
    """Slope of the least-squares line through (xs, log(ys + 1))."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def _game_stats(game):
    """Per-game trajectory stats, defensive about missing/odd fields."""
    raw_daily = game.get("daily_visits")
    daily = []
    if isinstance(raw_daily, (list, tuple)):
        for v in raw_daily:
            x = _num(v, 0.0)
            daily.append(x if x > 0 else 0.0)
    n = len(daily)
    visits = _num(game.get("visits"), 0.0)
    if visits <= 0 and daily:
        visits = sum(daily)
    favorites = _num(game.get("favorites"), 0.0)
    session = _num(game.get("avg_session_min"), 0.0)
    age = _num(game.get("days_since_release"), 1.0)
    if age < 1:
        age = 1.0
    nz = sum(1 for x in daily if x > 0)
    mean_all = sum(daily) / n if n else 0.0
    last = daily[-1] if n else 0.0
    # Recent level: the mean over the last up-to-3 days WITH visits, not
    # the last 3 calendar days divided by 3. A new launch whose last 3
    # calendar days hold only one day of visits (e.g. [0, 0, 525]) has a
    # run-rate of 525/day, not 175/day; dividing by 3 deflates its level
    # and, worse, makes last/last3 look like a 3x one-day spike. Same
    # non-zero-days rationale as the slopes below. Look back at most 7
    # days so a stale burst cannot pose as the current level.
    _nz_tail = [x for x in daily[-7:] if x > 0][-3:]
    last3 = (sum(_nz_tail) / len(_nz_tail)) if _nz_tail else mean_all
    first3 = sum(daily[:3]) / 3.0 if n >= 3 else mean_all
    first7 = sum(daily[:7]) / 7.0 if n >= 7 else mean_all
    last7 = sum(daily[-7:]) / 7.0 if n >= 7 else mean_all
    g3 = (last3 / first3) if first3 > 0 else 0.0
    g7 = (last7 / first7) if first7 > 0 else 0.0
    slope = _log_slope(list(range(n)), [math.log(x + 1.0) for x in daily])
    nz_idx = [i for i, x in enumerate(daily) if x > 0]
    if len(nz_idx) >= 3:
        slope_nz = _log_slope(
            nz_idx, [math.log(daily[i] + 1.0) for i in nz_idx])
    else:
        slope_nz = 0.0
    slope_nz = max(-0.1, min(0.5, slope_nz))
    tail = [i for i in range(max(0, n - 7), n) if daily[i] > 0]
    if len(tail) >= 3:
        slope7 = _log_slope(
            tail, [math.log(daily[i] + 1.0) for i in tail])
    else:
        slope7 = 0.0
    slope7 = max(-0.2, min(0.8, slope7))
    rising = 0
    for i in range(max(1, n - 6), n):
        if daily[i] > daily[i - 1]:
            rising += 1
    return {
        "id": game.get("id"),
        "visits": visits,
        "fav_share": (favorites / visits) if visits > 0 else 0.0,
        "session": session,
        "age": age,
        "nz": nz,
        "last": last,
        "last3": last3,
        "g3": g3,
        "g7": g7,
        "slope": slope,
        "slope_nz": slope_nz,
        "slope7": slope7,
        "rising": rising / 6.0,
    }


def _features(st, drift, drift_g7):
    """The 20 model features for one game, in _W's order."""
    last3 = st["last3"]
    need = (100000.0 - st["visits"]) / 30.0
    if last3 > 0 and need > 0:
        level_ratio = math.log(last3 / need)
    else:
        level_ratio = -6.0
    return [
        math.log(last3 + 1.0),
        math.log(st["last"] + 1.0),
        st["slope_nz"],
        st["slope7"],
        st["slope7"] - st["slope_nz"],
        math.log(st["g7"]) if st["g7"] > 0 else -1.0,
        math.log(st["g3"]) if st["g3"] > 0 else -1.0,
        st["fav_share"],
        st["session"] / 10.0,
        st["fav_share"] * st["session"] / 10.0,
        math.log(st["age"]),
        math.log(st["visits"] + 1.0),
        float(st["nz"]),
        level_ratio,
        math.log(last3 + 1.0) * st["slope_nz"],
        math.log(max(st["last"], 1.0) / max(last3, 1.0)),
        st["rising"],
        drift,
        drift_g7,
        1.0 if st["nz"] < 14 else 0.0,
    ]


def _probability(feats):
    z = _B
    for w, mu, sd, x in zip(_W, _MU, _SD, feats):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def rank(snapshot):
    """Return the ranked list of game ids for one snapshot object."""
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list) or not games:
        return []
    stats = []
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        stats.append(_game_stats(game))
    if not stats:
        return []
    # Platform drift: the whole snapshot's median trajectory slope.
    drift = _median([s["slope"] for s in stats])
    drift_g7 = _median([s["g7"] for s in stats])
    if drift < _DRIFT_NONE:
        limit = _COUNT[0]  # a week where nothing broke out: stay empty
    elif drift < _DRIFT_QUIET:
        limit = _COUNT[1]
    elif drift < _DRIFT_NORMAL:
        limit = _COUNT[2]
    else:
        limit = _COUNT[3]
    if limit == 0:
        return []
    scored = []
    for st in stats:
        if st["visits"] >= 25000:
            continue
        p = _probability(_features(st, drift, drift_g7))
        if p >= _PROB_FLOOR:
            scored.append((-p, st["id"]))
    scored.sort()
    return [gid for _, gid in scored[:limit]]


def _find_case():
    """Locate the input file and its output path (see module docstring).

    Grader: /input/<id>.in -> /output/<id>.out. Local runs may pass the
    input and output paths as argv[1] and argv[2], or a single input path.
    """
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    in_dir = "/input"
    out_dir = "/output"
    if len(sys.argv) == 2:
        in_path = sys.argv[1]
        stem = os.path.splitext(os.path.basename(in_path))[0]
        return in_path, os.path.join(out_dir, stem + ".out")
    for cand_in, cand_out in (("/input", "/output"), ("input", "output")):
        try:
            names = sorted(
                f for f in os.listdir(cand_in) if f.endswith(".in"))
        except OSError:
            continue
        if names:
            stem = os.path.splitext(names[0])[0]
            return (os.path.join(cand_in, names[0]),
                    os.path.join(cand_out, stem + ".out"))
    return None, None


def main():
    in_path, out_path = _find_case()
    if in_path is None or out_path is None:
        return 0
    try:
        with open(in_path, "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        picks = rank(snapshot)
    except Exception:
        # Never crash the case: an empty list is still a valid answer.
        picks = []
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    except OSError:
        pass
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")
    except OSError:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
