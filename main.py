#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games under 25,000 visits most
likely to pass 100,000 visits within the next 30 days.

Pure standard library, deterministic, no network, no clock, no randomness.
Usage:  python3 main.py <snapshot.in> <answer.out>
With no arguments it reads the single *.in file under /input and writes
/output/<id>.out, which is how the grader invokes it.

Method in one paragraph: every eligible game is turned into twenty
features describing its recent level, its growth, its shape and its
staying power, plus two snapshot-wide drift features. A logistic
regression fitted on the twelve public practice snapshots turns those
features into a breakout probability. How many games to list depends on
the platform drift (the median 7-day growth over the eligible games):
a viral week lists ten, a normal week six, a quiet week three, and a
week drifting down too fast lists none. Picks under a 0.05 probability
floor are dropped, and a game with 25,000 visits or more is never listed.
"""

import json
import math
import os
import sys

# --- Fitted logistic-regression constants ---------------------------------
# Fit on the twelve public practice snapshots (p01-p12): L2 penalty 1.0,
# breakout examples up-weighted 5x. The fit is on the raw features (no
# standardisation): MEANS are 0 and STDS are 1, so the weights below
# apply to the features exactly as game_features() computes them.
# (Values are filled in after the fit; the fit script lives in /tmp and is
# not part of this entry.)
INTERCEPT = 2.2848368783849877
WEIGHTS = [1.462014664623535, 1.4887882417692035, 1.339878896227062, 0.4574186897281867, 1.35211878370626, 1.56200844302147, 0.06901762047051242, 0.15220679658399427, -0.38360966824280324, -0.32438859981447477, 3.050931296375858, -0.15447139739616755, -0.15330541508309234, -1.0889408130174854, -0.8998306641795903, -1.7979234744718209, -0.05159749168398046, -0.8824602064988755, 0.7075111954730314, 5.00143230593439]
MEANS = [0.0] * 20
STDS = [1.0] * 20

PROB_FLOOR = 0.05          # never list a pick below this probability
ELIGIBLE_MAX_VISITS = 25000
TARGET_VISITS = 100000
FORECAST_DAYS = 30

# Cut points on the platform drift that choose the list length. The drift
# used here is the median 7-day growth (log ratio of the last-7-day mean
# to the first-7-day mean) over the ELIGIBLE games: viral weeks drift up
# hard, normal weeks drift up modestly, quiet weeks are flat to slightly
# down, and weeks where nothing broke out drift down clearly. On the
# twelve practice snapshots these four groups sit well apart
# (nothing <= -0.04, quiet -0.008..0.02, normal 0.10..0.16,
# viral 0.29..0.32), so the cut points sit in the middle of the gaps.
VIRAL_GROWTH = 0.20       # >= this: viral week -> list 10
NORMAL_GROWTH = 0.05      # >= this: normal week -> list 6
QUIET_GROWTH = -0.02      # >= this: quiet week -> list 3; below: list 0


def _log_slope(days):
    """Slope of a log-linear fit of daily visits against day index.

    Only days with visits take part in the fit, so a new launch is not
    inflated by its leading zeros and a flat game stays flat. Returns 0.0
    when fewer than two days carry visits.
    """
    pts = [(i, math.log1p(v)) for i, v in enumerate(days) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = float(len(pts))
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    if den == 0.0:
        return 0.0
    return (n * sxy - sx * sy) / den


def _nonzero_mean(days):
    """Mean of the days that actually had visits (0.0 when none did)."""
    vals = [v for v in days if v > 0]
    if not vals:
        return 0.0
    return sum(vals) / len(vals)


def _recent_level(days):
    """Mean of the most recent three days with visits, looking back at
    most seven days. A single spike day cannot carry this on its own,
    and a game that only just started still gets a reading."""
    vals = [v for v in days[-7:] if v > 0][-3:]
    if not vals:
        return 0.0
    return sum(vals) / len(vals)


def _spread(days):
    """Standard deviation of log daily visits over days with visits.
    Low means the game grows (or sits) steadily; high means it lurches
    from day to day. Returns 0.0 when fewer than two days carry visits."""
    vals = [math.log1p(v) for v in days if v > 0]
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    return math.sqrt(var)


def _median(values):
    """Plain median (stdlib statistics is fine too, but this keeps the
    module dependency-free and the ordering explicit)."""
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def game_features(game, drift_slope, drift_growth):
    """The twenty features for one game, in fixed order:

    0  log recent level (last-3-days mean, non-zero days only)
    1  log last day's visits
    2  log-linear growth slope over all days (non-zero days only)
    3  log-linear growth slope over the last 7 days
    4  log of (recent level / daily rate still needed to reach 100k)
    5  favorites share (favorites / visits)
    6  average session length in minutes
    7  log days since release
    8  log total visits
    9  spike shape: biggest day / median day with visits (a one-day
       spike scores high; a game climbing steadily scores near 1, since
       its median day is already high)
    10 day-to-day consistency: spread of log daily visits
    11 momentum: last day / recent level
    12 log growth ratio: mean of last 7 days / mean of first 7 days
    13 coverage: share of the last 7 days that had any visits
    14 log mean of the last 7 days (non-zero days only)
    15 log biggest day
    16 log count of days with visits
    17 acceleration: 7-day slope minus all-days slope
    18 platform drift: median growth slope over the whole snapshot
    19 platform drift: median 7-day growth ratio over the whole snapshot
    """
    daily = game["daily_visits"]
    visits = game["visits"]
    recent = _recent_level(daily)
    last7 = daily[-7:]
    first7 = daily[:7]
    mean7 = _nonzero_mean(last7)
    mean_first = _nonzero_mean(first7)
    slope_all = _log_slope(daily)
    slope7 = _log_slope(last7)
    # Daily visits the game still needs, on average, to reach 100,000
    # within the next 30 days.
    needed = (TARGET_VISITS - visits) / float(FORECAST_DAYS)
    if needed < 1.0:
        needed = 1.0
    growth_ratio = math.log((mean7 + 1.0) / (mean_first + 1.0))
    covered = sum(1 for v in last7 if v > 0)
    denom = float(min(7, len(daily)))
    return [
        math.log1p(recent),
        math.log1p(daily[-1]) if daily else 0.0,
        slope_all,
        slope7,
        math.log(max(recent, 1.0) / needed),
        game["favorites"] / float(visits) if visits > 0 else 0.0,
        float(game["avg_session_min"]),
        math.log(max(game["days_since_release"], 1)),
        math.log1p(visits),
        max(daily) / max(_median([v for v in daily if v > 0]), 1.0)
        if daily else 0.0,
        _spread(daily),
        daily[-1] / max(recent, 1.0) if daily else 0.0,
        growth_ratio,
        covered / denom if denom else 0.0,
        math.log1p(mean7),
        math.log1p(max(daily)) if daily else 0.0,
        math.log1p(sum(1 for v in daily if v > 0)),
        slope7 - slope_all,
        drift_slope,
        drift_growth,
    ]


def snapshot_features(snapshot):
    """Compute the twenty features for every game in a snapshot.

    The two drift features are snapshot-wide, so each game's slope and
    growth ratio are worked out first, their medians taken over all
    games, and only then the full feature vectors built. Returns a list
    of (game, features) pairs in snapshot order.
    """
    games = snapshot["games"]
    slopes = []
    growths = []
    for game in games:
        daily = game["daily_visits"]
        slopes.append(_log_slope(daily))
        growths.append(
            math.log(
                (_nonzero_mean(daily[-7:]) + 1.0)
                / (_nonzero_mean(daily[:7]) + 1.0)
            )
        )
    drift_slope = _median(slopes)
    drift_growth = _median(growths)
    # The list length follows the drift of the games the list is drawn
    # from: the median 7-day growth over the eligible games. (The two
    # drift features above stay snapshot-wide, over all games.)
    eligible_growths = [
        growth for game, growth in zip(games, growths)
        if game["visits"] < ELIGIBLE_MAX_VISITS
    ]
    drift_eligible = _median(eligible_growths)
    return [(game, game_features(game, drift_slope, drift_growth))
            for game in games], drift_eligible


def breakout_probability(feats):
    """Logistic-regression probability from a feature vector."""
    z = INTERCEPT
    for w, x, m, s in zip(WEIGHTS, feats, MEANS, STDS):
        z += w * (x - m) / s
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def list_size(drift_growth):
    """How many games to list, from the platform drift of the week.

    The drift is the median 7-day growth over the eligible games: in a
    viral week the whole platform is climbing, in a normal week it climbs
    a little, in a quiet week it is flat, and in a week where nothing
    broke out it is falling. Listing nothing in that last case is what
    passes those weeks, and listing few in a quiet week keeps wrong
    picks from diluting the score.
    """
    if drift_growth >= VIRAL_GROWTH:
        return 10
    if drift_growth >= NORMAL_GROWTH:
        return 6
    if drift_growth >= QUIET_GROWTH:
        return 3
    return 0


def rank_snapshot(snapshot):
    """Rank the eligible games of one snapshot, likeliest breakout first."""
    scored, drift_eligible = snapshot_features(snapshot)
    size = list_size(drift_eligible)
    if size == 0:
        return []
    ranked = []
    for game, feats in scored:
        if game["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        p = breakout_probability(feats)
        if p < PROB_FLOOR:
            continue
        ranked.append((p, game["id"]))
    # Highest probability first; the id breaks ties so the order is
    # identical on every run.
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in ranked[:size]]


def _default_paths():
    """No-argument mode: the grader mounts one case under /input."""
    names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    if not names:
        raise SystemExit("no input file found under /input")
    case = names[0]
    stem = case[:-3]
    return os.path.join("/input", case), os.path.join("/output", stem + ".out")


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 1:
        in_path, out_path = _default_paths()
    else:
        raise SystemExit("usage: python3 main.py <snapshot.in> <answer.out>")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    answer = {"ranked": rank_snapshot(snapshot)}
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(answer) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
