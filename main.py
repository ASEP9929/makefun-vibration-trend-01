#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads every *.in file in MAKEFUN_INPUT_DIR (default /input): one UTF-8 JSON
line {"timestamps": [...], "values": [...]} per file. Writes one UTF-8 JSON
line {"label": ..., "onset_time": ...} per case to the same stem in
MAKEFUN_OUTPUT_DIR (default /output).

Method (log space: amplitudes are multiplicative, so ln(v) is used):
  1. Drop isolated single-point glitches.
  2. Find the inactive floor: the largest gap between consecutive sorted
     log-values splits a low cluster off when it is at least 2.5x below the
     rest; it counts as floor when its readings are interleaved with active
     readings, when the remaining active span is under 14 days, or when the
     gap is at least 8x. Everything else is an active reading.
  3. Rules A/B: fewer than 15 active readings, or an active span under 14
     days, means insufficient_data.
  4. Rolling medians of the active log-values trace the
     operating level over time; a departure is a sustained rise of that
     level above the early baseline by more than an adaptive threshold
     derived from the noise of consecutive readings.
  5. Rule C: a clear upward departure confined to the last 2-5 active
     readings, ending less than 7 days after the midpoint between the last
     pre-departure reading and the first elevated tail reading, and not
     right after a restart gap, means insufficient_data.
  6. Otherwise classify: a run of elevated readings that returns
     toward baseline is spike_recovery (a run peaking at its first
     reading and decaying monotonically is a restart transient, not a
     spike); a level that jumps and then stays is step_stable; a level
     that keeps rising after a kink in slope is sustained_rise; a slow
     steady climb with no kink is drift, hence no_change.
Onset for a step or spike is the midpoint between the last baseline active
reading and the first elevated one near the crossing; for a sustained rise
it is the crossing of the early-baseline level by a linear fit of the
rising upper level.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    f = pos - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def linfit(xs, ys):
    """Least-squares slope/intercept of ys on xs; returns (slope, intercept)."""
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, my
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    return b, my - b * mx


def remove_glitches(t, y):
    """Drop a single reading whose neighbours agree with each other but
    which deviates from both by more than 3x -- unless its value recurs
    elsewhere in the series (a recurring operating level that alternates
    with another level is not a glitch). Returns filtered (t, y)."""
    n = len(y)
    if n < 3:
        return t, y
    import bisect
    sy = sorted(y)
    keep = [True] * n
    for i in range(1, n - 1):
        if abs(y[i - 1] - y[i + 1]) < 0.20 and abs(y[i] - y[i - 1]) > 1.10 \
                and abs(y[i] - y[i + 1]) > 1.10:
            lo = bisect.bisect_left(sy, y[i] - 0.25)
            hi = bisect.bisect_right(sy, y[i] + 0.25)
            if hi - lo < 3:
                keep[i] = False
    return [v for v, k in zip(t, keep) if k], [v for v, k in zip(y, keep) if k]


def split_floor(t, y):
    """Split off inactive floor readings. Returns (active_t, active_y)."""
    n = len(y)
    if n < 4:
        return t, y
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    best_gap = 0.0
    best_k = -1
    for k in range(n - 1):
        g = ys[k + 1] - ys[k]
        if g > best_gap:
            best_gap = g
            best_k = k
    if best_gap < math.log(2.5):
        return t, y
    low_idx = set(order[:best_k + 1])
    high_idx = [i for i in range(n) if i not in low_idx]
    if not high_idx:
        return t, y
    low_times = [t[i] for i in sorted(low_idx)]
    high_times = [t[i] for i in high_idx]
    # Interleaved: some low reading falls after some high reading.
    interleaved = low_times[-1] > high_times[0]
    high_span = high_times[-1] - high_times[0]
    if interleaved or high_span < 14.0 or best_gap >= math.log(8.0):
        at = [t[i] for i in high_idx]
        ay = [y[i] for i in high_idx]
        return at, ay
    return t, y


def cluster_base(vals, times, noise):
    """Baseline level of a set of log-values: the median of the densest
    fine bin inside the densest value-cluster (clusters split at gaps >
    max(0.15, 4*noise)). The mode resists brief transients that inflate a
    plain median. When a comparably dense HIGHER cluster is interleaved in
    time with the densest one (recurring operating levels, not a change),
    the higher cluster is the baseline departures are measured from."""
    n = len(vals)
    if n == 0:
        return 0.0
    gap = max(0.15, 4.0 * noise)
    order = sorted(range(n), key=lambda i: vals[i])
    clusters = []
    cur = [order[0]]
    for k in range(1, n):
        if vals[order[k]] - vals[order[k - 1]] > gap:
            clusters.append(cur)
            cur = []
        cur.append(order[k])
    clusters.append(cur)

    def mode_of(idxs):
        vs = sorted(vals[i] for i in idxs)
        width = max(0.08, 2.0 * noise)
        best = None
        best_lo = None
        j = 0
        for i in range(len(vs)):
            while vs[j] < vs[i] - width:
                j += 1
            cnt = i - j + 1
            if best is None or cnt > best or (cnt == best and vs[j] < best_lo):
                best = cnt
                best_lo = vs[j]
        inbin = [x for x in vs if best_lo <= x <= best_lo + width]
        return median(inbin) if inbin else vs[0]

    densest = max(clusters, key=len)
    d_med = mode_of(densest)
    d_times = [times[i] for i in densest]
    d_lo, d_hi = min(d_times), max(d_times)
    best_med = d_med
    for c in clusters:
        if len(c) < 0.6 * len(densest):
            continue
        c_med = mode_of(c)
        if c_med <= best_med:
            continue
        c_times = [times[i] for i in c]
        if min(c_times) < d_hi and max(c_times) > d_lo:
            best_med = c_med
    return best_med


def rolling_level(t, y, win):
    """Overlapping windows of `win` active readings:
    (center_t, median, first_idx, end_idx_exclusive).
    The window median matches the cluster-median baseline, so a flat
    baseline cannot cross the departure threshold by itself."""
    n = len(y)
    if n < win:
        win = n if n % 2 == 1 else max(1, n - 1)
    step = max(1, win // 2)
    out = []
    i = 0
    while i < n:
        j = min(i + win, n)
        seg = y[i:j]
        out.append((0.5 * (t[i] + t[j - 1]), median(seg), i, j))
        if j >= n:
            break
        i += step
    return out


def classify(t, v):
    # Log space; values are positive amplitudes.
    y = [math.log(max(x, 1e-12)) for x in v]
    t, y = remove_glitches(t, y)
    at, ay = split_floor(t, y)
    n = len(at)
    if n == 0:
        return "insufficient_data", None
    span = at[-1] - at[0]
    # Rule A / Rule B.
    if n < 15 or span < 14.0:
        return "insufficient_data", None

    # Noise scale from consecutive differences (low quantile resists the
    # jumps between recurring operating levels). Lag-2 differences are
    # included: in a strictly alternating two-level series every lag-1
    # difference is a level jump, while lag-2 compares like with like.
    diffs1 = sorted(abs(ay[i + 1] - ay[i]) for i in range(n - 1))
    diffs2 = sorted(abs(ay[i + 2] - ay[i]) for i in range(n - 2))
    q25 = min(diffs1[len(diffs1) // 4] if diffs1 else 0.0,
              diffs2[len(diffs2) // 4] if diffs2 else 0.0)
    noise = max(0.02, 1.5 * q25)
    thr = max(0.15, 5.0 * noise)

    win = max(9, min(21, n // 6))
    if win % 2 == 0:
        win += 1
    wins = rolling_level(at, ay, win)
    if not wins:
        return "no_change", None

    kbase = max(6, n // 4)
    # Baseline and end level from the densest value-cluster of the first /
    # last quarter of active readings (robust to brief transients and to
    # recurring operating levels).
    base_u = cluster_base(ay[:kbase], at[:kbase], noise)
    end_u = cluster_base(ay[-kbase:], at[-kbase:], noise)
    wtimes = [w[0] for w in wins]
    wmed = [w[1] for w in wins]

    # First sustained crossing of base + thr.
    cross = -1
    for i in range(len(wins)):
        if wmed[i] > base_u + thr:
            nxt = wmed[i + 1] if i + 1 < len(wins) else wmed[i]
            nxt2 = wmed[i + 2] if i + 2 < len(wins) else nxt
            if nxt > base_u + thr or nxt2 > base_u + thr or i >= len(wins) - 2:
                cross = i
                break
    dmax = max(wmed) - base_u if wmed else 0.0
    d_end = end_u - base_u

    # Rule C: departure confined to the last 2-5 active readings.
    tail = 0
    for i in range(n - 1, -1, -1):
        if ay[i] > base_u + thr:
            tail += 1
        else:
            break
    if 2 <= tail <= 5:
        first_tail = n - tail
        pre_i = first_tail - 1
        # No earlier departure before the tail: only windows whose
        # readings lie entirely before the tail count.
        earlier_ok = True
        for w in wins:
            if w[3] <= first_tail and w[1] > base_u + thr:
                earlier_ok = False
                break
        # Not a restart transient: no long gap right before the tail.
        gap_ok = (at[first_tail] - at[pre_i]) <= 3.0
        mid = 0.5 * (at[pre_i] + at[first_tail])
        if earlier_ok and gap_ok and (at[-1] - mid) < 7.0:
            return "insufficient_data", None

    # Spike, detected on the readings themselves: a run of elevated
    # readings (allowing up to two below-threshold readings inside, for
    # a second operating level) that is multi-reading and multi-day and
    # is followed by a return toward baseline. A run that peaks at its
    # start and decays monotonically is a restart transient, not a
    # spike. Window medians cannot see a narrow spike: it is a minority
    # of any window it sits in.
    def find_spike_runs():
        runs = []
        i = 0
        while i < n:
            if ay[i] <= base_u + thr:
                i += 1
                continue
            run = [i]
            lows = 0
            j = i + 1
            ended = False
            while j < n:
                if ay[j] > base_u + thr:
                    run.append(j)
                    lows = 0
                else:
                    lows += 1
                    if lows > 2:
                        ended = True
                        break
                    run.append(j)
                j += 1
            elev = [k for k in run if ay[k] > base_u + thr]
            if len(elev) >= 3 and (at[elev[-1]] - at[elev[0]]) >= 2.0:
                runs.append((run, elev))
            if not ended:
                break  # elevation runs to the end: step or rise
            i = j
        return runs

    spike_runs = find_spike_runs()
    for ri, (run, elev) in enumerate(spike_runs):
        first_e = elev[0]
        peak_e = max(elev, key=lambda k: ay[k])
        peak_exc = ay[peak_e] - base_u
        after = [k for k in range(run[-1] + 1, min(n, run[-1] + 6))]
        ret_ok = False
        if len(after) >= 3:
            ret_med = median([ay[k] for k in after])
            ret_ok = ret_med <= base_u + max(thr, 0.65 * peak_exc)
        if not ret_ok:
            break  # the main change (step/rise), not a spike
        mono_decay = True
        for a, b in zip(elev, elev[1:]):
            if ay[b] > ay[a] + 0.05:
                mono_decay = False
                break
        peak_pos = elev.index(peak_e)
        if mono_decay and peak_pos <= 1:
            continue  # restart transient, keep looking
        pre_run = [k for k in range(n) if at[k] < at[first_e]]
        post_run = [k for k in range(n) if at[k] >= at[first_e]]
        confirmed_spike = (
            len(pre_run) >= 6 and len(post_run) >= 7
            and (at[pre_run[-1]] - at[pre_run[0]] >= 10.0
                 if len(pre_run) > 1 else False)
            and (at[post_run[-1]] - at[post_run[0]] >= 14.0
                 if len(post_run) > 1 else False))
        if confirmed_spike:
            prev = first_e - 1
            onset_spike = 0.5 * (at[prev] + at[first_e]) if prev >= 0 \
                else at[first_e]
            return "spike_recovery", onset_spike
        if ri == len(spike_runs) - 1:
            # A change-like elevation that cannot be confirmed, and
            # nothing follows it.
            return "insufficient_data", None

    if cross < 0 or dmax < thr:
        return "no_change", None

    # Onset window: last window at/below baseline before the crossing.
    pre_w = cross - 1
    # First elevated active reading at/after the crossing window.
    def onset_midpoint():
        # Last active reading at or below base+thr before the first
        # elevated reading near the crossing.
        start_t = wtimes[pre_w] if pre_w >= 0 else at[0]
        cand = None
        for i in range(n):
            if at[i] >= start_t and ay[i] > base_u + thr:
                cand = i
                break
        if cand is None:
            return wtimes[cross]
        prev = cand - 1
        while prev >= 0 and ay[prev] > base_u + thr:
            prev -= 1
        if prev < 0:
            return at[cand]
        return 0.5 * (at[prev] + at[cand])

    # Fallback for a wide elevation the run detector could not form
    # (elevated readings too sparse to link): level returns near
    # baseline by the end. Only when no run was found at all, so a
    # run already judged a transient cannot be relabelled a spike.
    peak_i = max(range(len(wins)), key=lambda i: wmed[i])
    if not spike_runs and d_end < max(thr, 0.65 * dmax) and peak_i < len(wins) - 1:
        # Elevation must be multi-reading and multi-day.
        elev = [i for i in range(n) if ay[i] > base_u + thr
                and at[i] >= (wtimes[pre_w] if pre_w >= 0 else at[0])]
        if len(elev) >= 3 and (at[elev[-1]] - at[elev[0]]) >= 2.0:
            return "spike_recovery", onset_midpoint()
        if d_end < thr:
            return "no_change", None
        # Fell back most of the way but the elevation was brief: transient.
        return "no_change", None

    if d_end < thr:
        return "no_change", None

    # Confirmed-change support around the estimated onset.
    onset = onset_midpoint()
    pre = [i for i in range(n) if at[i] < onset]
    post = [i for i in range(n) if at[i] >= onset]
    confirmed = (len(pre) >= 6 and len(post) >= 7
                 and (at[pre[-1]] - at[pre[0]] >= 10.0 if len(pre) > 1 else False)
                 and (at[post[-1]] - at[post[0]] >= 14.0 if len(post) > 1 else False))

    # Step vs sustained rise: does the level keep climbing well after the
    # transition, or settle at the new plateau?
    post_times = [at[i] for i in post]
    if post_times:
        q1_t = onset + 0.25 * (at[-1] - onset)
        early_post = [ay[i] for i in post if at[i] <= q1_t]
        u_early = median(early_post) if early_post else end_u
    else:
        u_early = end_u
    still_rising = (end_u - u_early) > 0.35 * max(d_end, 0.0)

    if not still_rising:
        # The level settled: a step if the transition was abrupt, else
        # a slow drift (or a slow ramp) -- decided by the kink test
        # below instead.
        lo = max(0, cross - 2)
        hi = min(len(wins) - 1, cross + 2)
        jump = 0.0
        for i in range(lo, hi):
            jump = max(jump, wmed[i + 1] - wmed[i])
        if jump >= 0.3 * d_end:
            if not confirmed:
                return "insufficient_data", None
            return "step_stable", onset
        if d_end >= 2.0 * thr:
            # Gradual but large: a ramped step, not drift.
            if not confirmed:
                return "insufficient_data", None
            return "step_stable", onset
        # Small gradual excursion: fall through to the kink test.

    # Keeps rising: rise with a kink, or plain drift with no kink?
    pre_wins = [(wtimes[i], wmed[i]) for i in range(len(wins))
                if wtimes[i] < wtimes[cross]]
    post_wins = [(wtimes[i], wmed[i]) for i in range(len(wins))
                 if wtimes[i] >= wtimes[cross]]
    slope_pre, _ = linfit([p[0] for p in pre_wins], [p[1] for p in pre_wins]) \
        if len(pre_wins) >= 2 else (0.0, 0.0)
    slope_post, icept_post = linfit([p[0] for p in post_wins],
                                    [p[1] for p in post_wins]) \
        if len(post_wins) >= 2 else (0.0, 0.0)
    # Slopes are on log-levels per day; compare in linear space via the
    # fitted upper level at the crossing.
    if slope_post <= 3.0 * max(slope_pre, 0.0) and slope_post <= 0.002:
        return "no_change", None
    # Onset of a rise: the earlier of (a) a linear extrapolation of the
    # rising level back to the early baseline and (b) the midpoint between
    # the last baseline reading and the first elevated reading near the
    # crossing. The fit is taken as the latest crossing over growing
    # prefixes of the rise, so a second stage cannot drag it early; the
    # midpoint overshoots late when the rise is slow; the earlier of the
    # two stays near the true departure either way.
    xs = [p[0] for p in post_wins]
    ys = [math.exp(p[1]) for p in post_wins]
    onset_fit = onset
    for m in range(4, len(xs) + 1):
        b, a = linfit(xs[:m], ys[:m])
        if b > 1e-9:
            c = (math.exp(base_u) - a) / b
            if c > onset_fit:
                onset_fit = c
    onset_rise = min(onset_fit, onset)
    onset_rise = min(max(onset_rise, at[0]), wtimes[cross])
    if not confirmed:
        # Re-check confirmation with the rise onset.
        pre = [i for i in range(n) if at[i] < onset_rise]
        post = [i for i in range(n) if at[i] >= onset_rise]
        confirmed = (len(pre) >= 6 and len(post) >= 7
                     and (at[pre[-1]] - at[pre[0]] >= 10.0 if len(pre) > 1 else False)
                     and (at[post[-1]] - at[post[0]] >= 14.0 if len(post) > 1 else False))
        if not confirmed:
            return "insufficient_data", None
    return "sustained_rise", onset_rise


def solve_case(data):
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    pairs = sorted(zip(t, v))
    t = [p[0] for p in pairs]
    v = [p[1] for p in pairs]
    label, onset = classify(t, v)
    if label in CHANGES:
        if onset is None:
            onset = t[len(t) // 2]
        onset = min(max(float(onset), t[0]), t[-1])
        onset = round(onset, 4)
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as f:
            data = json.load(f)
        ans = solve_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(ans) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
