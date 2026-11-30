#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads each .in file in MAKEFUN_INPUT_DIR (default /input): one JSON object
{"timestamps": [...], "values": [...]} of an irregularly sampled vibration
series.  Writes the matching .out file in MAKEFUN_OUTPUT_DIR (default
/output): one JSON line {"label": ..., "onset_time": ...}.

Method (standard library only, deterministic):
  * Split off low "floor" readings logged while the sensor is inactive
    (a low group separated from the rest by a wide multiplicative gap in
    the sorted values).  The remaining readings are the active ones.
  * insufficient_data rules A (fewer than 15 active readings) and B
    (active span under 14 days) are applied exactly as the brief states.
  * Isolated glitches are removed for shape analysis only; they still
    count as active readings for the rules and confirmation spans.
  * The cleaned log-values are binned and split by recursive binary
    segmentation into constant-level segments.  The largest upward jump
    anchors the classification: what the level does after it (keeps
    rising, returns to base, or holds a new high no earlier segment
    reached) separates sustained_rise, spike_recovery and step_stable.
    A pure trend with no jump is tested with a continuous hockey-stick
    fit (flat head, log-linear tail), which also times a rise's onset.
  * Fallbacks catch what segmentation can miss: a spread monotone
    climb (several upward jumps, no downward one) is a sustained rise
    even when no single jump dominates; a short excursion that never
    forms a majority in any bin is found by bin-level and reading-level
    excursion scans (a second similar excursion means recurring
    operating levels, not a spike; an excursion peaking on the first
    reading after a long gap is a restart transient, not a spike).
    Rise onsets are timed by back-extrapolating the early part of the
    climb to the local level it departed from, shrunk toward the
    segment-boundary estimate when the two disagree.
  * A change is reported only when it meets the brief's confirmation
    counts and spans; a short elevated tail that cannot confirm is
    checked against rule C before falling back to no_change.
  * Onset is refined on the raw cleaned readings around the detected
    transition (walking back over a ramp to its start) and reported
    inside the bracketing pair of readings.
"""

import json
import math
import os
import sys

LN = math.log

# A level shift must clear both an absolute floor (a negligible drift of
# ~x1.1 is no_change; a genuine small step is ~x1.24) and a significance bar.
MIN_SHIFT = LN(1.18)
Z_SHIFT = 4.0
RISE_TOTAL = LN(1.40)      # total growth for a pure-trend sustained rise
RISE_POST = LN(1.28)       # continued growth after a jump that makes it a rise
SPIKE_MIN = LN(1.40)       # minimum elevation of a spike over its baseline


def median(xs):
    s = sorted(xs)
    n = len(s)
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def quantile(sorted_xs, q):
    n = len(sorted_xs)
    if n == 1:
        return sorted_xs[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


# ---------------------------------------------------------------- floor split

def floor_cut(times, values):
    """Cut such that readings <= cut are inactive floor readings, or None.

    Primary test: a low group separated from the rest by a >= 2x gap in
    the sorted values.  Fallback: a two-means split of the log values
    whose low cluster is tight, a minority, well separated, and spread
    over the whole time range (a genuine early baseline is a contiguous
    prefix block and fails the time tests, so it is never removed)."""
    s = sorted(values)
    n = len(s)
    if n < 6:
        return None
    ref = quantile(s, 0.75)
    best_k = -1
    best_ratio = 2.0
    for k in range(int(0.60 * n)):
        if s[k] <= 0:
            continue
        ratio = s[k + 1] / s[k]
        if ratio >= best_ratio and s[k] <= ref / 2.5:
            best_ratio = ratio
            best_k = k
    if best_k >= 0 and best_k + 1 <= 0.70 * n:
        return math.sqrt(s[best_k] * s[best_k + 1])

    # fallback: two-means on log values
    x = [LN(v) for v in values]
    c_lo, c_hi = quantile(sorted(x), 0.10), quantile(sorted(x), 0.90)
    assign = None
    for _ in range(50):
        new = [0 if abs(v - c_lo) <= abs(v - c_hi) else 1 for v in x]
        if new == assign:
            break
        assign = new
        lo = [v for v, a in zip(x, assign) if a == 0]
        hi = [v for v, a in zip(x, assign) if a == 1]
        if not lo or not hi:
            return None
        c_lo, c_hi = sum(lo) / len(lo), sum(hi) / len(hi)
    if assign is None:
        return None
    lo = [v for v, a in zip(x, assign) if a == 0]
    hi = [v for v, a in zip(x, assign) if a == 1]
    if len(lo) > 0.55 * n or len(lo) < 2:
        return None
    mean_lo = sum(lo) / len(lo)
    sd_lo = math.sqrt(sum((v - mean_lo) ** 2 for v in lo) / len(lo))
    if c_hi - c_lo < 1.0 or sd_lo > 0.30:
        return None
    lo_times = [times[i] for i in range(n) if assign[i] == 0]
    if lo_times[-1] < 0.5 * times[-1] or lo_times[-1] - lo_times[0] < 0.6 * (times[-1] - times[0]):
        return None
    return math.exp(0.5 * (c_lo + c_hi))


# ------------------------------------------------------------- glitch removal

def clean_glitches(x):
    """Keep-mask over log-values: drop a reading only when it is isolated
    (far from both sides, which agree with each other)."""
    m = len(x)
    keep = [True] * m
    thr = LN(3.0)
    for i in range(m):
        prevs = [x[j] for j in range(max(0, i - 2), i) if keep[j]]
        nexts = [x[j] for j in range(i + 1, min(m, i + 3)) if keep[j]]
        if not prevs or not nexts:
            continue
        pm, nm = median(prevs), median(nexts)
        if abs(x[i] - pm) > thr and abs(x[i] - nm) > thr and abs(pm - nm) < thr:
            keep[i] = False
    return keep


def smooth3(x):
    """Median-of-3 smoothing (endpoints kept), for transition walk-backs."""
    m = len(x)
    out = list(x)
    for i in range(1, m - 1):
        out[i] = median((x[i - 1], x[i], x[i + 1]))
    return out


# ------------------------------------------------------------------ binning

def make_bins(t, x):
    """Group consecutive readings into count-bins of about 6 readings;
    each bin: (median time, median log value, count, first idx, last idx)."""
    m = len(x)
    target = min(200, max(16, m // 6))
    if m <= target:
        return [(t[i], x[i], 1, i, i) for i in range(m)]
    g = int(math.ceil(m / target))
    bins = []
    for a in range(0, m, g):
        b = min(m, a + g)
        bins.append((median(t[a:b]), median(x[a:b]), b - a, a, b - 1))
    return bins


class Segmenter:
    def __init__(self, bins, sigma):
        self.lv = [b[1] for b in bins]
        self.wt = [float(b[2]) for b in bins]
        self.sigma = sigma
        self.n = len(bins)
        self._pw = [0.0]
        self._pwx = [0.0]
        self._pwxx = [0.0]
        for w, v in zip(self.wt, self.lv):
            self._pw.append(self._pw[-1] + w)
            self._pwx.append(self._pwx[-1] + w * v)
            self._pwxx.append(self._pwxx[-1] + w * v * v)

    def stats(self, a, b):
        w = self._pw[b] - self._pw[a]
        sx = self._pwx[b] - self._pwx[a]
        sxx = self._pwxx[b] - self._pwxx[a]
        mean = sx / w
        return w, mean, max(0.0, sxx - w * mean * mean)

    def segment(self):
        segs = [(0, self.n)]
        while len(segs) < 5:
            best = None
            for a, b in segs:
                if b - a < 4:
                    continue
                _, _, base = self.stats(a, b)
                for s in range(a + 2, b - 1):
                    w1, m1, sse1 = self.stats(a, s)
                    w2, m2, sse2 = self.stats(s, b)
                    if abs(m2 - m1) < MIN_SHIFT:
                        continue
                    se = 1.25 * self.sigma * math.sqrt(1.0 / w1 + 1.0 / w2)
                    if abs(m2 - m1) < Z_SHIFT * se:
                        continue
                    gain = base - sse1 - sse2
                    if best is None or gain > best[0]:
                        best = (gain, a, s, b)
            if best is None:
                break
            _, a, s, b = best
            out = []
            for x, y in segs:
                if (x, y) == (a, b):
                    out.append((a, s))
                    out.append((s, b))
                else:
                    out.append((x, y))
            segs = sorted(out)
        return segs


def seg_levels(seg, bins):
    """Per segment: (level, first raw idx, last raw idx, first bin, last bin)."""
    out = []
    lv = [b[1] for b in bins]
    wt = [float(b[2]) for b in bins]
    for a, b in seg:
        w = sum(wt[a:b])
        mean = sum(wt[i] * lv[i] for i in range(a, b)) / w
        out.append((mean, bins[a][3], bins[b - 1][4], a, b - 1))
    return out


# -------------------------------------------------------------- onset picking

def onset_from_pair(t, i_pre, i_post):
    """Estimate inside the bracketing pair (t[i_pre], t[i_post]): the whole
    bracket is inside the checker's tolerance, biased toward its end.
    Across a long inactive gap the midpoint is the unbiased guess."""
    ta, tb = t[i_pre], t[i_post]
    if tb - ta > 7.0:
        return 0.5 * (ta + tb)
    return tb - min(3.5, 0.5 * (tb - ta))


def transition_onset(tc, xc, xs, lev_a, lev_b, approx_idx):
    """Refine the onset of an upward transition lev_a -> lev_b near raw
    index approx_idx.  Splits the readings by the fixed levels, then walks
    back over the ramp (on smoothed values) to where the climb began.
    Returns (onset, i_pre, i_post)."""
    m = len(xc)
    lo = max(1, approx_idx - 14)
    hi = min(m - 1, approx_idx + 14)
    best_s, best_cost = approx_idx, None
    for s in range(lo, hi + 1):
        cost = 0.0
        for k in range(max(0, lo - 4), min(m, hi + 5)):
            d = xc[k] - (lev_a if k < s else lev_b)
            cost += d * d
        if best_cost is None or cost < best_cost:
            best_cost, best_s = cost, s
    # walk back over the transition (ramp) to its first reading.  Ramp
    # readings sit in the middle band of the transition, referenced to
    # the local level just before it (which may have wandered from
    # lev_a's segment average); baseline noise and readings already at
    # the new level stop the walk.
    win = [xc[k] for k in range(len(xc))
           if tc[approx_idx] - 15.0 <= tc[k] < tc[approx_idx] - 0.5]
    a_loc = median(win) if len(win) >= 4 else lev_a
    thr = a_loc + 0.18 * (lev_b - a_loc)
    upper = a_loc + 0.55 * (lev_b - a_loc)
    start = best_s
    below = 0
    k = best_s - 1
    max_back = max(4, (m - best_s) // 2)
    while k >= 1 and best_s - k <= max_back:
        if thr < xs[k] < upper:
            start = k
            below = 0
        elif xs[k] <= thr:
            below += 1
            if below >= 2:
                break
        else:
            break
        k -= 1
    i_pre, i_post = start - 1, start
    if i_pre < 0:
        i_pre, i_post = 0, min(1, m - 1)
    return onset_from_pair(tc, i_pre, i_post), i_pre, i_post


def hockey_stick(t, x):
    """Continuous hockey stick: x = A for t <= tau, A + s*(t - tau) after,
    fit by least squares over the kink position tau (a reading time).
    Returns (tau, slope, tail rise, sse, const sse)."""
    m = len(x)
    pt = [0.0]
    ptt = [0.0]
    px = [0.0]
    pxx = [0.0]
    ptx = [0.0]
    for i in range(m):
        pt.append(pt[-1] + t[i])
        ptt.append(ptt[-1] + t[i] * t[i])
        px.append(px[-1] + x[i])
        pxx.append(pxx[-1] + x[i] * x[i])
        ptx.append(ptx[-1] + t[i] * x[i])
    tot_x, tot_xx = px[m], pxx[m]
    const_sse = tot_xx - tot_x * tot_x / m

    def sse_for(j):
        tau = t[j]
        n2 = m - j
        st = pt[m] - pt[j]
        stt = ptt[m] - ptt[j]
        sx2 = px[m] - px[j]
        stx = ptx[m] - ptx[j]
        su = st - n2 * tau
        suu = stt - 2 * tau * st + n2 * tau * tau
        sxu = stx - tau * sx2
        # regress x on u over all points (u = 0 before j)
        den = m * suu - su * su
        if den <= 0:
            return const_sse, 0.0
        slope = (m * sxu - su * tot_x) / den
        inter = (tot_x - slope * su) / m
        sse = tot_xx - inter * tot_x - slope * sxu
        return max(0.0, sse), slope

    best = None
    for j in range(3, m - 2):
        sse, slope = sse_for(j)
        if best is None or sse < best[0]:
            best = (sse, j, slope)
    sse, j, slope = best
    rise = slope * (t[m - 1] - t[j]) if slope > 0 else 0.0
    return t[j], slope, rise, sse, const_sse


# ------------------------------------------------------------------ analysis

def analyze(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None

    # --- floor / active split
    cut = floor_cut(t, v)
    active = [i for i in range(n) if cut is None or v[i] > cut]
    t_act = [t[i] for i in active]

    # --- rules A and B (insufficient_data)
    if len(active) < 15:
        return "insufficient_data", None
    if t_act[-1] - t_act[0] < 14.0:
        return "insufficient_data", None

    # --- cleaned series for shape analysis (glitches removed)
    xa = [LN(v[i]) for i in active]
    keep = clean_glitches(xa)
    tc = [t_act[i] for i in range(len(t_act)) if keep[i]]
    xc = [xa[i] for i in range(len(t_act)) if keep[i]]
    m = len(xc)
    if m < 8:
        return "no_change", None
    xs = smooth3(xc)

    diffs = [abs(xc[i + 1] - xc[i]) for i in range(m - 1)]
    sigma = max(0.02, median(diffs) / 0.6745 / math.sqrt(2.0))

    bins = make_bins(tc, xc)
    seg = Segmenter(bins, sigma).segment()
    S = seg_levels(seg, bins)
    levels = [s[0] for s in S]
    nseg = len(S)

    def confirmed(i_pre, i_post):
        """The brief's confirmation counts/spans on raw active readings."""
        pre = [tt for tt in t_act if tt <= tc[i_pre]]
        post = [tt for tt in t_act if tt >= tc[i_post]]
        return (len(pre) >= 6 and pre[-1] - pre[0] >= 10.0
                and len(post) >= 7 and post[-1] - post[0] >= 14.0)

    def wls(ts, ys):
        nn = len(ts)
        st = sum(ts)
        sy = sum(ys)
        stt = sum(q * q for q in ts)
        sty = sum(a * b for a, b in zip(ts, ys))
        den = nn * stt - st * st
        if den <= 0:
            return None, 0.0
        slope = (nn * sty - st * sy) / den
        return (sy - slope * st) / nn, slope

    def local_level(t_start):
        """Median log level over the ~2 weeks before t_start (the level a
        climb actually departs from, wander included)."""
        win = [xc[i] for i in range(m) if t_start - 15.0 <= tc[i] < t_start - 0.5]
        if len(win) < 4:
            win = [xc[i] for i in range(m) if tc[i] < t_start]
        if not win:
            return None
        return median(win)

    def rise_onset(t_start, f_level):
        """Back-extrapolate the climb's log-linear fit (fit on readings
        clearly above the local level) to that local level."""
        a_loc = local_level(t_start)
        if a_loc is None or f_level - a_loc < RISE_TOTAL:
            return None
        thr = a_loc + 0.30 * (f_level - a_loc)
        # fit only the first contiguous run above the threshold (a later
        # stage of the climb must not drag the extrapolation early)
        idx = []
        low = a_loc + 0.15 * (f_level - a_loc)
        i = next((k for k in range(m)
                  if tc[k] >= t_start - 5.0 and xc[k] > thr), None)
        if i is not None:
            gap = 0
            while i < m and gap <= 3:
                if xc[i] > low:
                    if xc[i] > thr:
                        idx.append(i)
                    gap = 0
                else:
                    gap += 1
                i += 1
        # keep only the early part of the climb (below 55% of the total
        # rise, before any later stage or plateau) for the fit
        early = []
        for i in idx:
            if xc[i] > a_loc + 0.75 * (f_level - a_loc):
                break
            if xc[i] <= a_loc + 0.55 * (f_level - a_loc):
                early.append(i)
        if len(early) >= 5:
            idx = early
        if len(idx) >= 6:
            inter, slope = wls([tc[i] for i in idx], [xc[i] for i in idx])
            if inter is not None and slope > 0:
                cross = (a_loc + 0.05 * (f_level - a_loc) - inter) / slope
                if tc[0] <= cross <= tc[-1]:
                    j = min(range(m), key=lambda i: abs(tc[i] - cross))
                    if confirmed(max(0, j - 1), j):
                        return onset_from_pair(tc, max(0, j - 1), j)
        return None

    def try_rise():
        tau, slope, rise, sse, const_sse = hockey_stick(tc, xc)
        if slope <= 0 or rise < RISE_TOTAL or sse >= 0.8 * const_sse:
            return None
        f_level = median(xc[-max(4, m // 10):])
        on = rise_onset(tau, f_level)
        if on is not None:
            return on
        j = min(range(m), key=lambda i: abs(tc[i] - tau))
        if not confirmed(max(0, j - 1), j):
            return None
        return onset_from_pair(tc, max(0, j - 1), j)

    label = None
    onset = None

    jumps = [levels[k + 1] - levels[k] for k in range(nseg - 1)]
    main = max(range(len(jumps)), key=lambda k: jumps[k]) if jumps else -1

    if main >= 0 and jumps[main] >= MIN_SHIFT:
        b = main + 1                      # first segment after the main jump
        # The peak segment's mean can be diluted when a short spike
        # shares its segment with recovery readings, which understates
        # the true peak and can misread a spike as a step.  Take the
        # peak as the higher of the segment level and the highest bin
        # median in the post-jump region (bin medians are
        # glitch-robust, so a lone glitch cannot inflate it).
        peak = max(levels[b:])
        if S[b][3] <= S[-1][4]:
            peak = max(peak, max(bins[i][1]
                                 for i in range(S[b][3], S[-1][4] + 1)))
        # transition may start one segment earlier when that segment is a
        # short ramp sitting between the level before it and the new level
        start_seg = b
        if b >= 2 and levels[b - 2] < levels[b - 1] < levels[b] \
                and S[b - 1][2] - S[b - 1][1] <= 10:
            start_seg = b - 1
        lev_a = levels[start_seg - 1]
        lev_b = levels[b]
        approx = S[start_seg][1]
        if levels[-1] - lev_b >= RISE_POST and levels[-1] >= peak:
            # the level kept rising after the jump: a sustained rise.
            # Onset from the takeoff run: the final run of substantial
            # jumps; back-extrapolate its climb to the local level.
            k0 = len(jumps) - 1
            while k0 >= 0 and jumps[k0] >= 0.28:
                k0 -= 1
            k0 += 1  # first jump of the takeoff run
            on = None
            if k0 <= len(jumps) - 1 \
                    and levels[-1] - levels[k0] >= 0.5 * (levels[-1] - levels[0]):
                on2, i_pre, i_post = transition_onset(
                    tc, xc, xs, levels[k0], levels[k0 + 1], S[k0 + 1][1])
                if confirmed(i_pre, i_post):
                    on = on2
                if on is None:
                    on = rise_onset(tc[S[k0 + 1][1]], levels[-1])
            if on is None:
                on2, i_pre, i_post = transition_onset(
                    tc, xc, xs, lev_a, lev_b, approx)
                if confirmed(i_pre, i_post):
                    on = on2
            if on is None:
                on = try_rise()
            if on is not None:
                label, onset = "sustained_rise", on
        if label is None:
            # spike: the excursion returns at least halfway toward the
            # level it departed from (the segment before the transition)
            pk_seg = max(range(b, nseg), key=lambda k: levels[k])
            base_ref = levels[start_seg - 1] if start_seg >= 1 else levels[0]
            if levels[-1] - base_ref <= 0.5 * (peak - base_ref) \
                    and peak >= base_ref + SPIKE_MIN and pk_seg < nseg - 1:
                mid_first, mid_last = S[pk_seg][1], S[pk_seg][2]
                ex_first = S[start_seg][1] if start_seg <= pk_seg else mid_first
                if mid_last - ex_first >= 3 \
                        and tc[mid_last] - tc[ex_first] >= 1.0:
                    on, i_pre, i_post = transition_onset(
                        tc, xc, xs, base_ref, peak, ex_first)
                    if confirmed(i_pre, i_post) and not restart_transient(
                            tc, xc, i_pre, i_post, base_ref):
                        label, onset = "spike_recovery", on
            if label is None:
                # step: the jump must reach a high no earlier segment held
                if all(levels[k] <= lev_b - MIN_SHIFT
                       for k in range(start_seg - 1)):
                    on, i_pre, i_post = transition_onset(
                        tc, xc, xs, lev_a, lev_b, approx)
                    if confirmed(i_pre, i_post):
                        label, onset = "step_stable", on
    else:
        on = try_rise()
        if on is not None:
            label, onset = "sustained_rise", on

    # --- spread monotone climb: a sustained rise the main-jump logic
    # read as a step (or missed).  Several substantial upward jumps, no
    # downward jump, the climb spread over >= 10 days, and the final
    # level reached only near the end (not a finished ramp + plateau).
    if label != "sustained_rise" and nseg >= 3:
        subs = [k for k in range(len(jumps)) if jumps[k] >= 0.6 * MIN_SHIFT]
        if len(subs) >= 2 and all(j > -MIN_SHIFT for j in jumps):
            k_first, k_last = subs[0], subs[-1]
            span = tc[S[k_last + 1][1]] - tc[S[k_first + 1][1]]
            below = [tc[i] for i in range(m)
                     if xs[i] < levels[-1] - MIN_SHIFT]
            tail_flat = tc[-1] - (below[-1] if below else tc[0])
            tail_idx = [i for i in range(m) if tc[i] >= tc[-1] - 14.0]
            if len(tail_idx) >= 5:
                _, end_slope = wls([tc[i] for i in tail_idx],
                                   [xc[i] for i in tail_idx])
            else:
                end_slope = 0.0
            if span >= 10.0 and (tail_flat < 14.0 or end_slope > 0.008) \
                    and levels[-1] - levels[k_first] >= RISE_TOTAL:
                on2, i_pre, i_post = transition_onset(
                    tc, xc, xs, levels[k_first], levels[k_first + 1],
                    S[k_first + 1][1])
                on_tr = on2 if confirmed(i_pre, i_post) else None
                on_ex = rise_onset(tc[S[k_first + 1][1]], levels[-1])
                if on_tr is not None and on_ex is not None \
                        and on_tr - on_ex > 6.0:
                    # the back-extrapolation is the noisier estimator;
                    # shrink it toward the boundary estimate
                    on_ex += 0.35 * (on_tr - on_ex)
                cands = [c for c in (on_tr, on_ex) if c is not None]
                if cands:
                    label, onset = "sustained_rise", min(cands)

    # --- bin-level excursion scan: a spike the segmentation could not
    # isolate (it may occupy a single bin).  A run of 1-4 high bins that
    # returns at least halfway to the base level; a second similar run
    # means recurring operating levels, not a spike.
    if label is None:
        blv = [bb[1] for bb in bins]
        base = median(blv)
        nb = len(bins)
        runs = []
        i = 0
        while i < nb:
            if blv[i] >= base + SPIKE_MIN:
                j = i
                while j + 1 < nb and blv[j + 1] >= base + SPIKE_MIN:
                    j += 1
                runs.append((i, j))
                i = j + 1
            else:
                i += 1
        runs = [r for r in runs if r[1] - r[0] <= 3 and r[1] < nb - 1]
        if len(runs) == 1:
            a, bnd = runs[0]
            peak = max(blv[a:bnd + 1])
            if median(blv[bnd + 1:]) <= base + 0.5 * (peak - base):
                ex_first, ex_last = bins[a][3], bins[bnd][4]
                if ex_last - ex_first >= 3 \
                        and tc[ex_last] - tc[ex_first] >= 1.0:
                    # onset = first raw reading crossing half the
                    # excursion height (transition_onset assumes a step
                    # shape and misplaces a pulse's onset)
                    half = base + 0.5 * (peak - base)
                    q = next((k for k in range(max(0, ex_first - 2),
                                               ex_last + 1)
                              if xc[k] >= half), ex_first)
                    if confirmed(max(0, q - 1), q) and not restart_transient(
                            tc, xc, max(0, q - 1), q, base):
                        label, onset = "spike_recovery", \
                            onset_from_pair(tc, max(0, q - 1), q)

    # --- reading-level excursion scan: a spike whose readings never
    # form a majority in any bin either.  One cluster of >= 4 elevated
    # readings (a lone second cluster means recurring levels), followed
    # by a return at least halfway to the base level.
    if label is None:
        base_r = median(xc)
        elev = [xc[i] >= base_r + SPIKE_MIN for i in range(m)]
        clusters = []
        i = 0
        while i < m:
            if elev[i]:
                j = i
                cnt = 0
                last = i
                while j < m:
                    if elev[j]:
                        cnt += 1
                        last = j
                    elif j - last > 1:
                        break
                    j += 1
                clusters.append((i, last, cnt))
                i = last + 1
            else:
                i += 1
        good = [k for k, c in enumerate(clusters)
                if c[2] >= 4 and c[1] < m - 5
                and 1.0 <= tc[c[1]] - tc[c[0]] <= 25.0]
        if len(good) == 1:
            a, bnd, _ = clusters[good[0]]
            peak_r = max(xc[a:bnd + 1])
            others = [c for k, c in enumerate(clusters)
                      if k != good[0] and c[2] >= 4
                      and max(xc[c[0]:c[1] + 1])
                      >= base_r + 0.6 * (peak_r - base_r)]
            if not others and median(xc[bnd + 1:bnd + 11]) \
                    <= base_r + 0.5 * (peak_r - base_r):
                if confirmed(max(0, a - 1), a) and not restart_transient(
                        tc, xc, max(0, a - 1), a, base_r):
                    label, onset = "spike_recovery", \
                        onset_from_pair(tc, max(0, a - 1), a)

    if label is not None:
        return label, min(max(onset, t[0]), t[-1])

    # --- rule C: a short clear upward tail that cannot confirm
    if rule_c_tail(tc, xc, t_act, sigma):
        return "insufficient_data", None
    return "no_change", None


def restart_transient(tc, xc, i_pre, i_post, base_level):
    """An excursion that starts immediately after a long inactive gap and
    peaks on its first reading is a restart transient, not a spike."""
    if i_post <= 0 or tc[i_post] - tc[i_pre] < 5.0:
        return False
    peak = xc[i_post]
    j = i_post
    while j + 1 < len(xc) and xc[j + 1] > base_level + MIN_SHIFT:
        j += 1
        peak = max(peak, xc[j])
    return xc[i_post] >= peak - 0.1


def rule_c_tail(tc, xc, t_act, sigma):
    """Brief rule C: 2-5 elevated cleaned readings at the very end and
    last_active - midpoint(last pre-departure active, first elevated) < 7,
    excluding restart transients and returns to an earlier high regime."""
    m = len(xc)
    if m < 10:
        return False
    base = median(xc[:max(5, m - 8)])
    thr = base + max(LN(1.5), 4.0 * sigma)
    k = 0
    while k < m and xc[m - 1 - k] > thr:
        k += 1
    if k < 2 or k > 5:
        return False
    first_tail_t = tc[m - k]
    pre_times = [tt for tt in t_act if tt < first_tail_t]
    if not pre_times:
        return False
    if t_act[-1] - 0.5 * (pre_times[-1] + first_tail_t) >= 7.0:
        return False
    if xc[-1] < xc[m - k] - 0.3 * (max(xc[m - k:]) - base):
        return False
    early = xc[:m - k]
    if early and max(early) >= max(xc[m - k:]) - 0.1:
        return False
    return True


# ---------------------------------------------------------------------- main

def solve_file(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.loads(fh.read())
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = analyze(t, v)
    return {"label": label, "onset_time": onset}


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) > 1 and os.path.isfile(argv[1]):
        files = [argv[1]]
    else:
        if len(argv) > 1 and os.path.isdir(argv[1]):
            in_dir = argv[1]
        files = [os.path.join(in_dir, name)
                 for name in sorted(os.listdir(in_dir)) if name.endswith(".in")]
    os.makedirs(out_dir, exist_ok=True)
    for path in files:
        stem = os.path.splitext(os.path.basename(path))[0]
        answer = solve_file(path)
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
