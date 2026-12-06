"""Self-management behaviour metrics, computed alike on real logs and simulator runs.

A trace is a CGM grid plus the logged carbohydrate, bolus and basal events. Every
metric reads the log, never the truth, because a real record holds nothing else.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

DAY_SPLIT_H = 4.0
MERGE_GAP_MIN = 15.0
HYPO_TX_CGM = 75.0
MEAL_BOLUS_WINDOW_MIN = (-45.0, 90.0)
CORRECTION_CARB_WINDOW_MIN = (-90.0, 45.0)
CGM_LOOKBACK_MIN = 15.0

# A pump's bolus wizard shapes these logs, so BY_MODALITY metrics match within modality.
POOLED = (
    "carbs_g_per_day", "meals_per_day", "meal_g_p10", "meal_g_p50", "meal_g_p90",
    "meal_big_ge60g_frac", "meal_frac_00_06", "meal_frac_21_24", "first_meal_h_median",
    "last_meal_h_median", "first_meal_h_sd", "eat_gap_h_median", "carbs_per_day_cv",
    "weekend_over_weekday_carbs",
)
BY_MODALITY = (
    "eat_occasions_per_day", "hypo_tx_per_day", "hypo_tx_share_of_carbs",
    "meal_small_lt15g_frac", "hypo_tx_g_median", "meal_ge15g_bolused_frac",
    "bolus_before_meal_frac", "bolus_offset_iqr_min", "boluses_per_day",
    "corrections_per_day", "correction_cgm_median", "correction_u_median",
    "bolus_u_median", "bolus_u_per_day", "low_treated_frac", "low_tx_latency_min_median",
    "low_tx_g_first30_median", "high_bolused_frac", "high_bolus_latency_min_median",
    "bolus_u_integer_frac",
)
MDI_ONLY = (
    "basal_per_day", "basal_u_cv", "basal_hour_circ_sd_h", "basal_share_of_tdd",
    "basal_bedtime_frac",
)
# Outcomes the dynamics decide as much as behaviour; reported, never fitted.
OUTCOME = ("lows_per_week", "highs250_per_week", "ctx_mean_bg", "ctx_cv", "ctx_tir",
           "ctx_tbr", "ctx_tar")


@dataclass
class Trace:
    t_min: np.ndarray
    cgm: np.ndarray
    tod_offset_min: float
    carbs: list = field(default_factory=list)
    bolus: list = field(default_factory=list)
    basal: list = field(default_factory=list)
    weekend_fn: Optional[Callable[[int], bool]] = None


def local_h(tr: Trace, t: float) -> float:
    return ((t + tr.tod_offset_min) / 60.0) % 24.0


def day_key(tr: Trace, t: float) -> int:
    return int(((t + tr.tod_offset_min) / 60.0 - DAY_SPLIT_H) // 24)


def merge(events: list, gap: float = MERGE_GAP_MIN) -> list:
    """Fold events closer than ``gap`` minutes into the first; carbs keep a gram-weighted GI."""
    out: list = []
    for e in sorted(events):
        if out and e[0] - out[-1][0] <= gap:
            prev: tuple = tuple(out[-1])
            if len(e) == 3:
                g = prev[1] + e[1]
                gi = np.nansum([prev[2] * prev[1], e[2] * e[1]]) / g if g else np.nan
                out[-1] = (prev[0], g, gi)
            else:
                out[-1] = (prev[0], prev[1] + e[1])
        else:
            out.append(tuple(e))
    return out


def cgm_at(tr: Trace, t: float, back: float = CGM_LOOKBACK_MIN) -> float:
    i = int(np.searchsorted(tr.t_min, t, side="right")) - 1
    while i >= 0 and t - tr.t_min[i] <= back:
        if not np.isnan(tr.cgm[i]):
            return float(tr.cgm[i])
        i -= 1
    return np.nan


def episodes(tr: Trace, pred: Callable[[np.ndarray], np.ndarray], min_len: int) -> list:
    mask = np.concatenate([[False], pred(np.nan_to_num(tr.cgm, nan=120.0)), [False]])
    d = np.diff(mask.astype(np.int8))
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(s, e) for s, e in zip(starts, ends) if e - s >= min_len]


def _pct(x, q: float) -> float:
    return float(np.percentile(x, q)) if len(x) else np.nan


def _med(x) -> float:
    return float(np.median(x)) if len(x) else np.nan


def metrics(tr: Trace) -> dict:
    """Every behaviour metric for one trace; NaN where the trace cannot support it."""
    carbs = merge([c for c in tr.carbs if c[1] > 0])
    raw_bol = [b for b in tr.bolus if b[1] > 0]
    bol = merge(raw_bol)
    bas = [b for b in tr.basal if b[1] > 0]
    days = sorted({day_key(tr, c[0]) for c in carbs} | {day_key(tr, b[0]) for b in bol})
    nd = max(1, len(days))
    m: dict = {"logged_days": len(days)}

    hypo_tx, meals = [], []
    for c in carbs:
        g0 = cgm_at(tr, c[0])
        (hypo_tx if (not np.isnan(g0) and g0 < HYPO_TX_CGM) else meals).append(c)
    meal_g = np.array([c[1] for c in meals])
    total_g = sum(c[1] for c in carbs)

    m["eat_occasions_per_day"] = len(carbs) / nd
    m["meals_per_day"] = len(meals) / nd
    m["hypo_tx_per_day"] = len(hypo_tx) / nd
    m["carbs_g_per_day"] = total_g / nd
    m["hypo_tx_share_of_carbs"] = sum(c[1] for c in hypo_tx) / total_g if total_g else np.nan
    for q in (10, 50, 90):
        m[f"meal_g_p{q}"] = _pct(meal_g, q)
    m["meal_small_lt15g_frac"] = float(np.mean(meal_g < 15)) if len(meal_g) else np.nan
    m["meal_big_ge60g_frac"] = float(np.mean(meal_g >= 60)) if len(meal_g) else np.nan
    m["hypo_tx_g_median"] = _med([c[1] for c in hypo_tx])

    hrs = np.array([local_h(tr, c[0]) for c in meals])
    m["meal_hour_hist"] = np.histogram(hrs, bins=24, range=(0, 24))[0].tolist()
    m["meal_frac_00_06"] = float(np.mean(hrs < 6)) if len(hrs) else np.nan
    m["meal_frac_21_24"] = float(np.mean(hrs >= 21)) if len(hrs) else np.nan
    by_day: dict = {}
    for c in meals:
        by_day.setdefault(day_key(tr, c[0]), []).append(c[0])
    first = [(local_h(tr, min(v)) - DAY_SPLIT_H) % 24 + DAY_SPLIT_H for v in by_day.values()]
    last = [(local_h(tr, max(v)) - DAY_SPLIT_H) % 24 + DAY_SPLIT_H for v in by_day.values()]
    m["first_meal_h_median"] = _med(first)
    m["last_meal_h_median"] = _med(last)
    m["first_meal_h_sd"] = float(np.std(first)) if first else np.nan
    gaps = np.diff([c[0] for c in carbs]) / 60.0
    m["eat_gap_h_median"] = _med(gaps[gaps < 16])
    per_day = {d: 0.0 for d in days}
    for c in carbs:
        per_day[day_key(tr, c[0])] += c[1]
    pdg = np.array(list(per_day.values()))
    m["carbs_per_day_cv"] = (float(pdg.std() / pdg.mean())
                             if len(pdg) and pdg.mean() > 0 else np.nan)
    m["weekend_over_weekday_carbs"] = np.nan
    if tr.weekend_fn is not None:
        we = [per_day[d] for d in days if tr.weekend_fn(d)]
        wd = [per_day[d] for d in days if not tr.weekend_fn(d)]
        if we and wd and np.mean(wd) > 0:
            m["weekend_over_weekday_carbs"] = float(np.mean(we) / np.mean(wd))

    btimes = np.array([b[0] for b in bol])
    paired, offs, unb, n15 = set(), [], 0, 0
    for c in meals:
        if c[1] < 15:
            continue
        n15 += 1
        d = btimes - c[0] if len(btimes) else np.zeros(0)
        ok = np.nonzero((d >= MEAL_BOLUS_WINDOW_MIN[0]) & (d <= MEAL_BOLUS_WINDOW_MIN[1]))[0]
        if len(ok):
            j = int(ok[np.argmin(np.abs(d[ok]))])
            paired.add(j)
            offs.append(float(d[j]))
        else:
            unb += 1
    m["meal_ge15g_bolused_frac"] = 1.0 - unb / n15 if n15 else np.nan
    m["bolus_before_meal_frac"] = float(np.mean(np.array(offs) < 0)) if offs else np.nan
    m["bolus_offset_iqr_min"] = (float(np.subtract(*np.percentile(offs, [75, 25])))
                                 if offs else np.nan)

    ct = np.array([c[0] for c in carbs])

    def near_carb(t: float) -> bool:
        i = int(np.searchsorted(ct, t + CORRECTION_CARB_WINDOW_MIN[0]))
        return i < len(ct) and ct[i] <= t + CORRECTION_CARB_WINDOW_MIN[1]

    corr = [b for j, b in enumerate(bol) if j not in paired and not near_carb(b[0])]
    m["boluses_per_day"] = len(bol) / nd
    m["corrections_per_day"] = len(corr) / nd
    m["correction_cgm_median"] = _med([x for x in (cgm_at(tr, b[0]) for b in corr)
                                       if not np.isnan(x)])
    m["correction_u_median"] = _med([b[1] for b in corr])
    m["bolus_u_median"] = _med([b[1] for b in bol])
    m["bolus_u_per_day"] = sum(b[1] for b in bol) / nd
    m["bolus_u_integer_frac"] = (float(np.mean([abs(b[1] - round(b[1])) < 1e-6
                                                for b in raw_bol])) if raw_bol else np.nan)

    m["basal_per_day"] = len(bas) / nd
    m["basal_u_cv"] = (float(np.std([b[1] for b in bas]) / np.mean([b[1] for b in bas]))
                       if bas else np.nan)
    m["basal_hour_circ_sd_h"] = m["basal_bedtime_frac"] = np.nan
    if bas:
        h = np.array([local_h(tr, b[0]) for b in bas])
        ang = h * 2 * np.pi / 24
        r = np.hypot(np.mean(np.cos(ang)), np.mean(np.sin(ang)))
        m["basal_hour_circ_sd_h"] = float(np.sqrt(-2 * np.log(max(r, 1e-9))) * 24 / (2 * np.pi))
        m["basal_bedtime_frac"] = float(np.mean((h >= 18) | (h < 4)))
    basal_day = sum(b[1] for b in bas) / nd
    tdd = m["bolus_u_per_day"] + basal_day
    m["basal_share_of_tdd"] = basal_day / tdd if bas and tdd else np.nan

    lows = episodes(tr, lambda x: x < 70, 3)
    lat, gram, treated = [], [], 0
    for s, _ in lows:
        t0 = tr.t_min[s]
        i = int(np.searchsorted(ct, t0 - 10))
        hits = [carbs[k] for k in range(i, len(carbs)) if carbs[k][0] - t0 <= 90]
        if hits:
            treated += 1
            lat.append(hits[0][0] - t0)
            gram.append(sum(c[1] for c in hits if c[0] - t0 <= 30))
    m["lows_per_week"] = len(lows) / nd * 7
    m["low_treated_frac"] = treated / len(lows) if lows else np.nan
    m["low_tx_latency_min_median"] = _med(lat)
    m["low_tx_g_first30_median"] = _med(gram)
    highs = episodes(tr, lambda x: x > 250, 6)
    hb, hlat = 0, []
    for s, e in highs:
        t0, t1 = tr.t_min[s], tr.t_min[e - 1]
        hits = [b for b in bol if -30 <= b[0] - t0 <= (t1 - t0) + 30]
        if hits:
            hb += 1
            hlat.append(max(0.0, hits[0][0] - t0))
    m["highs250_per_week"] = len(highs) / nd * 7
    m["high_bolused_frac"] = hb / len(highs) if highs else np.nan
    m["high_bolus_latency_min_median"] = _med(hlat)

    g = tr.cgm[~np.isnan(tr.cgm)]
    m["ctx_mean_bg"] = m["ctx_cv"] = m["ctx_tir"] = m["ctx_tbr"] = m["ctx_tar"] = np.nan
    if len(g):
        m["ctx_mean_bg"] = float(g.mean())
        m["ctx_cv"] = float(g.std() / g.mean())
        m["ctx_tir"] = float(np.mean((g >= 70) & (g <= 180)))
        m["ctx_tbr"] = float(np.mean(g < 70))
        m["ctx_tar"] = float(np.mean(g > 180))
    return m


def sim_trace(r: dict, warmup_h: float, start_dow: int) -> Trace:
    """A trace from ``generate_hours`` output, dropping the first ``warmup_h`` hours."""
    keep = r["time_hours"] >= warmup_h
    t = r["time_hours"][keep] * 60.0
    tr = Trace(t_min=t, cgm=np.clip(r["bg_observed"][keep], 40, 400).astype(float),
               tod_offset_min=0.0)
    cg, gi = r["carb_g"][keep], r["carb_gi"][keep]
    bu, ba = r["bolus_u"][keep], r["basal_u"][keep]
    tr.carbs = [(t[i], float(cg[i]), float(gi[i])) for i in np.nonzero(cg)[0]]
    tr.bolus = [(t[i], float(bu[i])) for i in np.nonzero(bu)[0]]
    tr.basal = [(t[i], float(ba[i])) for i in np.nonzero(ba)[0]]
    tr.weekend_fn = lambda d: (start_dow + d) % 7 >= 5
    return tr
