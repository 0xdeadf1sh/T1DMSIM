"""Fit the simulator's behaviour constants to population targets by CMA-ES.

The loss compares per-patient metric quantiles with diff/behaviour_targets.json and
diff/behaviour_priors.json; the best constants land in scratch/behaviour_fit/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import simulator  # noqa: E402
from behaviour_stats import (BY_MODALITY, MDI_ONLY, OUTCOME, POOLED, Trace,  # noqa: E402
                             metrics, sim_trace)

QS = (10, 25, 50, 75, 90)
WARMUP_DAYS = 2
PROFILE_WEIGHT = 20.0
GROUP_N_HALF = 30.0  # a target group of this many subjects gets half weight

# (constant, low, high, log-scale). "NAME[i]" indexes a list, "NAME[key]" a dict.
PARAMS = [
    ("WAKE_TIME_MEAN_HOURS", 5.5, 9.5, False),
    ("WAKE_TIME_SIGMA_BASE", 0.1, 1.5, True),
    ("SLEEP_DURATION_MEAN_HOURS", 6.0, 9.0, False),
    ("SLEEP_DURATION_SIGMA_HOURS", 0.3, 2.5, True),
    ("MEALS_EXTRA_LAMBDA", 0.05, 5.0, True),
    ("MEAL_TIME_JITTER_BASE_MIN", 10.0, 180.0, True),
    ("WEEKEND_MEAL_JITTER_MULTIPLIER", 1.0, 2.5, False),
    ("MEAL_TIME_OFFSETS_HOURS[1]", 3.5, 7.0, False),
    ("MEAL_TIME_OFFSETS_HOURS[2]", 6.0, 10.0, False),
    ("MEAL_TIME_OFFSETS_HOURS[3]", 9.5, 14.5, False),
    ("MEAL_CARB_MEANS[0]", 10.0, 70.0, True),
    ("MEAL_CARB_MEANS[1]", 10.0, 90.0, True),
    ("MEAL_CARB_MEANS[2]", 3.0, 50.0, True),
    ("MEAL_CARB_MEANS[3]", 10.0, 100.0, True),
    ("SNACK_CARB_MEAN", 3.0, 50.0, True),
    ("MEAL_CARB_SIGMA", 4.0, 40.0, True),
    ("MEAL_APPETITE_LOG_SIGMA", 0.1, 0.8, False),
    ("WEEKEND_CARB_INCREASE_FRACTION", -0.3, 0.4, False),
    ("MEAL_BOLUS_SKIP_BASE_PROB", 0.0, 0.5, False),
    ("AFTERNOON_SNACK_BOLUS_SKIP_BASE", 0.0, 0.9, False),
    ("TOPUP_SNACK_PROB_BASE", 0.0, 0.8, False),
    ("TOPUP_SNACK_G_MEAN", 5.0, 40.0, True),
    ("BOLUS_TIMING_COMPETENT_MEAN", -30.0, 5.0, False),
    ("BOLUS_TIMING_INCOMPETENT_MEAN", -5.0, 30.0, False),
    ("BOLUS_TIMING_SIGMA_BASE", 1.0, 25.0, True),
    ("UNBOLUSED_CARB_LOG_PROB[mdi]", 0.0, 1.0, False),
    ("UNBOLUSED_CARB_LOG_PROB[sap]", 0.0, 1.0, False),
    ("UNBOLUSED_CARB_LOG_PROB[aid]", 0.0, 1.0, False),
    ("RESCUE_CARB_LOG_PROB[mdi]", 0.0, 1.0, False),
    ("RESCUE_CARB_LOG_PROB[sap]", 0.0, 1.0, False),
    ("RESCUE_CARB_LOG_PROB[aid]", 0.0, 1.0, False),
    ("HYPO_RESCUE_MIN_GRAMS", 5.0, 30.0, True),
    ("HYPO_RESCUE_TARGET_MARGIN", 10.0, 60.0, False),
    ("HYPO_FOLLOWUP_FRACTION", 0.0, 0.6, False),
    ("CGM_CHECK_INTERVAL_ATTENTIVE", 5.0, 60.0, True),
    ("CGM_CHECK_INTERVAL_INATTENTIVE", 45.0, 480.0, True),
    ("BG_HIGH_THRESHOLD", 150.0, 240.0, False),
    ("PATIENCE_TIME_COMPETENT", 30.0, 360.0, True),
    ("MDI_HALF_UNIT_PEN_PROB", 0.0, 0.8, False),
    ("MDI_BASAL_BEDTIME_PROB", 0.0, 1.0, False),
    ("MDI_BASAL_JITTER_MIN_MEAN", 5.0, 180.0, True),
    ("AID_MANUAL_CORRECTION_LIFT", 0.0, 100.0, False),
    ("AID_AUTOBOLUS_FRACTION", 0.0, 1.0, False),
    ("CARB_COUNT_ERROR_SIGMA_BASE", 0.1, 0.9, True),
    ("BOLUSED_CARB_LOG_PROB[mdi]", 0.3, 1.0, False),
    ("BOLUSED_CARB_LOG_PROB[sap]", 0.3, 1.0, False),
    ("BOLUSED_CARB_LOG_PROB[aid]", 0.3, 1.0, False),
    ("BASAL_DOSE_REL_SIGMA", 0.02, 0.5, True),
    ("ICR_MISTUNE_LOG_SIGMA", 0.02, 0.5, True),
    ("CF_MISTUNE_LOG_SIGMA", 0.02, 0.5, True),
    ("DAWN_HGO_AMPLITUDE_MEAN", 0.0, 15.0, False),
    ("AID_TARGET", 100.0, 140.0, False),
    ("AID_SUSPEND_BELOW", 60.0, 100.0, False),
    ("HYPO_THRESHOLD_MEDIAN", 55.0, 85.0, False),
    ("ALARM_SLEEP_THROUGH_PROB", 0.02, 0.9, True),
]
REG_WEIGHT = 2.0  # penalty per unit squared move from the start, in unit-cube coordinates


# Constants that act only on the glucose trace; a planner-only fit leaves them alone.
REACTIVE_PARAMS = {
    "RESCUE_CARB_LOG_PROB[mdi]", "RESCUE_CARB_LOG_PROB[sap]", "RESCUE_CARB_LOG_PROB[aid]",
    "HYPO_RESCUE_MIN_GRAMS", "HYPO_RESCUE_TARGET_MARGIN", "HYPO_FOLLOWUP_FRACTION",
    "CGM_CHECK_INTERVAL_ATTENTIVE", "CGM_CHECK_INTERVAL_INATTENTIVE", "BG_HIGH_THRESHOLD",
    "PATIENCE_TIME_COMPETENT", "AID_MANUAL_CORRECTION_LIFT", "AID_AUTOBOLUS_FRACTION",
    "MDI_BASAL_BEDTIME_PROB", "MDI_BASAL_JITTER_MIN_MEAN",
    "BASAL_DOSE_REL_SIGMA", "ICR_MISTUNE_LOG_SIGMA", "CF_MISTUNE_LOG_SIGMA",
    "DAWN_HGO_AMPLITUDE_MEAN", "AID_TARGET", "AID_SUSPEND_BELOW", "HYPO_THRESHOLD_MEDIAN",
    "ALARM_SLEEP_THROUGH_PROB",
}
HAND_SET = {"MDI_BASAL_BEDTIME_PROB", "MDI_BASAL_JITTER_MIN_MEAN"}  # ~9 logged subjects
# Hypo invariants from CLAUDE.md, on true BG: (population mean, worst patient) time below 55.
TBR55_MEAN_MAX, TBR55_PATIENT_MAX = 0.02, 0.06
SEVERE_EPISODE_MAX_H = 2.0  # no episode below 55 may last longer
SKILL_TIR_MIN = 0.4         # regression canary: skill and TIR stay positively correlated
INVARIANT_WEIGHT = 50.0
# What a day plan alone decides; bolus size is out, being carbs over ICR, a physiology term.
PLANNED_METRICS = set(POOLED) | {
    "eat_occasions_per_day", "meal_small_lt15g_frac", "meal_ge15g_bolused_frac",
    "bolus_before_meal_frac", "bolus_offset_iqr_min", "bolus_u_integer_frac",
    "carb_count_abs_rel_error", "true_eat_occasions_per_day", "true_carb_frac_00_05",
    "true_meal_missed_bolus_frac",
}


def active_params(planned_only: bool, reactive: bool = False) -> list:
    if reactive:
        return [p for p in PARAMS if p[0] in REACTIVE_PARAMS - HAND_SET]
    return [p for p in PARAMS if not (planned_only and p[0] in REACTIVE_PARAMS)]


def _split(name: str) -> tuple[str, object]:
    if "[" not in name:
        return name, None
    base, key = name[:-1].split("[")
    return base, int(key) if key.isdigit() else key


def get_param(name: str) -> float:
    base, key = _split(name)
    v = getattr(simulator, base)
    return float(v if key is None else v[key])


def set_params(values: dict) -> None:
    for name, v in values.items():
        base, key = _split(name)
        if key is None:
            setattr(simulator, base, float(v))
            continue
        old = getattr(simulator, base)
        if isinstance(old, dict):
            setattr(simulator, base, {**old, key: float(v)})
        else:
            seq = list(old)
            seq[int(str(key))] = float(v)
            setattr(simulator, base, seq)


def encode(values: dict, params: list) -> np.ndarray:
    x = []
    for name, lo, hi, log in params:
        v = min(max(values[name], lo), hi)
        x.append((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if log
                 else (v - lo) / (hi - lo))
    return np.array(x)


def decode(x: np.ndarray, params: list) -> dict:
    out = {}
    for xi, (name, lo, hi, log) in zip(np.clip(x, 0.0, 1.0), params):
        out[name] = (math.exp(math.log(lo) + xi * (math.log(hi) - math.log(lo))) if log
                     else lo + xi * (hi - lo))
    return out


def truth_metrics(doses: list, days: float, warmup_steps: int) -> dict:
    """What the patient really ate and dosed, which a real record cannot show."""
    step_h = simulator.DT_MINUTES / 60.0
    carbs = sorted((i, g) for i, kind, g in doses if kind in ("carb", "correction_carb")
                   and i >= warmup_steps and g >= 1.0)
    bolus = np.array(sorted(i for i, kind, _ in doses if kind == "bolus" and i >= warmup_steps))
    occ: list = []
    for i, g in carbs:
        if occ and i - occ[-1][0] <= 3:
            occ[-1][1] += g
        else:
            occ.append([i, g])
    total = sum(g for _, g in occ)
    night = sum(g for i, g in occ if (i * step_h) % 24 < 5)
    meals = [i for i, g in occ if g >= 15]
    missed = sum(1 for i in meals if not np.any((bolus >= i - 3) & (bolus <= i + 12)))
    return {"true_eat_occasions_per_day": len(occ) / days,
            "true_carb_frac_00_05": night / total if total else np.nan,
            "true_meal_missed_bolus_frac": missed / len(meals) if meals else np.nan}


def run_patient_planned(values: dict, seed: int, days: int) -> dict:
    """Plan ``days`` days and read the plan; no glucose step runs, so nothing reacts."""
    set_params(values)
    sim = simulator.T1DMSimulator(seed=seed)
    spd = simulator.STEPS_PER_DAY
    tr = Trace(t_min=np.arange(days * spd) * float(simulator.DT_MINUTES),
               cgm=np.full(days * spd, np.nan), tod_offset_min=0.0)
    doses: list = []
    for d in range(days):
        if d:
            sim.state.day_number, sim.state.current_idx = d, d * spd
            sim._plan_day()
            sim._generate_day_events()
        for idx, kind, data in sim._pending_events:
            if kind in ("carb", "bolus"):
                doses.append((idx, kind, float(np.sum(data["curve"]))))
            ev, t = data.get("event"), idx * float(simulator.DT_MINUTES)
            if ev is None or idx < WARMUP_DAYS * spd:
                continue
            if kind in ("carb", "carb_log"):
                tr.carbs.append((t, ev["dose"], ev["gi"]))
            elif kind == "bolus":
                tr.bolus.append((t, ev["dose"]))
            elif kind == "basal":
                tr.basal.append((t, ev["dose"]))
        sim._pending_events = []
    dow0 = simulator.SIMULATION_START_DAY_OF_WEEK
    tr.weekend_fn = lambda k: (dow0 + k) % 7 >= 5
    m = metrics(tr)
    m["group"] = sim.patient.modality
    m["carb_count_abs_rel_error"] = sim.patient.carb_count_error_sigma * math.sqrt(2 / math.pi)
    m.update(truth_metrics(doses, days - WARMUP_DAYS, WARMUP_DAYS * spd))
    return m


def run_patient(task: tuple) -> dict:
    values, seed, days, planned_only = task
    if planned_only:
        return run_patient_planned(values, seed, days)
    set_params(values)
    sim = simulator.T1DMSimulator(seed=seed)
    doses: list = []
    inject = sim.inject_curve

    def recording_inject(values_, start_idx, curve_type, *a, **kw):
        doses.append((int(start_idx), curve_type, float(np.sum(values_))))
        return inject(values_, start_idx, curve_type, *a, **kw)

    sim.inject_curve = recording_inject
    r = sim.generate_hours(days * 24)
    m = metrics(sim_trace(r, WARMUP_DAYS * 24, simulator.SIMULATION_START_DAY_OF_WEEK))
    m.update(invariant_metrics(r["bg"][WARMUP_DAYS * simulator.STEPS_PER_DAY:]))
    p = sim.patient
    m["skill"] = (p.dietary_discipline + p.attentiveness + p.dosing_competence
                  + p.lifestyle_consistency) / 4.0
    m["group"] = sim.patient.modality
    m["carb_count_abs_rel_error"] = sim.patient.carb_count_error_sigma * math.sqrt(2 / math.pi)
    m.update(truth_metrics(doses, days - WARMUP_DAYS, WARMUP_DAYS * simulator.STEPS_PER_DAY))
    return m


def invariant_metrics(bg: np.ndarray) -> dict:
    """True-BG time below 55 and the longest episode below it, in hours."""
    low = bg < 55.0
    longest = run = 0
    for v in low:
        run = run + 1 if v else 0
        longest = max(longest, run)
    return {"tbr55_true": float(low.mean()),
            "severe_longest_h": longest * simulator.DT_MINUTES / 60.0,
            "tir_true": float(np.mean((bg >= 70) & (bg <= 180)))}


def invariant_terms(patients: list) -> dict:
    """Penalties past the CLAUDE.md hypo invariants and the skill-TIR canary."""
    tbr = np.array([p["tbr55_true"] for p in patients])
    longest = np.array([p["severe_longest_h"] for p in patients])
    skill = np.array([p["skill"] for p in patients])
    tir = np.array([p["tir_true"] for p in patients])
    rank = lambda a: np.argsort(np.argsort(a))  # noqa: E731
    rho = float(np.corrcoef(rank(skill), rank(tir))[0, 1])
    w = INVARIANT_WEIGHT
    return {"inv:tbr55_mean": w * (max(0.0, tbr.mean() - TBR55_MEAN_MAX) / TBR55_MEAN_MAX) ** 2,
            "inv:tbr55_max": w * (max(0.0, tbr.max() - TBR55_PATIENT_MAX) / TBR55_PATIENT_MAX) ** 2,
            "inv:severe_long": w * float(np.mean(longest > SEVERE_EPISODE_MAX_H)) * 10.0,
            "inv:skill_tir": w * max(0.0, SKILL_TIR_MIN - rho) ** 2}


def _quantiles(xs: list) -> np.ndarray:
    x = np.array([v for v in xs if v is not None and np.isfinite(v)], float)
    return np.percentile(x, QS) if len(x) >= 3 else np.full(len(QS), np.nan)


def _term(sim_q: np.ndarray, tgt: dict) -> float:
    if not tgt.get("n"):
        return 0.0
    t = np.array([tgt[f"p{q}"] for q in QS])
    scale = max(t[-1] - t[0], 1e-3 + 0.05 * abs(t[2]))
    d = np.where(np.isfinite(sim_q), (sim_q - t) / scale, 1.0)
    return float(np.mean(d ** 2)) * tgt["n"] / (tgt["n"] + GROUP_N_HALF)


def loss(patients: list, targets: dict, priors: list, planned_only: bool) -> float:
    return float(sum(loss_terms(patients, targets, priors, planned_only).values()))


def loss_terms(patients: list, targets: dict, priors: list, planned_only: bool) -> dict:
    terms = _all_terms(patients, targets, priors)
    if not planned_only:
        tm = targets["metrics"]
        for k in OUTCOME:
            for g in ("mdi", "sap", "aid"):
                terms[f"{k}/{g}"] = _term(
                    _quantiles([p[k] for p in patients if p["group"] == g]), tm[k][g])
        return terms | invariant_terms(patients)
    return {k: v for k, v in terms.items() if k == "meal_hour_profile"
            or k.removeprefix("prior:").split("/")[0] in PLANNED_METRICS}


def _all_terms(patients: list, targets: dict, priors: list) -> dict:
    terms: dict = {}
    tm = targets["metrics"]
    for k in POOLED:
        terms[k] = _term(_quantiles([p[k] for p in patients]), tm[k]["all"])
    for k in BY_MODALITY:
        for g in ("mdi", "sap", "aid"):
            terms[f"{k}/{g}"] = _term(_quantiles([p[k] for p in patients if p["group"] == g]),
                                      tm[k][g])
    for k in MDI_ONLY:
        terms[f"{k}/mdi"] = _term(_quantiles([p[k] for p in patients if p["group"] == "mdi"]),
                                  tm[k]["mdi"])
    h = np.sum([p["meal_hour_hist"] for p in patients], axis=0).astype(float)
    terms["meal_hour_profile"] = PROFILE_WEIGHT * float(
        np.abs(h / max(h.sum(), 1.0) - np.array(targets["meal_hour_profile"]["all"])).sum()) ** 2
    for pr in priors:
        vals = [p[pr["metric"]] for p in patients
                if pr.get("group", "all") in ("all", p["group"])]
        med = np.nanmedian(vals) if vals else np.nan
        terms[f"prior:{pr['metric']}/{pr.get('group', 'all')}"] = (
            pr.get("weight", 1.0) * ((med - pr["p50"]) / pr["tolerance"]) ** 2
            if np.isfinite(med) else pr.get("weight", 1.0))
    return terms


class CMAES:
    """Plain (mu/mu_w, lambda)-CMA-ES on the unit cube, bounds handled by clipping."""

    def __init__(self, x0: np.ndarray, sigma: float, popsize: int, rng: np.random.Generator):
        n = len(x0)
        self.n, self.mean, self.sigma, self.lam, self.rng = n, x0.copy(), sigma, popsize, rng
        self.mu = popsize // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1,
                       2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.pc, self.ps, self.C = np.zeros(n), np.zeros(n), np.eye(n)
        self.B, self.D = np.eye(n), np.ones(n)
        self.gen = 0

    def ask(self) -> np.ndarray:
        vals, vecs = np.linalg.eigh(self.C)
        self.B, self.D = vecs, np.sqrt(np.maximum(vals, 1e-20))
        z = self.rng.standard_normal((self.lam, self.n))
        return self.mean + self.sigma * (z * self.D) @ self.B.T

    def tell(self, xs: np.ndarray, fs: np.ndarray) -> None:
        order = np.argsort(fs)[: self.mu]
        old = self.mean
        self.mean = self.w @ xs[order]
        y = (self.mean - old) / self.sigma
        invsqrt = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = ((1 - self.cs) * self.ps
                   + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * invsqrt @ y)
        self.gen += 1
        hsig = (np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * self.gen))
                / self.chin) < 1.4 + 2 / (self.n + 1)
        self.pc = ((1 - self.cc) * self.pc
                   + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * y)
        ys = (xs[order] - old) / self.sigma
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc)
                               + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (ys.T * self.w) @ ys)
        self.C = (self.C + self.C.T) / 2
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))


def evaluate(pool, cands: list, seeds: list, days: int, targets: dict, priors: list,
             planned_only: bool):
    tasks = [(c, s, days, planned_only) for c in cands for s in seeds]
    res = pool.map(run_patient, tasks, chunksize=8)
    n = len(seeds)
    return [loss(res[i * n:(i + 1) * n], targets, priors, planned_only)
            for i in range(len(cands))], res


def report(pool, values: dict, seeds: list, days: int, targets: dict, priors: list,
           planned_only: bool) -> None:
    _, res = evaluate(pool, [values], seeds, days, targets, priors, planned_only)
    terms = loss_terms(res, targets, priors, planned_only)
    print(f"loss {sum(terms.values()):.3f}")
    for k, v in sorted(terms.items(), key=lambda kv: -kv[1])[:30]:
        print(f"  {v:7.3f}  {k}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patients", type=int, default=120)
    ap.add_argument("--days", type=int, default=23)
    ap.add_argument("--generations", type=int, default=150)
    ap.add_argument("--popsize", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--seed-offset", type=int, default=0, help="first patient seed")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    ap.add_argument("--out", default=os.path.join(ROOT, "scratch", "behaviour_fit"))
    ap.add_argument("--report", metavar="BEST_JSON", nargs="?", const="",
                    help="score the current constants, or those in BEST_JSON, and stop")
    ap.add_argument("--targets", default=os.path.join(HERE, "behaviour_targets.json"))
    ap.add_argument("--planned-only", action="store_true",
                    help="run the day planner alone and fit only what it decides")
    ap.add_argument("--reactive", action="store_true",
                    help="run the full simulator and fit only the reactive constants")
    ap.add_argument("--patience", type=int, default=15,
                    help="stop after this many generations without a better best")
    ap.add_argument("--init", metavar="BEST_JSON", help="start from the constants in BEST_JSON")
    a = ap.parse_args()
    params = active_params(a.planned_only, a.reactive)

    with open(a.targets) as f:
        targets = json.load(f)
    pp = os.path.join(HERE, "behaviour_priors.json")
    priors = json.load(open(pp))["priors"] if os.path.exists(pp) else []
    os.makedirs(a.out, exist_ok=True)
    seeds = list(range(a.seed_offset, a.seed_offset + a.patients))
    start = {name: get_param(name) for name, *_ in PARAMS}
    if a.init:
        start |= {k: v for k, v in json.load(open(a.init))["params"].items() if k in start}

    with Pool(a.jobs) as pool:
        if a.report is not None:
            values = json.load(open(a.report))["params"] if a.report else start
            report(pool, values, seeds, a.days, targets, priors, a.planned_only)
            return
        x0 = encode(start, params)
        es = CMAES(x0, a.sigma, a.popsize, np.random.default_rng(0))
        best_f, best, best_gen = math.inf, start, 0
        with open(os.path.join(a.out, "log.tsv"), "a") as log:
            for g in range(a.generations):
                if g - best_gen > a.patience:
                    print(f"stopped: no improvement for {a.patience} generations", flush=True)
                    break
                t0 = time.time()
                xs = np.clip(es.ask(), 0.0, 1.0)
                cands = [start | decode(x, params) for x in xs]
                fs, _ = evaluate(pool, cands, seeds, a.days, targets, priors, a.planned_only)
                fs = [f + REG_WEIGHT * float(np.sum((x - x0) ** 2)) for f, x in zip(fs, xs)]
                es.tell(xs, np.array(fs))
                i = int(np.argmin(fs))
                if fs[i] < best_f:
                    best_f, best, best_gen = fs[i], cands[i], g
                    with open(os.path.join(a.out, "best.json"), "w") as f:
                        json.dump({"loss": best_f, "generation": g, "params": best}, f, indent=1)
                print(f"gen {g:3d}  best {best_f:.3f}  gen-min {fs[i]:.3f}  "
                      f"median {np.median(fs):.3f}  sigma {es.sigma:.3f}  {time.time() - t0:.0f}s",
                      flush=True)
                log.write(f"{g}\t{best_f}\t{fs[i]}\t{np.median(fs)}\t{es.sigma}\n")
                log.flush()
                np.save(os.path.join(a.out, "mean.npy"), es.mean)


if __name__ == "__main__":
    main()
