"""UVA/Padova T1D glucose-insulin model (Dalla Man 2007, Kovatchev 2009), numba-compiled.

A port of simglucose's ``T1DPatient``: same states, parameters and 5 g/min eating queue,
integrated by RK4 at 1 minute. scripts/validate_padova.py checks it against simglucose.
"""
from __future__ import annotations

import json
import os

import numpy as np
from numba import njit

POPULATION_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "padova_adults.json")
FREE_LOG = ("BW", "EGPb", "Gb", "kabs", "kmax", "kmin", "Vg", "Vi", "Vmx", "Km0", "k1", "k2",
            "p2u", "m1", "m2", "m4", "ki", "kp2", "kp3", "kd", "ksc", "ka1", "ka2", "u2ss")
FREE_LOGIT = ("b", "d")
FIXED = {"f": 0.9, "ke1": 0.0005, "ke2": 339.0, "Fsnc": 1.0, "HEb": 0.6}
SAMPLE_RANGE_WIDEN = 1.25  # a draw must lie within [min / this, max * this] of the fit set
# [FIT] Insulin potency: Vmx and kp3 times this, u2ss over it; the basal state is unchanged.
INSULIN_POTENCY_SCALE = 1.8
THERAPY_MEAL_MIN = 300
THERAPY_CF_MIN = 360

EAT_RATE_G_PER_MIN = 5.0
N_STATES = 13
PARAM_NAMES = (
    "BW", "kabs", "kmax", "kmin", "b", "d", "Vg", "Vi", "Vmx", "Km0", "k1", "k2", "p2u", "m1",
    "m2", "m4", "m30", "ki", "kp1", "kp2", "kp3", "f", "ke1", "ke2", "Fsnc", "Vm0", "kd", "ksc",
    "ka1", "ka2", "Ib", "u2ss",
)
P = {name: i for i, name in enumerate(PARAM_NAMES)}
(BW, KABS, KMAX, KMIN, B, D, VG, VI, VMX, KM0, K1, K2, P2U, M1, M2, M4, M30, KI, KP1, KP2,
 KP3, F, KE1, KE2, FSNC, VM0, KD, KSC, KA1, KA2, IB, U2SS) = range(len(PARAM_NAMES))
GP, GT, IP, X, IL, ISC1, ISC2, GSC = 3, 4, 5, 6, 9, 10, 11, 12
PLANNED, LAST_EAT, LAST_QSTO, FOODTAKEN, EATING = range(5)
NONNEGATIVE = (0, 1, 2, GP, GT, IP, IL, ISC1, ISC2, GSC)  # masses; X, I1 and Id may go below 0


@njit(cache=True)
def _rhs(x, d, ins, ip, dbar, p, dx):
    qsto = x[0] + x[1]
    if dbar > 0:
        aa = 5.0 / (2.0 * dbar * (1.0 - p[B]))
        cc = 5.0 / (2.0 * dbar * p[D])
        kgut = p[KMIN] + (p[KMAX] - p[KMIN]) / 2.0 * (
            np.tanh(aa * (qsto - p[B] * dbar)) - np.tanh(cc * (qsto - p[D] * dbar)) + 2.0)
    else:
        kgut = p[KMAX]
    dx[0] = -p[KMAX] * x[0] + d
    dx[1] = p[KMAX] * x[0] - kgut * x[1]
    dx[2] = kgut * x[1] - p[KABS] * x[2]
    ra = p[F] * p[KABS] * x[2] / p[BW]
    egp = max(p[KP1] - p[KP2] * x[GP] - p[KP3] * x[8], 0.0)
    et = p[KE1] * (x[GP] - p[KE2]) if x[GP] > p[KE2] else 0.0
    dx[GP] = (egp + ra - p[FSNC] - et - p[K1] * x[GP] + p[K2] * x[GT]) if x[GP] >= 0 else 0.0
    uid = (p[VM0] + p[VMX] * x[X]) * x[GT] / (p[KM0] + x[GT])
    dx[GT] = (-uid + p[K1] * x[GP] - p[K2] * x[GT]) if x[GT] >= 0 else 0.0
    dip = (-(p[M2] + p[M4]) * x[IP] + p[M1] * x[IL] + p[KA1] * x[ISC1] + p[KA2] * x[ISC2] + ip)
    dx[IP] = dip if x[IP] >= 0 else 0.0
    it = x[IP] / p[VI]
    dx[X] = -p[P2U] * x[X] + p[P2U] * (it - p[IB])
    dx[7] = -p[KI] * (x[7] - it)
    dx[8] = -p[KI] * (x[8] - x[7])
    dx[IL] = (-(p[M1] + p[M30]) * x[IL] + p[M2] * x[IP]) if x[IL] >= 0 else 0.0
    dx[ISC1] = (ins - (p[KA1] + p[KD]) * x[ISC1]) if x[ISC1] >= 0 else 0.0
    dx[ISC2] = (p[KD] * x[ISC1] - p[KA2] * x[ISC2]) if x[ISC2] >= 0 else 0.0
    dx[GSC] = (-p[KSC] * x[GSC] + p[KSC] * x[GP]) if x[GSC] >= 0 else 0.0


@njit(cache=True)
def run_minutes(x, p, st, cho_g, bolus_u, ins_u_per_min, ip_u_per_min, n_min):
    """Advance ``n_min`` minutes in place; carbs queue and the bolus goes in at the first minute."""
    k = 6000.0 / p[BW]
    ip = ip_u_per_min * k
    st[PLANNED] += cho_g
    k1, k2, k3, k4 = (np.empty(N_STATES), np.empty(N_STATES), np.empty(N_STATES),
                      np.empty(N_STATES))
    y = np.empty(N_STATES)
    for m in range(n_min):
        ins = (ins_u_per_min + (bolus_u if m == 0 else 0.0)) * k
        eat = min(EAT_RATE_G_PER_MIN, st[PLANNED]) if st[PLANNED] > 0 else 0.0
        st[PLANNED] = max(0.0, st[PLANNED] - eat)
        if eat > 0 and st[LAST_EAT] <= 0:
            st[LAST_QSTO], st[FOODTAKEN], st[EATING] = x[0] + x[1], 0.0, 1.0
        if st[EATING] > 0:
            st[FOODTAKEN] += eat
        if eat <= 0 and st[LAST_EAT] > 0:
            st[EATING] = 0.0
        st[LAST_EAT] = eat
        d = eat * 1000.0
        dbar = st[LAST_QSTO] + st[FOODTAKEN] * 1000.0
        _rhs(x, d, ins, ip, dbar, p, k1)
        for i in range(N_STATES):
            y[i] = x[i] + 0.5 * k1[i]
        _rhs(y, d, ins, ip, dbar, p, k2)
        for i in range(N_STATES):
            y[i] = x[i] + 0.5 * k2[i]
        _rhs(y, d, ins, ip, dbar, p, k3)
        for i in range(N_STATES):
            y[i] = x[i] + k3[i]
        _rhs(y, d, ins, ip, dbar, p, k4)
        for i in range(N_STATES):
            x[i] += (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0
        # An RK4 step can overshoot below zero, where the (x >= 0) gate would freeze a state.
        for i in NONNEGATIVE:
            if x[i] < 0.0:
                x[i] = 0.0


def derive(free: dict) -> tuple:
    """Full parameters and the basal steady state x0 from the free parameters (Dalla Man 2007)."""
    p = {**FIXED, **{k: float(free[k]) for k in FREE_LOG + FREE_LOGIT}}
    p["m30"] = p["HEb"] * p["m1"] / (1.0 - p["HEb"])
    gpb = p["Gb"] * p["Vg"]
    gtb = (p["Fsnc"] - p["EGPb"] + p["k1"] * gpb) / p["k2"]
    p["Vm0"] = (p["EGPb"] - p["Fsnc"]) * (p["Km0"] + gtb) / gtb
    isc1 = p["u2ss"] / (p["kd"] + p["ka1"])
    isc2 = p["kd"] * isc1 / p["ka2"]
    ipb = (p["ka1"] * isc1 + p["ka2"] * isc2) / (
        p["m2"] + p["m4"] - p["m1"] * p["m2"] / (p["m1"] + p["m30"]))
    p["Ib"] = ipb / p["Vi"]
    ilb = p["m2"] * ipb / (p["m1"] + p["m30"])
    p["kp1"] = p["EGPb"] + p["kp2"] * gpb + p["kp3"] * p["Ib"]
    x0 = np.array([0.0, 0.0, 0.0, gpb, gtb, ipb, 0.0, p["Ib"], p["Ib"], ilb, isc1, isc2, gpb])
    return p, x0


def _to_z(free: dict) -> np.ndarray:
    return np.array([np.log(free[k]) for k in FREE_LOG]
                    + [np.log(free[k] / (1.0 - free[k])) for k in FREE_LOGIT])


def _from_z(z: np.ndarray) -> dict:
    n = len(FREE_LOG)
    free = {k: float(np.exp(v)) for k, v in zip(FREE_LOG, z[:n])}
    free.update({k: float(1.0 / (1.0 + np.exp(-v))) for k, v in zip(FREE_LOGIT, z[n:])})
    return free


def fit_population(rows: list, shrinkage: float) -> dict:
    """Mean and diagonally shrunk covariance of the transformed free parameters of ``rows``."""
    z = np.array([_to_z(r) for r in rows])
    s = np.cov(z, rowvar=False)
    cov = (1.0 - shrinkage) * s + shrinkage * np.diag(np.diag(s))
    names = FREE_LOG + FREE_LOGIT
    return {"names": list(names), "shrinkage": shrinkage, "mean": z.mean(axis=0).tolist(),
            "cov": cov.tolist(), "lo": [min(r[k] for r in rows) for k in names],
            "hi": [max(r[k] for r in rows) for k in names]}


def load_population(path: str = POPULATION_FILE) -> dict:
    with open(path) as fh:
        pop = json.load(fh)
    assert tuple(pop["names"]) == FREE_LOG + FREE_LOGIT, "population file names a different set"
    return pop


def sample_patient(rng: np.random.Generator, pop: dict, max_tries: int = 1000) -> tuple:
    """Draw (params, x0) from the population, rejecting draws outside its widened range."""
    names = pop["names"]
    lo = np.array(pop["lo"]) / SAMPLE_RANGE_WIDEN
    hi = np.array(pop["hi"]) * SAMPLE_RANGE_WIDEN
    hi[[names.index(k) for k in FREE_LOGIT]] = np.minimum(
        hi[[names.index(k) for k in FREE_LOGIT]], 0.99)
    for _ in range(max_tries):
        free = _from_z(rng.multivariate_normal(pop["mean"], pop["cov"]))
        v = np.array([free[k] for k in names])
        if np.any(v < lo) or np.any(v > hi):
            continue
        free["Vmx"] *= INSULIN_POTENCY_SCALE
        free["kp3"] *= INSULIN_POTENCY_SCALE
        free["u2ss"] /= INSULIN_POTENCY_SCALE
        p, x0 = derive(free)
        if x0[GT] > 0 and p["Vm0"] > 0:
            return p, x0
    raise RuntimeError("no admissible Padova patient in max_tries draws")


def therapy(params: dict, x0, meal_g: float = 50.0) -> tuple:
    """Correct (basal U/day, ICR g/U, CF mg/dL/U) at the steady basal ``u2ss``.

    ICR returns plasma glucose to Gb 5 h after ``meal_g``; CF is the 6 h drop from 1 U.
    """
    rate = params["u2ss"] * params["BW"] / 6000.0

    def bg_after(cho: float, bolus: float, minutes: int) -> float:
        eng = Padova(params, x0)
        eng.step(cho, bolus, rate, minutes=minutes)
        return eng.bg

    gb = params["Gb"]
    lo, hi = 0.0, meal_g / 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if bg_after(meal_g, mid, THERAPY_MEAL_MIN) > gb else (lo, mid)
    return rate * 1440.0, meal_g / (0.5 * (lo + hi)), gb - bg_after(0.0, 1.0, THERAPY_CF_MIN)


class Padova:
    """One patient. ``p`` (indexed by ``P``) may be rescaled between steps."""

    def __init__(self, params: dict, x0):
        self.p = np.array([float(params[k]) for k in PARAM_NAMES])
        self.x = np.array(x0, float).copy()
        self.st = np.zeros(5)
        self.st[LAST_QSTO] = self.x[0] + self.x[1]

    @property
    def bg(self) -> float:
        """Plasma glucose, mg/dL."""
        return float(self.x[GP] / self.p[VG])

    @property
    def gsub(self) -> float:
        """Subcutaneous (interstitial) glucose, mg/dL."""
        return float(self.x[GSC] / self.p[VG])

    @property
    def basal_u_per_min(self) -> float:
        """Steady-state basal infusion that balances EGP at the reference state."""
        return float(self.p[U2SS] * self.p[BW] / 6000.0)

    def fluxes(self) -> tuple:
        """(EGP, Ra, uptake incl. renal) in mg/kg/min at the current state and ``p``."""
        x, p = self.x, self.p
        egp = max(p[KP1] - p[KP2] * x[GP] - p[KP3] * x[8], 0.0)
        ra = p[F] * p[KABS] * x[2] / p[BW]
        uid = (p[VM0] + p[VMX] * x[X]) * x[GT] / (p[KM0] + x[GT])
        renal = p[KE1] * max(x[GP] - p[KE2], 0.0)
        return float(egp), float(ra), float(uid + p[FSNC] + renal)

    @property
    def gut_g(self) -> float:
        """Carbohydrate still in stomach and gut, g."""
        return float((self.x[0] + self.x[1] + self.x[2]) / 1000.0 + self.st[PLANNED])

    def set_glucose(self, bg: float) -> None:
        """Scale the glucose compartments so plasma and interstitial glucose read ``bg``."""
        r = bg / self.bg
        self.x[GP] *= r
        self.x[GT] *= r
        self.x[GSC] *= r

    def step(self, cho_g: float, bolus_u: float, insulin_u_per_min: float,
             ip_u_per_min: float = 0.0, minutes: int = 5) -> None:
        """Advance ``minutes``: SC bolus in minute one, SC and plasma (``ip``) rates held."""
        run_minutes(self.x, self.p, self.st, float(cho_g), float(bolus_u),
                    float(insulin_u_per_min), float(ip_u_per_min), int(minutes))
