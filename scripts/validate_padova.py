"""Check padova.py against simglucose's UVA/Padova ODE on its 30 virtual patients.

One 48 h scenario of meals, boluses, missed boluses and basal changes, fed per minute and
per 5 minutes (insulin averaged). Needs: pip install --no-deps 'simglucose>=0.2.11'.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from padova import N_STATES, PARAM_NAMES, Padova  # noqa: E402


def _install_shims() -> None:
    """simglucose imports gym (RL wrapper only) and pkg_resources (gone in setuptools>=81)."""
    gym, envs, reg = (types.ModuleType(n) for n in ("gym", "gym.envs", "gym.envs.registration"))
    setattr(reg, "register", lambda *a, **k: None)
    setattr(gym, "envs", envs)
    setattr(envs, "registration", reg)
    sys.modules.setdefault("gym", gym)
    sys.modules.setdefault("gym.envs", envs)
    sys.modules.setdefault("gym.envs.registration", reg)

    def resource_filename(package: str, resource: str) -> str:
        spec = importlib.util.find_spec(package)
        assert spec is not None and spec.origin is not None
        return os.path.join(os.path.dirname(spec.origin), resource)

    pr = types.ModuleType("pkg_resources")
    setattr(pr, "resource_filename", resource_filename)
    sys.modules["pkg_resources"] = pr


def scenario(cr: np.ndarray, basal: np.ndarray, minutes: int) -> tuple:
    """Per-minute carbs (g), boluses (U) and basal rate (U/min), shape (minutes, N)."""
    n = len(cr)
    cho, bolus = np.zeros((minutes, n)), np.zeros((minutes, n))
    rate = np.tile(basal, (minutes, 1))
    day = 1440
    for t, g, bolused in ((7 * 60, 45, True), (12 * 60 + 30, 70, True), (16 * 60, 20, False),
                          (19 * 60, 85, True), (day + 7 * 60, 60, True),
                          (day + 13 * 60, 40, True), (day + 19 * 60, 90, False)):
        cho[t] = g
        if bolused:
            bolus[t] = g / cr
    bolus[22 * 60] += 1.5
    rate[day + 2 * 60: day + 5 * 60] = 0.0
    rate[day + 15 * 60: day + 17 * 60] *= 2.0
    return cho, bolus, rate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hours", type=int, default=48)
    args = ap.parse_args()
    _install_shims()
    import pandas as pd
    import simglucose
    from simglucose.patient.t1dpatient import Action, T1DPatient

    pdir = os.path.join(os.path.dirname(str(simglucose.__file__)), "params")
    vp = pd.read_csv(os.path.join(pdir, "vpatient_params.csv"))
    quest = pd.read_csv(os.path.join(pdir, "Quest.csv")).set_index("Name")
    names = vp["Name"].tolist()
    params = {k: vp[k].to_numpy(float) for k in PARAM_NAMES}
    x0 = vp[[c for c in vp.columns if c.startswith("x0_")]].to_numpy(float).T
    assert x0.shape[0] == N_STATES
    cr = quest.loc[names, "CR"].to_numpy(float)
    basal = params["u2ss"] * params["BW"] / 6000.0
    minutes = args.hours * 60
    cho, bolus, rate = scenario(cr, basal, minutes)
    ins = rate + bolus

    Padova({k: v[0] for k, v in params.items()}, x0[:, 0]).step(0, 0, 0)  # compile before timing
    ours = np.empty((minutes, len(names)))
    t0 = time.perf_counter()
    for j in range(len(names)):
        pt = Padova({k: v[j] for k, v in params.items()}, x0[:, j])
        for t in range(minutes):
            pt.step(cho[t, j], bolus[t, j], rate[t, j], minutes=1)
            ours[t, j] = pt.gsub
    t_ours = time.perf_counter() - t0

    blocks = minutes // 5

    def per_block(a, how):
        return how(a[:blocks * 5].reshape(blocks, 5, -1), axis=1)

    cho5, bolus5, rate5 = per_block(cho, np.sum), per_block(bolus, np.sum), per_block(rate, np.mean)
    fast = np.empty((blocks, len(names)))
    t0 = time.perf_counter()
    for j in range(len(names)):
        pt = Padova({k: v[j] for k, v in params.items()}, x0[:, j])
        for t in range(blocks):
            pt.step(cho5[t, j], bolus5[t, j], rate5[t, j])
            fast[t, j] = pt.gsub
    t_fast = time.perf_counter() - t0

    ref = np.empty_like(ours)
    t0 = time.perf_counter()
    for j, name in enumerate(names):
        pt = T1DPatient.withName(name)
        for t in range(minutes):
            pt.step(Action(CHO=float(cho[t, j]), insulin=float(ins[t, j])))
            ref[t, j] = pt.observation.Gsub
    t_ref = time.perf_counter() - t0

    err = ours - ref
    ferr = fast - ref[4::5][:blocks]
    rmse, mae = np.sqrt(np.mean(err ** 2, axis=0)), np.max(np.abs(err), axis=0)
    frmse, fmae = np.sqrt(np.mean(ferr ** 2, axis=0)), np.max(np.abs(ferr), axis=0)
    print(f"{'patient':16s} {'1min rmse':>9s} {'max|d|':>8s} {'5min-in rmse':>9s} {'max|d|':>8s} "
          f"{'ref min':>8s} {'ref max':>8s}")
    for j, name in enumerate(names):
        print(f"{name:16s} {rmse[j]:9.4f} {mae[j]:8.4f} {frmse[j]:9.4f} {fmae[j]:8.4f} "
              f"{ref[:, j].min():8.1f} {ref[:, j].max():8.1f}")
    for label, r, m in (("1-min inputs", rmse, mae), ("5-min inputs", frmse, fmae)):
        print(f"{label}: rmse median {np.median(r):.4f} max {r.max():.4f}; "
              f"max|d| {m.max():.4f} mg/dL")
    month = 30 * 24 * 60 / minutes
    print(f"s per patient-month: simglucose {t_ref * month / len(names):.1f}, "
          f"ours, 1-min calls {t_ours * month / len(names):.4f}, "
          f"5-min calls {t_fast * month / len(names):.4f}")


if __name__ == "__main__":
    main()
