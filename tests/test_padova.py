"""
padova.py on its own, and how the simulator feeds it: a state driven to zero recovers,
and a dose aimed at a step Padova has already integrated reaches it one step later.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import padova  # noqa: E402
from simulator import T1DMSimulator, gamma_curve  # noqa: E402


def _patient(seed: int = 0) -> tuple:
    return padova.sample_patient(np.random.default_rng(seed), padova.load_population())


def test_glucose_driven_to_zero_recovers():
    params, x0 = _patient()
    eng = padova.Padova(params, x0)
    eng.step(0.0, 200.0, eng.basal_u_per_min, minutes=600)
    assert eng.bg < 1.0 and np.all(eng.x[list(padova.NONNEGATIVE)] >= 0.0)
    eng.step(100.0, 0.0, 0.0, minutes=600)
    assert eng.bg > 20.0, f"glucose stayed frozen at {eng.bg:.2f}"


def test_therapy_holds_and_returns_to_gb():
    params, x0 = _patient(1)
    basal, icr, cf = padova.therapy(params, x0)
    assert basal > 0 and icr > 0 and cf > 0
    eng = padova.Padova(params, x0)
    eng.step(50.0, 50.0 / icr, basal / 1440.0, minutes=padova.THERAPY_MEAL_MIN)
    assert abs(eng.bg - params["Gb"]) < 0.5


def test_a_dose_at_an_integrated_step_lands_on_the_next():
    sim = T1DMSimulator(seed=2)
    sim.generate()
    past = sim.state.current_idx - 1
    nxt = sim._padova_idx
    assert nxt == sim.state.current_idx
    before_cho, before_bolus = sim._cho[nxt], sim._sc_bolus[nxt]
    sim.inject_carbs(15.0, 100.0, 0.0, 0.0, start_idx=past)
    sim.inject_curve(gamma_curve(2.0, 2.0, 30.0, 240.0), past, 'bolus')
    assert abs(sim._cho[nxt] - before_cho - 15.0) < 1e-6
    assert abs(sim._sc_bolus[nxt] - before_bolus - 2.0) < 1e-6
