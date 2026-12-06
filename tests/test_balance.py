"""
Balance under ideal dosing: the Padova steady basal holds BG at Gb, and a bolus at the
derived ICR returns a meal to Gb at five hours. Each test also checks a mis-dose shows.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import padova  # noqa: E402
import simulator  # noqa: E402
from simulator import (BASAL_DOSE_MAX_FRAC, BASAL_DOSE_MIN_FRAC, DT_MINUTES,  # noqa: E402
                       PADOVA_GI_REF, T1DMSimulator, bolus_pk_for_dose, gamma_curve)


@pytest.fixture
def isolated_biology(monkeypatch):
    """Switch off every modulator of the Padova parameters and every source of noise."""
    for name in ('POSTPRANDIAL_IR_PENALTY_FACTOR', 'SITE_QUALITY_SIGMA_BASE',
                 'GLUCOTOX_MAX_IS_INCREASE', 'CARB_ABSORPTION_NOISE_SIGMA',
                 'INSULIN_ABSORPTION_NOISE_SIGMA', 'DAWN_HGO_AMPLITUDE_MEAN',
                 'DAWN_HGO_AMPLITUDE_SIGMA', 'NIGHT_HGO_DIP_AMPLITUDE_MEAN',
                 'NIGHT_HGO_DIP_AMPLITUDE_SIGMA', 'IS_MORNING_AMPLITUDE', 'IS_EVENING_AMPLITUDE',
                 'IS_NIGHT_DIP_AMPLITUDE', 'IS_DAILY_DRIFT_SIGMA', 'IS_FAST_NOISE_SIGMA'):
        monkeypatch.setattr(simulator, name, 0.0)


def _quiet_pump_sim(seed: int, basal_scale: float = 1.0) -> tuple:
    """A sensor-augmented pump patient at Gb on its exact steady basal, behaviour off."""
    sim = T1DMSimulator(seed=seed)
    p, s = sim.patient, sim.state
    basal, icr, _ = padova.therapy(p.padova, p.padova_x0)
    p.modality, p.pump_low_suspend = "sap", False
    p.basal_dose = basal * basal_scale
    p.pump_basal_shape = np.ones(24)
    sim._pending_events = []
    sim.behaviour_enabled = False
    s.pump_day_factor = 1.0
    s.is_sick, s.illness_is_factor = False, 1.0
    s.alcohol_effects, s.stress_effects, s.meal_hgo_effects = [], [], []
    sim._init_physiology(p.padova["Gb"])
    return sim, icr


def _run(sim: T1DMSimulator, minutes: float) -> np.ndarray:
    return np.array([sim.generate()['bg'] for _ in range(int(minutes) // DT_MINUTES)])


class TestPerfectBalance:
    def test_steady_basal_holds_gb(self, isolated_biology):
        for seed in (0, 1, 2):
            sim, _ = _quiet_pump_sim(seed)
            gb = sim.patient.padova["Gb"]
            bg = _run(sim, 12 * 60)
            assert np.max(np.abs(bg - gb)) < 0.5, f"seed={seed}: drifted to {bg[-1]:.1f} from {gb:.1f}"
            no_basal, _ = _quiet_pump_sim(seed, basal_scale=0.0)
            assert _run(no_basal, 8 * 60)[-1] - gb > 30.0, f"seed={seed}: no basal did not rise"

    def test_meal_bolus_balance(self, isolated_biology):
        def bg_after_meal(seed: int, bolus_scale: float) -> tuple:
            sim, icr = _quiet_pump_sim(seed)
            idx = sim.state.current_idx
            units = 50.0 / icr * bolus_scale
            sim.inject_carbs(50.0, PADOVA_GI_REF, 0.0, 0.0, start_idx=idx)
            sim.inject_curve(gamma_curve(units, *bolus_pk_for_dose(units)), idx, 'bolus')
            return _run(sim, 300)[-1], sim.patient.padova["Gb"]

        for seed in (0, 3):
            matched, gb = bg_after_meal(seed, 1.0)
            assert abs(matched - gb) < 5.0, f"seed={seed}: matched bolus ends at {matched:.1f}"
            assert matched - bg_after_meal(seed, 2.0)[0] > 15.0
            assert bg_after_meal(seed, 0.5)[0] - matched > 15.0

    def test_basal_dose_tracks_the_steady_basal(self):
        ratios = []
        for seed in range(40):
            p = T1DMSimulator(seed=seed).patient
            ratios.append(p.basal_dose / padova.therapy(p.padova, p.padova_x0)[0])
        ratios = np.array(ratios)
        assert np.all(ratios >= BASAL_DOSE_MIN_FRAC - 1e-9)
        assert np.all(ratios <= BASAL_DOSE_MAX_FRAC + 1e-9)
        assert 0.85 < np.median(ratios) < 1.15
