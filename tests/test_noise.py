"""Tests for the CGM and glucose-flux noise and the stream they draw from."""

import copy
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import simulator as S  # noqa: E402
from simulator import STEPS_PER_DAY, T1DMSimulator  # noqa: E402


def _quiet(seed: int) -> T1DMSimulator:
    sim = T1DMSimulator(seed=seed)
    sim._pending_events = []
    sim.behaviour_enabled = False
    return sim


def test_noise_stream_never_draws_from_the_behaviour_stream(monkeypatch):
    ref = T1DMSimulator(seed=3).rng.bit_generator.state
    monkeypatch.setattr(S, 'FLUX_NOISE_SIGMA_G_PER_HR', 0.0)
    monkeypatch.setattr(S, 'FLUX_NOISE_LOG_SIGMA', 0.0)
    assert T1DMSimulator(seed=3).rng.bit_generator.state == ref


def test_flux_moves_bg_but_not_the_doses(monkeypatch):
    on = _quiet(4)
    on_out = [on.generate() for _ in range(STEPS_PER_DAY)]
    monkeypatch.setattr(S, 'FLUX_NOISE_SIGMA_G_PER_HR', 0.0)
    off = _quiet(4)
    off_out = [off.generate() for _ in range(STEPS_PER_DAY)]
    for k in ('total_carb_true', 'total_insulin_true'):
        assert np.array_equal([s[k] for s in on_out], [s[k] for s in off_out])
    assert not np.allclose([s['bg'] for s in on_out], [s['bg'] for s in off_out])


def test_copies_share_the_noise_whatever_their_doses():
    sim = _quiet(5)
    for _ in range(12):
        sim.generate()
    a, b = copy.deepcopy(sim), copy.deepcopy(sim)
    b.inject_bolus(4.0, b.patient.bolus_type, 1.0, start_idx=b.state.current_idx)
    for _ in range(48):
        a.generate()
        b.generate()
        assert a._ar_flux == b._ar_flux and a._ar_cgm == b._ar_cgm
    assert a.state.bg != b.state.bg


def test_per_patient_flux_sd_is_lognormal_about_the_constant():
    sig = np.array([T1DMSimulator(seed=s)._flux_sigma for s in range(300)])
    logs = np.log(sig / S.FLUX_NOISE_SIGMA_G_PER_HR)
    assert logs.mean() == pytest.approx(0.0, abs=0.06)
    assert logs.std(ddof=1) == pytest.approx(S.FLUX_NOISE_LOG_SIGMA, rel=0.15)
