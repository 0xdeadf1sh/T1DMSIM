"""
Tests for patient generation.

Verifies that:
- Skills are within expected [SKILL_MIN, SKILL_MAX] range
- Derived parameters are physiologically plausible
- Basal dose is tied to HGO and ICR (not independently sampled)
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulator import (
    generate_patient, SKILL_MIN, SKILL_MAX,
    BOLUS_VARIANTS, BASAL_VARIANTS, BASAL_DOSE_INTERVAL_HOURS,
    ICR_MISTUNE_LOG_SIGMA, CF_MISTUNE_LOG_SIGMA, analogue_absorption_factor,
)
import padova  # noqa: E402


def make_patient(seed: int = 0):
    rng = np.random.default_rng(seed)
    return generate_patient(rng)


class TestSkillRange:
    def test_skills_within_bounds(self):
        """All four skills stay within [SKILL_MIN, SKILL_MAX]."""
        for seed in range(50):
            p = make_patient(seed)
            for attr in ['dietary_discipline', 'attentiveness',
                         'dosing_competence', 'lifestyle_consistency']:
                val = getattr(p, attr)
                assert SKILL_MIN <= val <= SKILL_MAX, (
                    f"seed={seed}: {attr}={val:.3f} outside [{SKILL_MIN}, {SKILL_MAX}]")

    def test_skills_span_reasonable_range(self):
        """The patient population must cover a wide skill spread, not cluster
        near the mean. Empirical distribution over 500 seeds:
        mean=0.49, std=0.15, min=0.25 (clamp), max=0.86. Bounds set so a
        degenerate generator that produced near-constant skills would fail
        but the real distribution comfortably passes."""
        skills = [make_patient(s).dietary_discipline for s in range(200)]
        assert min(skills) < 0.40, (
            f"No clearly low-skill patients generated (min={min(skills):.3f})")
        assert max(skills) > 0.72, (
            f"No clearly high-skill patients generated (max={max(skills):.3f})")
        assert np.std(skills) > 0.10, (
            f"Skill distribution too narrow (std={np.std(skills):.3f})")


class TestPhysiologicalParameters:
    def test_icr_positive(self):
        """ICR (insulin-to-carb ratio) is always positive."""
        for seed in range(30):
            p = make_patient(seed)
            assert p.icr > 0, f"seed={seed}: ICR={p.icr} is not positive"

    def test_correction_factor_positive(self):
        for seed in range(30):
            p = make_patient(seed)
            assert p.correction_factor > 0

    def test_padova_patient_is_admissible_and_at_steady_state(self):
        """Each patient carries a Padova parameter set inside the widened adult range,
        whose x0 is a fixed point under its steady basal."""
        pop = padova.load_population()
        lo = np.array(pop["lo"]) / padova.SAMPLE_RANGE_WIDEN
        hi = np.array(pop["hi"]) * padova.SAMPLE_RANGE_WIDEN
        s = padova.INSULIN_POTENCY_SCALE
        unscale = {"Vmx": 1 / s, "kp3": 1 / s, "u2ss": s}
        for seed in range(20):
            p = make_patient(seed)
            speed = analogue_absorption_factor(p.bolus_type)
            own = unscale | {"kd": 1 / speed, "ka1": 1 / speed, "ka2": 1 / speed}
            v = np.array([p.padova[k] * own.get(k, 1.0) for k in pop["names"]])
            assert np.all(v >= lo) and np.all(v <= hi), f"seed={seed}: outside the range"
            assert p.body_weight_kg == p.padova["BW"]
            eng = padova.Padova(p.padova, p.padova_x0)
            eng.step(0.0, 0.0, eng.basal_u_per_min, minutes=600)
            assert abs(eng.bg - p.padova["Gb"]) < 1e-6, f"seed={seed}: not at steady state"

    def test_therapy_settings_scatter_around_the_derived_ones(self):
        ratios = []
        for seed in range(40):
            p = make_patient(seed)
            _, icr, cf = padova.therapy(p.padova, p.padova_x0)
            ratios.append((p.icr / icr, p.correction_factor / cf))
        log_r = np.log(np.array(ratios))
        sigma = np.array([ICR_MISTUNE_LOG_SIGMA, CF_MISTUNE_LOG_SIGMA])
        assert np.all(np.abs(np.median(log_r, axis=0)) < sigma)
        assert np.all(np.abs(log_r.std(axis=0) / sigma - 1) < 0.4)

    def test_basal_duration_matches_assigned_analogue(self):
        """Each patient is assigned one long-acting basal analogue; its PK
        action duration must equal that analogue's action_hours, and the
        injection cadence is once-daily (decoupled from the action duration)."""
        for seed in range(200):
            p = make_patient(seed)
            assert p.basal_type in BASAL_VARIANTS, (
                f"seed={seed}: unknown basal_type {p.basal_type!r}")
            expected = BASAL_VARIANTS[p.basal_type]["action_hours"]
            assert p.basal_duration_hours == expected, (
                f"seed={seed}: basal_duration_hours={p.basal_duration_hours:.2f} "
                f"!= {p.basal_type} action_hours={expected}")
            assert p.basal_dose_interval_hours == BASAL_DOSE_INTERVAL_HOURS
            assert p.bolus_type in BOLUS_VARIANTS, (
                f"seed={seed}: unknown bolus_type {p.bolus_type!r}")

    def test_both_insulin_analogues_appear(self):
        """Across many seeds every bolus and basal analogue must be assigned; a
        degenerate selector returning a constant would fail this."""
        bolus = {make_patient(s).bolus_type for s in range(300)}
        basal = {make_patient(s).basal_type for s in range(300)}
        assert bolus == set(BOLUS_VARIANTS), (
            f"missing bolus analogues: {set(BOLUS_VARIANTS) - bolus}")
        assert basal == set(BASAL_VARIANTS), (
            f"missing basal analogues: {set(BASAL_VARIANTS) - basal}")


class TestBehavioralParameters:
    def test_high_skill_patients_have_shorter_cgm_interval(self):
        """More attentive patients check their CGM more often."""
        low_skill_intervals = []
        high_skill_intervals = []
        for seed in range(200):
            p = make_patient(seed)
            if p.attentiveness < 0.65:
                low_skill_intervals.append(p.cgm_check_interval_min)
            elif p.attentiveness > 0.80:
                high_skill_intervals.append(p.cgm_check_interval_min)

        if low_skill_intervals and high_skill_intervals:
            assert np.mean(low_skill_intervals) > np.mean(high_skill_intervals), (
                "Less attentive patients should check CGM less frequently")

    def test_meal_gi_skill_relationship(self):
        """More dietary discipline → lower mean meal GI."""
        patients = [make_patient(s) for s in range(200)]
        low_disc = [p for p in patients if p.dietary_discipline < 0.65]
        high_disc = [p for p in patients if p.dietary_discipline > 0.80]
        if low_disc and high_disc:
            assert np.mean([p.meal_gi_mean for p in low_disc]) > \
                   np.mean([p.meal_gi_mean for p in high_disc])
