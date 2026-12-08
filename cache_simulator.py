"""Pre-generate a pool of post-warmup simulator trajectories to disk.

One .b2nd per context and tail channel, plus icr.npy, skills.npy, modality.npy, the stats, a
meta.json sentinel and a DATASET.md render. Row geometry is SPEC/cache.md: a row whose
CONTEXT touches a BG rail is re-seeded, --hypo-oversample biases a fixed fraction."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from typing import Any

import numpy as np

# Run-from-repo-root convenience: make ``import simulator`` resolve regardless
# of the caller's CWD.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import blosc2

import simulator
from simulator import (BG_CLAMP_MIN, BG_CLAMP_MAX, BOLUS_VARIANTS, DT_MINUTES,
                       EVENT_CHANNELS, MODALITY_CODES, SIMULATOR_WARMUP_HOURS,
                       STEPS_PER_DAY, T1DMSimulator)


# ============================================================================
# CHANNELS
# ============================================================================

CHANNEL_NAMES = (
    'bg_observed',
    'total_carb',  # the curve the patient's logged grams and GI build, not the true one
    'total_insulin',
    'insulin_resistance',
    'hgo',
    'hour_of_day',
    'day',
)
# The tails additionally carry true BG and the basal/bolus split, FROZEN order.
TAIL_CHANNEL_NAMES = (
    'bg_observed',
    'bg',
    'total_carb',
    'total_insulin',
    'basal_insulin',
    'bolus_insulin',
    'insulin_resistance',
    'hgo',
    'hour_of_day',
    'day',
)
CHANNEL_DTYPES: dict[str, Any] = {
    'bg_observed': np.float32,
    'bg': np.float32,
    'total_carb': np.float32,
    'total_insulin': np.float32,
    'basal_insulin': np.float32,
    'bolus_insulin': np.float32,
    'insulin_resistance': np.float32,
    'hgo': np.float32,
    'hour_of_day': np.float32,
    'day': np.int32,
} | {c: np.float32 for c in EVENT_CHANNELS}


def channel_names(events: bool) -> tuple[str, ...]:
    """Cached context channels; ``--events`` appends the point doses after the curves."""
    return CHANNEL_NAMES + (EVENT_CHANNELS if events else ())


def tail_channel_names(events: bool) -> tuple[str, ...]:
    """Per-step tail channels; ``--events`` appends the point doses after the curves."""
    return TAIL_CHANNEL_NAMES + (EVENT_CHANNELS if events else ())


PATCH_SIZE = 6                                              # inference.md §11
MAX_CONTEXT_PATCHES = 336                                   # 7 d of context
DEFAULT_CONTEXT_STEPS = MAX_CONTEXT_PATCHES * PATCH_SIZE    # 2016
DEFAULT_TAIL_HOURS = 8  # a lower bound per consumer horizon (cache.md §1)
DEFAULT_TAIL_STEPS = DEFAULT_TAIL_HOURS * 60 // DT_MINUTES  # 96
DEFAULT_WARMUP_OFFSET_STEPS = STEPS_PER_DAY  # drawn per row: a uniform boundary hour

# The index IS the arm's identity; a 2x2 factorial over the two boundary doses.
TAIL_ARMS = ('none', 'bolus', 'carbs', 'bolus_carbs')
N_TAIL_ARMS = len(TAIL_ARMS)

# Keyed with the row seed: a boundary dose never draws from self.rng or _log_rng.
TAIL_DOSE_SEED_STREAM = 1000033
TAIL_BOLUS_U_RANGE = (0.5, 20.0)     # log-uniform
TAIL_CARB_G_RANGE = (5.0, 120.0)     # log-uniform
TAIL_CARB_GI_RANGE = (0.0, 100.0)    # uniform
TAIL_DOSE_REDRAWS = 8  # boundary doses tried against the tail floor before the row is re-drawn

# Patient skills, FROZEN column order, written to skills.npy like icr.npy.
SKILL_NAMES = ('dietary_discipline', 'attentiveness', 'dosing_competence',
               'lifestyle_consistency')
SKILLS_FILE = 'skills.npy'
MODALITY_FILE = 'modality.npy'  # int8 per row, simulator.MODALITY_CODES

# Minutes after the boundary at which DATASET.md reports each arm's mean BG.
TAIL_REPORT_OFFSETS_MIN = (30, 60, 120, 240, 480)


# ============================================================================
# CACHE / COMPRESSION PARAMETERS
# ============================================================================

CACHE_FORMAT_VERSION = 'blosc2-ndarray-v5'
DEFAULT_ROWS_PER_CHUNK = 32
DEFAULT_ZSTD_CLEVEL = 5
# blosc2 chunks must fit a signed 32-bit byte count (the C-extension ceiling).
_BLOSC2_MAX_CHUNK_BYTES = 2**31 - 1
# Transcode a staging channel in row-blocks of about this many bytes so a
# 266 GB/channel pool (100M patients) never has to fit a whole channel in RAM,
# while each block still spans many chunks for blosc2 to compress in parallel.
_TRANSCODE_BLOCK_BYTES = 256 * 1024 * 1024

# ============================================================================
# GENERATION DEFAULTS
# ============================================================================

DEFAULT_WARMUP_HOURS = SIMULATOR_WARMUP_HOURS  # fixed lead-in, before the row's own offset
DEFAULT_MAX_ATTEMPTS = 50    # soft cap: budget for meeting the hypo target per row
# Extra draws devoted purely to finding a rail-VALID trajectory once the hypo
# budget is spent, before giving up and raising. Validity is a hard requirement,
# so this backstops the (essentially unreachable) case of a run of rail-hitters.
_VALIDITY_HARD_EXTRA = 250
DEFAULT_HYPO_MIN_FRAC = 0.05 # min fraction of time < 70 mg/dL for a hypo-designated row
DEFAULT_RAIL_HIGH = BG_CLAMP_MAX - 1.0  # the ceiling a context may not sit pinned against
DEFAULT_RAIL_PIN_MIN = 60.0  # a context with this long a run at or above rail_high is discarded
DEFAULT_TAIL_REJECT_BELOW = 10.0  # re-draw a row whose any-arm tail bg_observed dips below; 0 = off
DEFAULT_RAIL_LOW = BG_CLAMP_MIN + 1.0   # [CF] was a hardcoded 41, which discarded every trajectory reaching a severe low — precisely the population this corpus now exists to teach. Both rails are DERIVED so a future clamp change cannot desynchronise them; the filter only ever meant to drop rows pinned flat against a clamp.

# Event-detection thresholds (mirrors the README's meal detector: upward
# threshold-crossings with a refractory window).
MEAL_CARB_THRESHOLD_G = 1.0       # a meal step appears > 1 g/step of carb
BOLUS_EVENT_THRESHOLD_U = 0.02    # a bolus onset crosses this U/step
EVENT_REFRACTORY_MIN = 30.0       # min gap between counted events

# Glycemic-band edges (mg/dL) for the temporal class ratios and TIR/TBR/TAR.
BG_SEVERE_LOW = 54.0
BG_LOW = 70.0
BG_HIGH = 180.0
BG_VERY_HIGH = 250.0

# 1 mg/dL histogram over the CGM clamp span, accumulated during the transcode
# pass to recover pooled percentiles/median without holding every reading in RAM.
BG_HIST_EDGES = np.arange(BG_CLAMP_MIN, BG_CLAMP_MAX + 1.0, 1.0)  # derived, never a literal: a hardcoded 40 floor silently drops every sub-40 reading from the pooled percentiles while still counting it in n

# Path (relative to this file) to the diff report's machine-readable baseline.
DEFAULT_BASELINE_STATS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'diff', 'stats.json'
)


def _kovatchev_numerators(bg: np.ndarray) -> tuple[float, float]:
    """Sum of the Kovatchev (1997) LBGI/HBGI per-reading risk terms over ``bg``.

    Matches ``diff/build_report.kovatchev_risk``: f = 1.509*(ln(bg)^1.084 - 5.381),
    left/hypo risk 10*min(f,0)^2, right/hyper risk 10*max(f,0)^2. Returns the
    *sums* so the caller divides by the pooled reading count to get LBGI/HBGI.
    """
    # Clinical domain floor is 20 mg/dL (SPEC/invariants.md, and T1DMDROID's
    # CLINICAL_BG_CLAMP_MIN). The old 1.0 guard was merely an ln() safety net and
    # was unreachable while BG could not fall below 40; it is reachable now.
    f = 1.509 * (np.log(np.clip(bg, 20.0, None)) ** 1.084 - 5.381)
    rl = 10.0 * np.minimum(f, 0.0) ** 2
    rh = 10.0 * np.maximum(f, 0.0) ** 2
    return float(rl.sum(dtype=np.float64)), float(rh.sum(dtype=np.float64))


# ============================================================================
# NORMALIZATION STATS (consumed by the T1DMAI model; self-contained -- no T1DMAI
# import). Emits normalization_stats.json alongside meta.json.
# ============================================================================

# Model risk space, f(40) = -sqrt(10), f(400) = +sqrt(10), mirrors T1DMAI/utils; f(1) = -12.31.
NORM_BG_RISK_SCALE = 2.2211457449985317
NORM_BG_RISK_POWER = 1.084
NORM_BG_RISK_OFFSET = 5.540076976170212

# File name of the emitted 3-channel {mean, std} stats the T1DMAI model reads.
NORM_STATS_FILE = 'normalization_stats.json'

# Every signal channel T1DMAI normalizes; _norm_forward gives the space each is fit in.
NORM_CHANNEL_SOURCES: dict[str, str] = {
    'bg_observed': 'bg_absolute',
    'total_carb': 'carb_intake',
    'total_insulin': 'insulin_combined',
}
# The events layout's fitted channels: bg plus the three doses, log1p like the curves.
NORM_STATS_EVENTS_FILE = 'normalization_stats_events.json'
NORM_EVENT_DOSES = ('carb_g', 'bolus_u', 'basal_u')
# A point dose is far sparser than a curve; this caps its largest value at 12 sigma.
NORM_EVENT_Z_MAX = 12.0


def _norm_bg_risk(bg: np.ndarray) -> np.ndarray:
    """Kovatchev risk transform of raw mg/dL ``bg``, as ``T1DMAI/utils.kovatchev_f_np``.

    Clips to ``[BG_CLAMP_MIN, BG_CLAMP_MAX]``; ``f(40) = -sqrt(10)``, ``f(400) = +sqrt(10)``,
    so the output range is ``[f(1), f(400)] = [-12.31, +3.16]``. Returns float64.
    """
    g = np.clip(np.asarray(bg, dtype=np.float64), BG_CLAMP_MIN, BG_CLAMP_MAX)
    return NORM_BG_RISK_SCALE * (np.log(g) ** NORM_BG_RISK_POWER - NORM_BG_RISK_OFFSET)


def _norm_forward(cache_name: str, block: np.ndarray) -> np.ndarray:
    """Forward transform for the normalization-stats fit of ``cache_name``.

    ``bg_observed`` -> Kovatchev risk space; every other channel ->
    ``log1p(max(x, 0))``, mirroring ``T1DMAI/normalization.SPARSE_LOG1P_CHANNELS``.
    Returns the flattened float64 transformed values."""
    v = np.asarray(block, dtype=np.float64).reshape(-1)
    if cache_name.removeprefix('tail_') == 'bg_observed':
        return _norm_bg_risk(v)
    return np.log1p(np.maximum(v, 0.0))


def _norm_sources(events: bool) -> dict[str, str]:
    """Staged array name -> normalization channel, over the context and its tails."""
    base = dict(NORM_CHANNEL_SOURCES) | ({c: c for c in NORM_EVENT_DOSES} if events else {})
    return base | {f'tail_{name}': norm for name, norm in base.items()}


def _split_norm_acc(
    norm_acc: dict[str, dict[str, float]],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]] | None]:
    """(curves accumulators, events accumulators or None); bg belongs to both."""
    curves = {n: a for n, a in norm_acc.items() if n not in NORM_EVENT_DOSES}
    doses = {n: a for n, a in norm_acc.items() if n in NORM_EVENT_DOSES}
    return curves, ({'bg_absolute': norm_acc['bg_absolute']} | doses) if doses else None


def _finalize_norm_stats(
    norm_acc: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Reduce the power-sum accumulators to the T1DMAI ``{name: {mean, std}}`` contract.

    ``std`` is the SAMPLE std ``sqrt(M2 / (n - 1))``, as ``T1DMAI/normalization._finalize_stats``.
    A point-dose channel's std is floored so its largest value sits at NORM_EVENT_Z_MAX.
    """
    stats: dict[str, dict[str, float]] = {}
    for name, a in norm_acc.items():
        n = a['n']
        mean = a['sum'] / n if n else 0.0
        m2 = (a['sum_sq'] - (a['sum'] * a['sum']) / n) if n else 0.0
        std = float(np.sqrt(max(m2, 0.0) / max(n - 1, 1)))
        if name in NORM_EVENT_DOSES:
            std = max(std, (a['max'] - mean) / NORM_EVENT_Z_MAX)
        # A zero std is an ABSENT channel, and T1DMAI refuses such a stats file.
        if not (std > 0.0):
            raise ValueError(
                f"normalization channel {name!r} fitted std={std!r} over n={n} "
                f"values: the built window contains no variation in it at all. "
                f"A sparse channel needs a pool long enough to hold its events "
                f"-- raise --context-steps or --pool-size. T1DMAI rejects a stats "
                f"file with a non-positive std, so this cache would not load."
            )
        stats[name] = {'mean': float(mean), 'std': std}
    return stats


@dataclasses.dataclass(frozen=True)
class RowConfig:
    """Per-row geometry and rejection-sampling knobs, shared read-only across workers."""
    warmup_steps: int
    context_steps: int
    max_attempts: int
    rail_high: float
    rail_low: float
    hypo_prob: float
    hypo_min_frac: float
    hypo_threshold: float
    seed_salt: int
    event_refractory_steps: int
    events: bool = False
    tail_steps: int = DEFAULT_TAIL_STEPS
    warmup_offset_steps: int = DEFAULT_WARMUP_OFFSET_STEPS
    tail_reject_below: float = 0.0
    rail_pin_min: float = DEFAULT_RAIL_PIN_MIN
    modality: str = 'mixed'


MODALITIES = ('mixed', 'mdi', 'sap', 'aid')


def modality_shares(modality: str) -> tuple[float, float]:
    """(MDI share, AID share of pumps) for a ``--modality`` choice; mixed is the simulator's."""
    ns = T1DMSimulator.__init__.__globals__
    aid = ns['PUMP_AID_FRACTION']
    shares = {'mixed': (ns['MODALITY_MDI_FRACTION'], aid), 'mdi': (1.0, 0.0),
              'sap': (0.0, 0.0), 'aid': (0.0, 1.0)}
    if modality not in shares:
        raise ValueError(f'modality must be one of {MODALITIES}, got {modality!r}')
    return shares[modality]


def _new_simulator(seed: int, modality: str) -> T1DMSimulator:
    """A simulator whose patient is drawn at ``modality``'s shares, set only for the draw."""
    if modality == 'mixed':
        return T1DMSimulator(seed=seed)
    ns = T1DMSimulator.__init__.__globals__  # the namespace generate_patient reads
    keys = ('MODALITY_MDI_FRACTION', 'PUMP_AID_FRACTION')
    saved = tuple(ns[k] for k in keys)
    ns.update(zip(keys, modality_shares(modality)))
    try:
        return T1DMSimulator(seed=seed)
    finally:
        ns.update(zip(keys, saved))


@dataclasses.dataclass(frozen=True)
class RowDraws:
    """The row's draws off the dedicated dose stream, in their frozen order."""
    warmup_offset: int
    bolus_u: float
    carb_g: float
    carb_gi: float


@dataclasses.dataclass(frozen=True)
class BoundaryDose:
    """One row's boundary dose: intended units, true grams, and what got logged."""
    bolus_u: float
    analogue: str
    site_factor: float
    carb_g: float
    carb_gi: float
    logged_carb_g: float
    logged_carb_gi: float


def _log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    """Log-uniform draw on ``[lo, hi]``, one uniform deep.

    A degenerate range returns ``lo`` and still spends its draw, so pinning a range
    leaves every later draw of the frozen order where production puts it.
    """
    u = float(rng.uniform(0.0, 1.0))
    if hi <= lo:
        return float(lo)
    return float(np.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))


def row_draws(seed: int, cfg: RowConfig) -> RowDraws:
    """The row's warm-up offset and boundary doses, off a stream keyed on ``seed``."""
    rng = np.random.default_rng([TAIL_DOSE_SEED_STREAM, int(seed)])
    warmup_offset = int(rng.integers(0, max(1, cfg.warmup_offset_steps)))
    bolus_u = _log_uniform(rng, *TAIL_BOLUS_U_RANGE)
    carb_g = _log_uniform(rng, *TAIL_CARB_G_RANGE)
    carb_gi = float(rng.uniform(*TAIL_CARB_GI_RANGE))
    return RowDraws(warmup_offset, bolus_u, carb_g, carb_gi)


def redraw_dose(seed: int, k: int, draws: RowDraws) -> RowDraws:
    """The row's ``k``-th replacement boundary dose; the warm-up offset is kept."""
    rng = np.random.default_rng([TAIL_DOSE_SEED_STREAM, int(seed), int(k)])
    bolus_u = _log_uniform(rng, *TAIL_BOLUS_U_RANGE)
    carb_g = _log_uniform(rng, *TAIL_CARB_G_RANGE)
    carb_gi = float(rng.uniform(*TAIL_CARB_GI_RANGE))
    return RowDraws(draws.warmup_offset, bolus_u, carb_g, carb_gi)


def boundary_dose(sim: T1DMSimulator, draws: RowDraws) -> BoundaryDose:
    """Draw the site-quality factor and the carb guess once, on a throwaway copy.

    The copy absorbs the draws, so ``sim``'s own streams stay where the context left
    them and arm 0 continues it untouched. The patient's own analogue; a pump's own site.
    """
    scratch = copy.deepcopy(sim)
    site_factor = float(scratch._site_quality(scratch.patient.lifestyle_consistency))
    if sim.patient.modality != "mdi":
        site_factor = float(sim.state.pump_site_q)
    _, event = scratch._logged_carb(draws.carb_g, draws.carb_gi)
    return BoundaryDose(
        bolus_u=draws.bolus_u,
        analogue=sim.patient.bolus_type,
        site_factor=site_factor,
        carb_g=draws.carb_g,
        carb_gi=draws.carb_gi,
        logged_carb_g=float(event['dose']) if event else 0.0,
        logged_carb_gi=float(event['gi']) if event else 0.0,
    )


def run_tails(sim: T1DMSimulator, dose: BoundaryDose,
              cfg: RowConfig) -> dict[str, np.ndarray]:
    """The four behaviour-off arms of ``cfg.tail_steps`` from ``sim``'s boundary.

    Each arm is a deep copy with behaviour off and its own dose injected at tail
    step 0. Returns one ``(N_TAIL_ARMS, tail_steps)`` array per tail channel.
    """
    names = tail_channel_names(cfg.events)
    out = {n: np.empty((N_TAIL_ARMS, cfg.tail_steps), CHANNEL_DTYPES[n]) for n in names}
    for arm, arm_name in enumerate(TAIL_ARMS):
        c = copy.deepcopy(sim)
        c.behaviour_enabled = False
        idx = c.state.current_idx
        if 'bolus' in arm_name:
            c.inject_bolus(dose.bolus_u, dose.analogue, dose.site_factor, start_idx=idx)
        if 'carbs' in arm_name:
            c.inject_carbs(dose.carb_g, dose.carb_gi, dose.logged_carb_g,
                           dose.logged_carb_gi, start_idx=idx)
        for i in range(cfg.tail_steps):
            s = c.generate()
            for n in names:
                out[n][arm, i] = s[n]
    return out


# ============================================================================
# STEP-COUNT / SEED HELPERS
# ============================================================================

def _steps_for_hours(hours: float) -> int:
    """Number of 5-minute steps in ``hours`` (floored, matching the simulator)."""
    return int(hours * 60 / DT_MINUTES)


def _row_seed(cache_idx: int, attempt: int, seed_salt: int) -> int:
    """
    Deterministic 63-bit simulator seed for ``(cache_idx, attempt)``.

    Keyed on ``seed_salt`` so different salts draw independent corpora, and on
    ``attempt`` so a rejected trajectory's re-roll is reproducible.
    """
    digest = hashlib.sha256(f'{seed_salt}:{cache_idx}:{attempt}'.encode()).hexdigest()
    return int(digest, 16) % (2**63 - 1)


def _is_hypo_row(cache_idx: int, prob: float, seed_salt: int) -> bool:
    """Deterministic hypo-designation decision for ``cache_idx`` (uniform < prob)."""
    if prob <= 0.0:
        return False
    digest = hashlib.sha256(f'hypo:{seed_salt}:{cache_idx}'.encode()).hexdigest()
    u = (int(digest, 16) % 1_000_000_000) / 1_000_000_000
    return u < prob


def _longest_run(mask: np.ndarray) -> int:
    """Length of the longest run of True in ``mask``."""
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def _count_crossings(x: np.ndarray, thresh: float, refractory_steps: int) -> int:
    """
    Count upward threshold-crossings of ``x`` above ``thresh`` with a refractory.

    A crossing is a step where ``x`` rises from ``<= thresh`` to ``> thresh``;
    crossings closer than ``refractory_steps`` to the previous counted one are
    merged. A signal already above ``thresh`` at index 0 is not counted (no
    upward crossing is observed), matching the README's meal detector.
    """
    above = x > thresh
    if above.size < 2:
        return int(above.any())
    rising = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    if rising.size == 0:
        return 0
    count = 0
    last = -(10**9)
    for idx in rising:
        idx = int(idx)
        if idx - last >= refractory_steps:
            count += 1
            last = idx
    return count


# ============================================================================
# SINGLE-PATIENT SIMULATION + STATISTICS
# ============================================================================

def simulate_to_boundary(
    seed: int, cfg: RowConfig
) -> tuple[T1DMSimulator, dict[str, np.ndarray], dict[str, Any], RowDraws]:
    """Run one patient to the boundary: the simulator, its context, stats, draws.

    ``cfg.warmup_steps`` plus the row's own offset advance unstored, then
    ``cfg.context_steps`` are stored. Every statistic reads the CONTEXT alone."""
    draws = row_draws(seed, cfg)
    sim = _new_simulator(int(seed), cfg.modality)
    gen = sim.generate

    for _ in range(cfg.warmup_steps + draws.warmup_offset):
        gen()

    T = cfg.context_steps
    names = channel_names(cfg.events)
    channels = {n: np.empty(T, CHANNEL_DTYPES[n]) for n in names}
    basal = np.empty(T, np.float32)   # not cached; only for the basal:bolus split
    bolus = np.empty(T, np.float32)

    for i in range(T):
        s = gen()
        for n in names:
            channels[n][i] = s[n]
        basal[i] = s['basal_insulin']
        bolus[i] = s['bolus_insulin']

    bg_obs = channels['bg_observed']
    carb = channels['total_carb']  # logged; `total_carb_true` is the curve BG runs on
    ins = channels['total_insulin']
    ref = cfg.event_refractory_steps
    below54 = int((bg_obs < BG_SEVERE_LOW).sum())
    below70 = int((bg_obs < BG_LOW).sum())
    above180 = int((bg_obs > BG_HIGH).sum())
    above250 = int((bg_obs > BG_VERY_HIGH).sum())
    in_range = T - below70 - above180
    p = sim.patient

    stats: dict[str, Any] = {
        'icr': float(p.icr),
        'skills': np.array([getattr(p, n) for n in SKILL_NAMES], dtype=np.float32),
        'modality': MODALITY_CODES[p.modality],
        'warmup_offset': draws.warmup_offset,
        'sum_carb': float(carb.sum(dtype=np.float64)),
        'sum_insulin': float(ins.sum(dtype=np.float64)),
        'sum_basal': float(basal.sum(dtype=np.float64)),
        'sum_bolus': float(bolus.sum(dtype=np.float64)),
        'sum_bg': float(bg_obs.sum(dtype=np.float64)),
        'bg_min': float(bg_obs.min()),
        'bg_max': float(bg_obs.max()),
        'ceiling_run_steps': _longest_run(bg_obs >= cfg.rail_high),
        'below54': below54,
        'below70': below70,
        'in_range': in_range,
        'above180': above180,
        'above250': above250,
        'n_meals': _count_crossings(carb, MEAL_CARB_THRESHOLD_G, ref),
        'n_boluses': _count_crossings(bolus, BOLUS_EVENT_THRESHOLD_U, ref),
        # Fraction of time below the hypo cutoff, the oversampling criterion alone.
        'frac_below_hypo': float((bg_obs < cfg.hypo_threshold).mean()),
    }
    return sim, channels, stats, draws


def tail_report_offsets(tail_steps: int) -> tuple[int, ...]:
    """The TAIL_REPORT_OFFSETS_MIN a tail of ``tail_steps`` reaches; the last step if none."""
    reached = tuple(m for m in TAIL_REPORT_OFFSETS_MIN if m <= tail_steps * DT_MINUTES)
    return reached or (tail_steps * DT_MINUTES,)


def tail_report_indices(tail_steps: int) -> tuple[int, ...]:
    """Tail index of each reported offset; step i lands at +5(i+1) min."""
    return tuple(m // DT_MINUTES - 1 for m in tail_report_offsets(tail_steps))


def simulate_row(seed: int,
                 cfg: RowConfig) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build one cached row: context channels, ``tail_`` arms, boundary doses, stats.

    The single row builder SPEC/cache.md names; keys match ``array_specs``."""
    sim, channels, stats, draws = simulate_to_boundary(seed, cfg)
    for k in range(TAIL_DOSE_REDRAWS):
        if k:
            draws = redraw_dose(seed, k, draws)
        dose = boundary_dose(sim, draws)
        tails = run_tails(sim, dose, cfg)
        floor_ok = (cfg.tail_reject_below <= 0.0
                    or float(tails['bg_observed'].min()) >= cfg.tail_reject_below)
        if floor_ok:
            break
        if float(tails['bg_observed'][0].min()) < cfg.tail_reject_below:
            break  # arm 0 carries no dose, so no re-draw can lift it
    stats['tail_floor_ok'] = floor_ok
    stats['dose_redraws'] = k

    arrays: dict[str, np.ndarray] = dict(channels)
    for name, arr in tails.items():
        arrays[f'tail_{name}'] = arr
    if cfg.events:
        for name in EVENT_CHANNELS:
            arrays[f'tail_dose_{name}'] = tails[name][:, 0].copy()

    report_at = list(tail_report_indices(cfg.tail_steps))
    stats['tail_bg'] = tails['bg_observed'][:, report_at].astype(np.float64)
    stats['dose_bolus_u'] = dose.bolus_u
    stats['dose_carb_g'] = dose.carb_g
    stats['dose_carb_gi'] = dose.carb_gi
    stats['dose_site_factor'] = dose.site_factor
    return arrays, stats


def array_specs(cfg: RowConfig, pool_size: int) -> dict[str, tuple[tuple[int, ...], Any]]:
    """Every staged and published array: name -> (shape, dtype), in write order."""
    specs: dict[str, tuple[tuple[int, ...], Any]] = {
        n: ((pool_size, cfg.context_steps), CHANNEL_DTYPES[n])
        for n in channel_names(cfg.events)
    }
    for n in tail_channel_names(cfg.events):
        specs[f'tail_{n}'] = ((pool_size, N_TAIL_ARMS, cfg.tail_steps), CHANNEL_DTYPES[n])
    if cfg.events:
        for n in EVENT_CHANNELS:
            specs[f'tail_dose_{n}'] = ((pool_size, N_TAIL_ARMS), CHANNEL_DTYPES[n])
    return specs


def _finish(
    channels: dict[str, np.ndarray], stats: dict[str, Any],
    cache_idx: int, n_sims: int, is_hypo: bool, accepted: bool,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    stats['idx'] = cache_idx
    stats['attempts'] = n_sims
    stats['accepted'] = accepted
    stats['is_hypo_row'] = is_hypo
    return channels, stats


def _resolve_row(cache_idx: int, cfg: RowConfig) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Rejection-sample the row at ``cache_idx``; validity reads the context alone.

    Never stored: a context pinned at the ceiling for ``rail_pin_min``, touching the low rail,
    or whose re-drawn doses never clear ``tail_reject_below``. A hypo row prefers ``hypo_min_frac``
    below ``hypo_threshold``; past ``max_attempts`` it keeps the hypo-richest valid one."""
    is_hypo = _is_hypo_row(cache_idx, cfg.hypo_prob, cfg.seed_salt)
    hard_cap = cfg.max_attempts + _VALIDITY_HARD_EXTRA
    best_valid: tuple[dict[str, np.ndarray], dict[str, Any]] | None = None
    best_hypo = -1.0
    n_sims = 0

    for attempt in range(hard_cap):
        seed = _row_seed(cache_idx, attempt, cfg.seed_salt)
        channels, stats = simulate_row(seed, cfg)
        n_sims += 1

        pin_steps = max(1, int(round(cfg.rail_pin_min / DT_MINUTES)))
        if stats['ceiling_run_steps'] >= pin_steps or stats['bg_min'] <= cfg.rail_low:
            continue
        if not stats['tail_floor_ok']:
            continue

        if not is_hypo:
            return _finish(channels, stats, cache_idx, n_sims, is_hypo, accepted=True)
        if stats['frac_below_hypo'] >= cfg.hypo_min_frac:
            return _finish(channels, stats, cache_idx, n_sims, is_hypo, accepted=True)

        # Valid but hypo target unmet: remember the hypo-richest valid attempt and
        # keep spending the (soft) hypo budget; once it is exhausted, keep the best.
        if stats['frac_below_hypo'] > best_hypo:
            best_hypo = stats['frac_below_hypo']
            best_valid = (channels, stats)
        if attempt + 1 >= cfg.max_attempts and best_valid is not None:
            ch, st = best_valid
            return _finish(ch, st, cache_idx, n_sims, is_hypo, accepted=False)

    if best_valid is not None:
        ch, st = best_valid
        return _finish(ch, st, cache_idx, n_sims, is_hypo, accepted=False)
    raise RuntimeError(
        f'row {cache_idx}: no valid row (context above {cfg.rail_low}, under {cfg.rail_high} '
        f'for {cfg.rail_pin_min} min, tails >= {cfg.tail_reject_below}) found in {hard_cap} '
        f'attempts; check --rail-low / --rail-high / --rail-pin-min / --tail-reject-below.'
    )


# ============================================================================
# WORKER MACHINERY
# ============================================================================

_WORKER: dict[str, Any] = {}


def _worker_init(partial_dir: str, cfg: RowConfig, names: tuple[str, ...]) -> None:
    """Open the per-array staging memmaps (r+) and stash the row config."""
    _WORKER['cfg'] = cfg
    _WORKER['names'] = names
    _WORKER['mm'] = {
        name: np.lib.format.open_memmap(os.path.join(partial_dir, f'{name}.npy'), mode='r+')
        for name in names
    }


def _worker(cache_idx: int) -> dict[str, Any]:
    """Resolve one row, write it straight into the staging memmaps, return stats."""
    cfg: RowConfig = _WORKER['cfg']
    mm = _WORKER['mm']
    arrays, stats = _resolve_row(cache_idx, cfg)
    for name in _WORKER['names']:
        mm[name][cache_idx] = arrays[name]
    return stats


# ============================================================================
# STREAMING STATISTICS ACCUMULATOR
# ============================================================================

class StatAccumulator:
    """Folds per-patient statistics into running aggregates (O(1) memory)."""

    # Folded in worker-completion order, so the float sums (sum_carb/…/sum_bg)
    # may differ by trailing ULPs run-to-run; the cached channels and icr are
    # bit-identical, and DATASET.md rounds these, so this is cosmetic only.
    _SUM_KEYS = (
        'sum_carb', 'sum_insulin', 'sum_basal', 'sum_bolus', 'sum_bg',
        'below54', 'below70', 'in_range', 'above180', 'above250',
        'n_meals', 'n_boluses',
    )
    _DOSE_KEYS = ('dose_bolus_u', 'dose_carb_g', 'dose_carb_gi', 'dose_site_factor')

    def __init__(self, tail_steps: int = DEFAULT_TAIL_STEPS) -> None:
        self.n_rows = 0
        self.sums = {k: 0.0 for k in self._SUM_KEYS}
        self.icr_sum = 0.0
        self.icr_min = math.inf
        self.icr_max = -math.inf
        self.bg_min = math.inf
        self.bg_max = -math.inf
        self.total_attempts = 0
        self.n_dose_redraws = 0
        self.n_fallback = 0
        self.n_hypo_rows = 0
        self.n_hypo_qualified = 0
        self.tail_bg_sum = np.zeros((N_TAIL_ARMS, len(tail_report_offsets(tail_steps))),
                                    np.float64)
        self.dose_sum = {k: 0.0 for k in self._DOSE_KEYS}
        self.dose_min = {k: math.inf for k in self._DOSE_KEYS}
        self.dose_max = {k: -math.inf for k in self._DOSE_KEYS}

    def add(self, stats: dict[str, Any]) -> None:
        self.n_rows += 1
        for k in self._SUM_KEYS:
            self.sums[k] += stats[k]
        icr = stats['icr']
        self.icr_sum += icr
        self.icr_min = min(self.icr_min, icr)
        self.icr_max = max(self.icr_max, icr)
        self.bg_min = min(self.bg_min, stats['bg_min'])
        self.bg_max = max(self.bg_max, stats['bg_max'])
        self.tail_bg_sum += stats['tail_bg']
        for k in self._DOSE_KEYS:
            v = float(stats[k])
            self.dose_sum[k] += v
            self.dose_min[k] = min(self.dose_min[k], v)
            self.dose_max[k] = max(self.dose_max[k], v)
        self.total_attempts += stats['attempts']
        self.n_dose_redraws += stats['dose_redraws']
        if not stats['accepted']:
            self.n_fallback += 1
        if stats['is_hypo_row']:
            self.n_hypo_rows += 1
            if stats['accepted']:
                self.n_hypo_qualified += 1


# ============================================================================
# TRANSCODE: staging .npy -> compressed .b2nd
# ============================================================================

def _resolve_rows_per_chunk(rows_per_chunk: int, pool_size: int, n_timesteps: int) -> int:
    """Clamp ``rows_per_chunk`` so a chunk fits blosc2's 2^31-1 byte ceiling and <= pool_size."""
    if rows_per_chunk < 1:
        raise ValueError(f'rows_per_chunk must be >= 1, got {rows_per_chunk}')
    max_itemsize = max(np.dtype(d).itemsize for d in CHANNEL_DTYPES.values())
    row_bytes = n_timesteps * max_itemsize
    if row_bytes > _BLOSC2_MAX_CHUNK_BYTES:
        raise ValueError(
            f'n_timesteps={n_timesteps} x itemsize={max_itemsize} = {row_bytes} '
            f'bytes/row exceeds blosc2 chunk limit {_BLOSC2_MAX_CHUNK_BYTES}'
        )
    byte_cap = _BLOSC2_MAX_CHUNK_BYTES // row_bytes
    return int(min(rows_per_chunk, pool_size, byte_cap))


def _fsync_file(path: str) -> None:
    """Flush a file's data to disk (best-effort; durability, not correctness)."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _fsync_dir(path: str) -> None:
    """Flush a directory entry to disk so a rename/create survives power loss."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _transcode_to_blosc2(
    partial_dir: str, specs: dict[str, tuple[tuple[int, ...], Any]],
    rows_per_chunk: int, clevel: int, nthreads: int, events: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, dict[str, float]]]:
    """Convert each staging ``.npy`` to a compressed ``.b2nd`` and delete the source.

    Returns ``(inventory, bg_dist, norm_acc)``: per-array byte counts, the pooled
    CONTEXT ``bg_observed`` aggregates, and the power sums of the forward-transformed
    normalization channels over the context and all four tails."""
    bg_hist = np.zeros(len(BG_HIST_EDGES) - 1, dtype=np.float64)
    bg_dist = {'sum': 0.0, 'sum_sq': 0.0, 'sum_cube': 0.0,
               'sum_rl': 0.0, 'sum_rh': 0.0, 'n': 0}
    norm_sources = _norm_sources(events)
    norm_acc: dict[str, dict[str, float]] = {
        norm: {'sum': 0.0, 'sum_sq': 0.0, 'n': 0, 'max': 0.0}
        for norm in norm_sources.values()
    }
    cparams = blosc2.CParams(
        codec=blosc2.Codec.ZSTD,
        clevel=clevel,
        filters=[blosc2.Filter.SHUFFLE],
        nthreads=max(1, nthreads),
    )
    inventory: dict[str, dict[str, Any]] = {}

    for name, (shape, dtype) in specs.items():
        src_path = os.path.join(partial_dir, f'{name}.npy')
        dst_path = os.path.join(partial_dir, f'{name}.b2nd')
        pool_size = shape[0]
        row_bytes = int(np.prod(shape[1:])) * np.dtype(dtype).itemsize
        # Round the RAM-bounded block down to whole chunks so blosc2 recompresses nothing.
        rows_per_block = max(
            rows_per_chunk,
            (_TRANSCODE_BLOCK_BYTES // row_bytes // rows_per_chunk) * rows_per_chunk,
        )

        src = np.load(src_path, mmap_mode='r')
        assert src.shape == shape, (
            f'staged {name!r} has shape {src.shape}, expected {shape}'
        )

        dst = None
        reopened = None
        try:
            dst = blosc2.empty(
                shape=shape,
                chunks=(rows_per_chunk,) + shape[1:],
                dtype=dtype,
                urlpath=dst_path,
                mode='w',
                cparams=cparams,
            )
            # Throughput scales with rows_per_chunk: a one-block chunk is single-threaded.
            for r0 in range(0, pool_size, rows_per_block):
                r1 = min(r0 + rows_per_block, pool_size)
                block = np.asarray(src[r0:r1])
                dst[r0:r1] = block
                if name == 'bg_observed':
                    v = block.reshape(-1).astype(np.float64)
                    bg_hist += np.histogram(v, bins=BG_HIST_EDGES)[0]
                    bg_dist['sum'] += float(v.sum())
                    bg_dist['sum_sq'] += float((v * v).sum())
                    bg_dist['sum_cube'] += float((v * v * v).sum())
                    rl, rh = _kovatchev_numerators(v)
                    bg_dist['sum_rl'] += rl
                    bg_dist['sum_rh'] += rh
                    bg_dist['n'] += int(v.size)
                if name in norm_sources:
                    tv = _norm_forward(name, block)
                    na = norm_acc[norm_sources[name]]
                    na['sum'] += float(tv.sum())
                    na['sum_sq'] += float((tv * tv).sum())
                    na['n'] += int(tv.size)
                    na['max'] = max(na['max'], float(tv.max()))

            reopened = blosc2.open(dst_path, mode='r')
            for check_idx in (0, pool_size - 1):
                got = np.asarray(reopened[check_idx:check_idx + 1])[0]
                if not np.array_equal(got, np.asarray(src[check_idx])):
                    raise RuntimeError(
                        f'transcode round-trip mismatch on {name!r} row {check_idx}'
                    )
        finally:
            del reopened
            del dst
            gc.collect()

        _fsync_file(dst_path)  # durably land the frame before its .npy is unlinked
        raw_bytes = int(src.nbytes)
        del src
        os.remove(src_path)
        cbytes = int(os.path.getsize(dst_path))
        inventory[name] = {'raw_bytes': raw_bytes, 'compressed_bytes': cbytes,
                           'dtype': np.dtype(dtype).name, 'shape': list(shape)}
        ratio = raw_bytes / max(cbytes, 1)
        print(
            f'  transcoded {name:<24} {raw_bytes / 1e6:8.2f} MB -> '
            f'{cbytes / 1e6:8.2f} MB ({ratio:.2f}x)',
            flush=True,
        )
    bg_dist['hist'] = bg_hist.tolist()
    return inventory, bg_dist, norm_acc


# ============================================================================
# REPORT ASSEMBLY + RENDERING
# ============================================================================

def _hist_percentile(hist: np.ndarray, edges: np.ndarray, q: float) -> float:
    """Linear-interpolated q-th percentile (0-100) from a histogram."""
    total = float(hist.sum())
    if total <= 0:
        return float('nan')
    target = (q / 100.0) * total
    cum = np.cumsum(hist)
    idx = int(np.searchsorted(cum, target, side='left'))
    idx = min(idx, len(hist) - 1)
    below = float(cum[idx - 1]) if idx > 0 else 0.0
    within = (target - below) / hist[idx] if hist[idx] > 0 else 0.0
    lo, hi = float(edges[idx]), float(edges[idx + 1])
    return lo + within * (hi - lo)


def _pool_distribution(bg_dist: dict[str, Any]) -> dict[str, float]:
    """Pooled bg_observed moments / percentiles / LBGI-HBGI from the transcode aggregates."""
    n = bg_dist['n']
    if not n:
        return {}
    hist = np.asarray(bg_dist['hist'], dtype=np.float64)
    mean = bg_dist['sum'] / n
    var = max(bg_dist['sum_sq'] / n - mean * mean, 0.0)
    std = var ** 0.5
    m3 = bg_dist['sum_cube'] / n - 3 * mean * (bg_dist['sum_sq'] / n) + 2 * mean ** 3
    skew = m3 / (std ** 3) if std > 0 else 0.0
    p = {q: _hist_percentile(hist, BG_HIST_EDGES, q) for q in (5, 25, 50, 75, 95)}
    return {
        'mean': mean, 'std': std, 'cv_pct': 100.0 * std / mean if mean else 0.0,
        'skew': skew, 'median': p[50],
        'p5': p[5], 'p25': p[25], 'p75': p[75], 'p95': p[95],
        'lbgi': bg_dist['sum_rl'] / n, 'hbgi': bg_dist['sum_rh'] / n,
    }


def _load_baseline_stats(path: str) -> dict[str, Any] | None:
    """
    Load the unbiased-simulator baseline distribution from the diff report's
    ``stats.json`` (``datasets.Sim``). Returns None if the file is missing or its
    schema does not match, so the comparison section is simply omitted.
    """
    try:
        with open(path) as f:
            sim = json.load(f)['datasets']['Sim']
        pm, pp, pr, sm = (sim['pooled_moments'], sim['pooled_percentiles'],
                          sim['pooled_risk'], sim['summary'])

        def band(key: str) -> float:
            return sm[key]['mean'] / 100.0

        return {
            'source': path,
            'n_records': sim.get('n_records'),
            'mean': pm['mean'], 'std': pm['std'], 'median': pm['median'],
            'cv_pct': pm['cv_pct'], 'skew': pm['skew'],
            'p5': pp['p5'], 'p25': pp['p25'], 'p75': pp['p75'], 'p95': pp['p95'],
            'lbgi': pr['LBGI_pooled'], 'hbgi': pr['HBGI_pooled'],
            'frac_below54': band('TBR2_pct'),
            'frac_below70': band('TBR1_pct') + band('TBR2_pct'),
            'frac_in_range': band('TIR_pct'),
            'frac_above180': band('TAR1_pct') + band('TAR2_pct'),
            'frac_above250': band('TAR2_pct'),
        }
    except (OSError, KeyError, ValueError, TypeError):
        return None


def _finalize_report(
    acc: StatAccumulator,
    params: dict[str, Any],
    inventory: dict[str, dict[str, Any]],
    side_bytes: dict[str, int],
    bg_dist: dict[str, Any],
    baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    """Reduce the accumulator + inventory into the numbers DATASET.md renders."""
    n = acc.n_rows
    T = params['n_timesteps']
    total_steps = n * T
    keep_hours = T * DT_MINUTES / 60.0
    days_per_patient = keep_hours / 24.0
    icr_bytes = side_bytes['icr']

    sums = acc.sums
    total_carb_g = sums['sum_carb']
    total_insulin_u = sums['sum_insulin']
    total_basal_u = sums['sum_basal']
    total_bolus_u = sums['sum_bolus']

    def frac(count: float) -> float:
        return count / total_steps if total_steps else 0.0

    compressed_total = sum(c['compressed_bytes'] for c in inventory.values())
    raw_total = sum(c['raw_bytes'] for c in inventory.values())
    # meta.json's own size is self-referential to record, so it stays out of the total.
    disk_total = compressed_total + sum(side_bytes.values())

    return {
        'schema': 'dataset-report-v1',
        'params': params,
        # Flat top-level keys the T1DMAI T1DMDataset loader (data.py
        # _load_cache) hard-requires. They mirror values already nested under
        # 'params'; kept flat here because that loader reads them off the root
        # of meta.json. patient_uniform_sample_prob is hardcoded 0.0 because
        # this generator never mixes uniform-skill patients.
        'pool_size': params['pool_size'],
        'n_timesteps': params['n_timesteps'],
        'sim_hours': params['sim_hours'],
        'simulator_warmup_hours': params['warmup_hours'],
        'patient_uniform_sample_prob': 0.0,
        'dt_minutes': params['dt_minutes'],
        'channels': params['channels'],
        'cache_format': params['cache_format'],
        'rows_per_chunk': params['rows_per_chunk'],
        'zstd_clevel': params['zstd_clevel'],
        # The geometry a consumer gates on, in place of a simulated-hours scalar.
        'context_steps': params['context_steps'],
        'tail_steps': params['tail_steps'],
        'tail_arms': params['tail_arms'],
        'tail_channels': params['tail_channels'],
        'tail_reject_below': params['tail_reject_below'],
        'modality_mdi_fraction': params['modality_mdi_fraction'],
        'pump_aid_fraction': params['pump_aid_fraction'],
        'corpus': {
            'n_patients': n,
            'n_timesteps': T,
            'dt_minutes': DT_MINUTES,
            'keep_hours': keep_hours,
            'days_per_patient': days_per_patient,
            'total_readings': total_steps,
            'total_cgm_hours': total_steps * DT_MINUTES / 60.0,
            'total_cgm_years': total_steps * DT_MINUTES / 60.0 / 8760.0,
        },
        'consumption': {
            'carb_total_g': total_carb_g,
            'carb_total_tonnes': total_carb_g / 1e6,
            'carb_per_patient_g': total_carb_g / n if n else 0.0,
            'carb_per_day_g': (total_carb_g / n / days_per_patient) if n else 0.0,
            'meals_total': int(sums['n_meals']),
            'meals_per_patient': sums['n_meals'] / n if n else 0.0,
            'meals_per_day': (sums['n_meals'] / n / days_per_patient) if n else 0.0,
            'insulin_total_u': total_insulin_u,
            'insulin_total_litres_u100': total_insulin_u / 1e5,
            'insulin_per_patient_u': total_insulin_u / n if n else 0.0,
            'insulin_per_day_u': (total_insulin_u / n / days_per_patient) if n else 0.0,
            'basal_total_u': total_basal_u,
            'bolus_total_u': total_bolus_u,
            'basal_frac': total_basal_u / total_insulin_u if total_insulin_u else 0.0,
            'bolus_frac': total_bolus_u / total_insulin_u if total_insulin_u else 0.0,
            'boluses_total': int(sums['n_boluses']),
            'boluses_per_day': (sums['n_boluses'] / n / days_per_patient) if n else 0.0,
        },
        'glycemia': {
            'bg_mean': acc.sums['sum_bg'] / total_steps if total_steps else 0.0,
            'bg_min': acc.bg_min,
            'bg_max': acc.bg_max,
            'frac_below54': frac(sums['below54']),
            'frac_below70': frac(sums['below70']),
            'frac_in_range': frac(sums['in_range']),
            'frac_above180': frac(sums['above180']),
            'frac_above250': frac(sums['above250']),
            # Temporal class ratios (partition of CGM time; sum to 1).
            'class_hypo': frac(sums['below70']),
            'class_in_range': frac(sums['in_range']),
            'class_hyper': frac(sums['above180']),
        },
        'distribution': _pool_distribution(bg_dist),
        'baseline': baseline,
        'icr': {
            'mean': acc.icr_sum / n if n else 0.0,
            'min': acc.icr_min if n else 0.0,
            'max': acc.icr_max if n else 0.0,
        },
        'tails': {
            'arms': list(TAIL_ARMS),
            'tail_steps': params['tail_steps'],
            'offsets_min': list(tail_report_offsets(params['tail_steps'])),
            'bg_mean': (acc.tail_bg_sum / n).tolist() if n else [],
            'dose': {
                k: {'mean': acc.dose_sum[k] / n if n else 0.0,
                    'min': acc.dose_min[k] if n else 0.0,
                    'max': acc.dose_max[k] if n else 0.0}
                for k in acc.dose_sum
            },
        },
        'sampling': {
            'total_simulations': acc.total_attempts,
            'accept_rate': n / acc.total_attempts if acc.total_attempts else 0.0,
            'mean_attempts_per_row': acc.total_attempts / n if n else 0.0,
            'n_fallback_rows': acc.n_fallback,
            'n_dose_redraws': acc.n_dose_redraws,
            'n_hypo_designated': acc.n_hypo_rows,
            'n_hypo_qualified': acc.n_hypo_qualified,
        },
        'storage': {
            'inventory': inventory,
            'raw_channel_bytes': raw_total,
            'compressed_channel_bytes': compressed_total,
            'icr_bytes': icr_bytes,
            'side_bytes': side_bytes,
            'disk_total_bytes': disk_total,
            'compression_ratio': raw_total / max(compressed_total, 1),
        },
    }


def _fmt_bytes(n: float) -> str:
    for unit, scale in (('TB', 1e12), ('GB', 1e9), ('MB', 1e6), ('KB', 1e3)):
        if n >= scale:
            return f'{n / scale:.2f} {unit}'
    return f'{n:.0f} B'


def _fmt_mass_g(grams: float) -> str:
    """Grams -> a human unit (tonnes / kg / g) keeping the mantissa in [1, 1000)."""
    for unit, scale in (('tonnes', 1e6), ('kg', 1e3)):
        if grams >= scale:
            return f'{grams / scale:,.1f} {unit}'
    return f'{grams:,.0f} g'


def _fmt_vol_l(litres: float) -> str:
    """Litres -> L or mL, adaptively."""
    if litres >= 1.0:
        return f'{litres:,.0f} L' if litres >= 100 else f'{litres:,.1f} L'
    ml = litres * 1000
    if ml >= 10:
        return f'{ml:,.0f} mL'
    return f'{ml:,.1f} mL' if ml >= 0.1 else f'{ml * 1000:,.0f} µL'


def _fmt_years(years: float) -> str:
    if years >= 10:
        return f'{years:,.0f} years'
    if years >= 1:
        return f'{years:.1f} years'
    return f'{years:.2f} years'


def _render_comparison(report: dict[str, Any]) -> list[str]:
    """
    Render the 'Distribution vs the baseline simulator' section.

    Compares the pooled distribution of this cache against the unbiased simulator
    baseline loaded from the diff report (``datasets.Sim`` in stats.json). Empty
    if no baseline was available.
    """
    dist = report.get('distribution') or {}
    base = report.get('baseline')
    gly = report['glycemia']
    if not base or not dist:
        return []

    # (label, pool value, baseline value, format, delta-as-points?)
    rows = [
        ('Mean BG (mg/dL)', dist['mean'], base['mean'], '.1f', False),
        ('Median', dist['median'], base['median'], '.1f', False),
        ('Std', dist['std'], base['std'], '.1f', False),
        ('CV (%)', dist['cv_pct'], base['cv_pct'], '.1f', False),
        ('Skew', dist['skew'], base['skew'], '.2f', False),
        ('p5', dist['p5'], base['p5'], '.1f', False),
        ('p25', dist['p25'], base['p25'], '.1f', False),
        ('p75', dist['p75'], base['p75'], '.1f', False),
        ('p95', dist['p95'], base['p95'], '.1f', False),
        ('Time <54 (%)', 100 * gly['frac_below54'], 100 * base['frac_below54'], '.2f', True),
        ('Time <70 (%)', 100 * gly['frac_below70'], 100 * base['frac_below70'], '.2f', True),
        ('TIR 70–180 (%)', 100 * gly['frac_in_range'], 100 * base['frac_in_range'], '.2f', True),
        ('Time >180 (%)', 100 * gly['frac_above180'], 100 * base['frac_above180'], '.2f', True),
        ('Time >250 (%)', 100 * gly['frac_above250'], 100 * base['frac_above250'], '.2f', True),
        ('LBGI (hypo risk)', dist['lbgi'], base['lbgi'], '.2f', False),
        ('HBGI (hyper risk)', dist['hbgi'], base['hbgi'], '.2f', False),
    ]

    L: list[str] = []
    L.append('## Distribution vs the baseline simulator')
    L.append('')
    L.append('| Metric | This pool | Baseline sim | Δ |')
    L.append('|---|---|---|---|')
    for label, pv, bv, fmt, _ in rows:
        delta = pv - bv
        L.append(f'| {label} | {pv:{fmt}} | {bv:{fmt}} | {delta:+{fmt}} |')
    L.append('')
    return L


def _render_tails(report: dict[str, Any]) -> list[str]:
    """Render the counterfactual-tail section: per-arm mean BG and the dose draws."""
    t = report['tails']
    if not t['bg_mean']:
        return []
    offsets = t['offsets_min']
    L = ['## Counterfactual tails', '']
    L.append(f'Four paired {t["tail_steps"]}-step continuations per row, behaviour off, '
             'the arm\'s dose injected at the first step after the context.')
    L.append('')
    L.append('| Arm | ' + ' | '.join(f'+{m} min' for m in offsets) + ' |')
    L.append('|---' * (len(offsets) + 1) + '|')
    for arm, name in enumerate(t['arms']):
        cells = ' | '.join(f'{v:.1f}' for v in t['bg_mean'][arm])
        L.append(f'| `{name}` | {cells} |')
    L.append('')
    L.append('Mean `bg_observed` in mg/dL over the pool.')
    L.append('')
    L.append('| Boundary draw | Mean | Min | Max |')
    L.append('|---|---|---|---|')
    labels = (('dose_bolus_u', 'Bolus (U, intended)'), ('dose_carb_g', 'Carbohydrate (g, true)'),
              ('dose_carb_gi', 'Glycaemic index'), ('dose_site_factor', 'Site-quality factor'))
    for key, label in labels:
        d = t['dose'][key]
        L.append(f'| {label} | {d["mean"]:.2f} | {d["min"]:.2f} | {d["max"]:.2f} |')
    L.append('')
    return L


def _render_dataset_md(report: dict[str, Any]) -> str:
    """Render DATASET.md from the finalized report (neutral, observational)."""
    c = report['corpus']
    cons = report['consumption']
    gly = report['glycemia']
    icr = report['icr']
    smp = report['sampling']
    st = report['storage']
    p = report['params']
    tails = report['tails']

    def pct(x: float) -> str:
        return f'{100.0 * x:.2f}%'

    lines: list[str] = []
    lines.append('# Pregenerated Dataset')
    lines.append('')
    lines.append('| Quantity | Value | Basis |')
    lines.append('|---|---|---|')
    lines.append(f'| **Patients (trajectories)** | **{c["n_patients"]:,}** | exact (`meta.json`) |')
    lines.append(f'| Context steps / patient | {c["n_timesteps"]} @ {int(c["dt_minutes"])} min | exact |')
    lines.append(f'| Context duration / patient | {c["keep_hours"]:.1f} h ≈ {c["days_per_patient"]:.2f} days | exact |')
    lines.append(f'| Counterfactual tails / patient | {len(tails["arms"])} × {tails["tail_steps"]} steps | exact (`{"`, `".join(tails["arms"])}`) |')
    lines.append(f'| **Total CGM readings** | **{c["total_readings"]:,}** | exact ({c["n_patients"]:,} × {c["n_timesteps"]}) |')
    lines.append(f'| **Total CGM hours** | **{c["total_cgm_hours"]:,.0f} h** | exact |')
    lines.append(f'| **Total CGM years** | **≈ {_fmt_years(c["total_cgm_years"])}** | exact (= patient-years) |')
    lines.append(f'| **Disk footprint** | **{_fmt_bytes(st["disk_total_bytes"])}** | exact (compressed `.b2nd` + `icr.npy` + `skills.npy`) |')
    lines.append(f'| Uncompressed channels | {_fmt_bytes(st["raw_channel_bytes"])} | exact ({st["compression_ratio"]:.2f}× ratio) |')
    lines.append(f'| **Carbs logged** | **{_fmt_mass_g(cons["carb_total_g"])}** | integral of the logged carb-appearance curve, incl. hypo rescue ({cons["carb_per_patient_g"]:.0f} g/patient, {cons["carb_per_day_g"]:.1f} g/day) |')
    lines.append(f'| **Logged carb events** | **{cons["meals_total"]:,}** | upward crossings of the logged curve, incl. hypo rescue ({cons["meals_per_patient"]:.2f}/patient, {cons["meals_per_day"]:.2f}/day) |')
    lines.append(f'| **Insulin logged** | **{cons["insulin_total_u"]:,.0f} U** (≈ {_fmt_vol_l(cons["insulin_total_litres_u100"])} of U-100) | integral of the intended dose, before site quality ({cons["insulin_per_patient_u"]:.1f} U/patient, {cons["insulin_per_day_u"]:.1f} U/day) |')
    lines.append(f'| └ basal : bolus split | {pct(cons["basal_frac"])} : {pct(cons["bolus_frac"])} | exact (separate channels summed) |')
    lines.append(f'| Boluses | {cons["boluses_total"]:,} ({cons["boluses_per_day"]:.2f}/day) | threshold-crossings (merges overlapping PK tails) |')
    lines.append(f'| BG mean | {gly["bg_mean"]:.1f} mg/dL | exact |')
    lines.append(f'| Time-in-range 70–180 | {pct(gly["frac_in_range"])} | exact |')
    lines.append(f'| Time <70 / <54 (hypo) | {pct(gly["frac_below70"])} / {pct(gly["frac_below54"])} | exact |')
    lines.append(f'| Time >180 / >250 (hyper) | {pct(gly["frac_above180"])} / {pct(gly["frac_above250"])} | exact |')
    lines.append(f'| ICR (carb ratio) | {icr["mean"]:.1f} g/U mean (≈ {icr["min"]:.1f}–{icr["max"]:.1f}) | exact |')
    lines.append('')

    lines.append('## Temporal class ratios')
    lines.append('')
    lines.append('| Class | Band (mg/dL) | Share of time |')
    lines.append('|---|---|---|')
    lines.append(f'| Hypo | < 70 | {pct(gly["class_hypo"])} |')
    lines.append(f'| In-range | 70–180 | {pct(gly["class_in_range"])} |')
    lines.append(f'| Hyper | > 180 | {pct(gly["class_hyper"])} |')
    lines.append('')

    lines.extend(_render_comparison(report))
    lines.extend(_render_tails(report))

    lines.append('## Per-array inventory')
    lines.append('')
    lines.append('| Array | dtype | Uncompressed | Compressed | Ratio |')
    lines.append('|---|---|---|---|---|')
    for name, inv in st['inventory'].items():
        r = inv['raw_bytes'] / max(inv['compressed_bytes'], 1)
        lines.append(
            f'| `{name}` | {inv["dtype"]} | '
            f'{_fmt_bytes(inv["raw_bytes"])} | {_fmt_bytes(inv["compressed_bytes"])} | {r:.2f}× |'
        )
    for name, nbytes in st.get('side_bytes', {'icr': st['icr_bytes']}).items():
        lines.append(f'| `{name}` | float32 | {_fmt_bytes(nbytes)} | {_fmt_bytes(nbytes)} | 1.00× (raw) |')
    lines.append('')

    lines.append('## Generation parameters')
    lines.append('')
    lines.append('| Parameter | Value |')
    lines.append('|---|---|')
    lines.append(f'| Context | {c["n_timesteps"]} steps ({p["sim_hours"]:.1f} h), behaviour on |')
    lines.append(f'| Tails | {len(tails["arms"])} arms × {tails["tail_steps"]} steps, behaviour off |')
    lines.append(f'| Warmup discarded | {p["warmup_hours"]:.1f} h + U{{0..{p["warmup_offset_steps"] - 1}}} steps |')
    lines.append(f'| Seed salt | {p["seed_salt"]} |')
    lines.append(f'| Modality | {p.get("modality", "mixed")}: MDI share '
                 f'{p.get("modality_mdi_fraction", 0.0):g}, AID share of pumps '
                 f'{p.get("pump_aid_fraction", 0.0):g} |')
    lines.append(f'| Rail filter | discard bg_observed >= {p["rail_high"]:.0f} for '
                 f'{p.get("rail_pin_min", 0.0):g} min, or <= {p["rail_low"]:.0f} mg/dL |')
    lines.append(f'| Tail filter | re-draw the dose while any tail bg_observed < '
                 f'{p.get("tail_reject_below", 0.0):g} mg/dL (0 = off) |')
    lines.append(f'| Hypo oversampling | prob {p["hypo_oversample"]:.3g}, ≥ {pct(p["hypo_min_frac"])} of time < {p["hypo_threshold"]:.0f} mg/dL |')
    lines.append(f'| Rejection cap | {p["max_attempts"]} attempts/row (soft) |')
    lines.append(f'| Compression | blosc2 zstd-{p["zstd_clevel"]} + byte-shuffle, {p["rows_per_chunk"]} rows/chunk |')
    lines.append('')
    lines.append('### Sampling')
    lines.append('')
    lines.append('| Quantity | Value |')
    lines.append('|---|---|')
    lines.append(f'| Trajectories simulated | {smp["total_simulations"]:,} for {c["n_patients"]:,} kept rows |')
    lines.append(f'| Accept rate | {pct(smp["accept_rate"])} (mean {smp["mean_attempts_per_row"]:.2f} attempts/row) |')
    lines.append(f'| Hypo-designated rows | {smp["n_hypo_designated"]:,} ({smp["n_hypo_qualified"]:,} met the target within the soft cap) |')
    lines.append(f'| Hypo rows below target (soft-cap fallback) | {smp["n_fallback_rows"]:,} |')
    lines.append('')
    return '\n'.join(lines)


# ============================================================================
# BUILD
# ============================================================================

def _remove_path(path: str) -> None:
    """Delete ``path`` whether it is a directory, a file or a link; absent is fine."""
    if os.path.islink(path) or os.path.isfile(path):
        os.unlink(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)


def build_cache(
    out_dir: str,
    pool_size: int,
    n_jobs: int,
    context_steps: int = DEFAULT_CONTEXT_STEPS,
    tail_steps: int = DEFAULT_TAIL_STEPS,
    warmup_hours: float = DEFAULT_WARMUP_HOURS,
    warmup_offset_steps: int = DEFAULT_WARMUP_OFFSET_STEPS,
    rows_per_chunk: int = DEFAULT_ROWS_PER_CHUNK,
    zstd_clevel: int = DEFAULT_ZSTD_CLEVEL,
    hypo_oversample: float = 0.0,
    hypo_min_frac: float = DEFAULT_HYPO_MIN_FRAC,
    hypo_threshold: float = BG_LOW,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    rail_high: float = DEFAULT_RAIL_HIGH,
    rail_low: float = DEFAULT_RAIL_LOW,
    rail_pin_min: float = DEFAULT_RAIL_PIN_MIN,
    tail_reject_below: float = DEFAULT_TAIL_REJECT_BELOW,
    seed_salt: int = 0,
    dataset_md: str = 'DATASET.md',
    baseline_stats: str | None = DEFAULT_BASELINE_STATS,
    force: bool = False,
    events: bool = False,
    modality: str = 'mixed',
) -> dict[str, Any]:
    """Build the cache at ``out_dir`` atomically and emit ``dataset_md``."""
    out_dir = os.path.realpath(out_dir)
    mdi_share, aid_share = modality_shares(modality)
    if modality != 'mixed' and baseline_stats:
        print(f'Baseline:           skipped, it is the mixed population, not {modality}')
        baseline_stats = None
    if pool_size < 1:
        raise ValueError(f'pool_size must be >= 1, got {pool_size}')
    if not rail_low < rail_high:
        raise ValueError(f'rail_low ({rail_low}) must be < rail_high ({rail_high})')
    if tail_reject_below < 0.0:
        raise ValueError(f'tail_reject_below must be >= 0, got {tail_reject_below}')
    if not 0.0 <= hypo_oversample <= 1.0:
        raise ValueError(f'hypo_oversample must be in [0, 1], got {hypo_oversample}')
    if not 0.0 <= hypo_min_frac <= 1.0:
        raise ValueError(f'hypo_min_frac must be in [0, 1], got {hypo_min_frac}')
    if max_attempts < 1:
        raise ValueError(f'max_attempts must be >= 1, got {max_attempts}')
    if context_steps < 1:
        raise ValueError(f'context_steps must be >= 1, got {context_steps}')
    if tail_steps < 1:
        raise ValueError(f'tail_steps must be >= 1, got {tail_steps}')
    if os.path.exists(out_dir) and not force:
        raise FileExistsError(
            f'Cache directory {out_dir!r} already exists. Pass --force to overwrite.'
        )

    partial_dir = out_dir + '.partial'
    _remove_path(partial_dir)
    os.makedirs(partial_dir)
    warmup_steps = _steps_for_hours(warmup_hours)
    sim_hours = context_steps * DT_MINUTES / 60.0
    effective_rpc = _resolve_rows_per_chunk(rows_per_chunk, pool_size, context_steps)

    cfg = RowConfig(
        warmup_steps=warmup_steps,
        context_steps=context_steps,
        max_attempts=max_attempts,
        rail_high=rail_high,
        rail_low=rail_low,
        rail_pin_min=rail_pin_min,
        hypo_prob=hypo_oversample,
        hypo_min_frac=hypo_min_frac,
        hypo_threshold=hypo_threshold,
        seed_salt=seed_salt,
        event_refractory_steps=max(1, int(round(EVENT_REFRACTORY_MIN / DT_MINUTES))),
        events=events,
        tail_steps=tail_steps,
        warmup_offset_steps=warmup_offset_steps,
        tail_reject_below=tail_reject_below,
        modality=modality,
    )
    specs = array_specs(cfg, pool_size)
    print(f'Modality:           {modality} (MDI {mdi_share:g}, AID of pumps {aid_share:g})')

    print(f'Pool size:          {pool_size:,}')
    print(f'Context:            {sim_hours} h ({context_steps} steps/patient)')
    print(f'Tails:              {N_TAIL_ARMS} arms x {tail_steps} steps ({", ".join(TAIL_ARMS)})')
    print(f'Warmup discarded:   {warmup_hours} h ({warmup_steps} steps) + U{{0..{warmup_offset_steps - 1}}}')
    print(f'Rail filter:        discard bg_observed >= {rail_high} for {rail_pin_min:g} min,'
          f' or <= {rail_low} mg/dL')
    print(f'Tail filter:        re-draw the dose while any tail bg_observed < {tail_reject_below:g} mg/dL'
          + (' (off)' if tail_reject_below == 0.0 else ''))
    print(f'Hypo oversampling:  prob {hypo_oversample} (>= {hypo_min_frac} of time < {hypo_threshold:g} mg/dL)')
    print(f'Rejection cap:      {max_attempts} attempts/row (soft; hypo target)')
    print(f'Workers:            {n_jobs}')
    print(f'Compression:        blosc2 zstd-{zstd_clevel} + byte-shuffle, {effective_rpc} rows/chunk')
    print(f'Output dir:         {out_dir} (building in {partial_dir})')
    print()

    acc = StatAccumulator(tail_steps)
    icr_arr = np.zeros(pool_size, dtype=np.float32)
    skills_arr = np.zeros((pool_size, len(SKILL_NAMES)), dtype=np.float32)
    modality_arr = np.zeros(pool_size, dtype=np.int8)
    t0 = time.time()

    try:
        # Parent handles are dropped before the fork so workers inherit no mapping.
        for name, (shape, dtype) in specs.items():
            np.lib.format.open_memmap(
                os.path.join(partial_dir, f'{name}.npy'),
                mode='w+', dtype=dtype, shape=shape,
            )
        gc.collect()

        completed = 0

        def _store(stats: dict[str, Any]) -> None:
            nonlocal completed
            acc.add(stats)
            icr_arr[stats['idx']] = stats['icr']
            skills_arr[stats['idx']] = stats['skills']
            modality_arr[stats['idx']] = stats['modality']
            completed += 1
            if completed == 1 or completed % 100 == 0 or completed == pool_size:
                elapsed = time.time() - t0
                rate = completed / max(elapsed, 1e-9)
                eta = (pool_size - completed) / max(rate, 1e-9)
                print(
                    f'  [{completed:>7,}/{pool_size:,}] {rate:7.1f} patients/s, '
                    f'elapsed {elapsed:6.1f}s, ETA {eta:6.1f}s',
                    flush=True,
                )

        staged = tuple(specs)
        if n_jobs <= 1:
            _worker_init(partial_dir, cfg, staged)
            for i in range(pool_size):
                _store(_worker(i))
        else:
            ctx = mp.get_context('fork' if 'fork' in mp.get_all_start_methods() else 'spawn')
            chunksize = max(1, min(16, pool_size // (n_jobs * 4) or 1))
            with ctx.Pool(
                processes=n_jobs, initializer=_worker_init,
                initargs=(partial_dir, cfg, staged),
            ) as pool:
                for stats in pool.imap_unordered(_worker, range(pool_size), chunksize=chunksize):
                    _store(stats)

        gen_secs = time.time() - t0
        print()
        print(f'All {pool_size:,} rows generated in {gen_secs:.1f}s '
              f'({pool_size / max(gen_secs, 1e-9):.1f} patients/s).')

        # A live mmap pins the inode after os.remove, doubling peak disk.
        _WORKER.clear()
        gc.collect()

        print(f'Transcoding {len(specs)} arrays to blosc2 (rows/chunk={effective_rpc})...', flush=True)

        t_trans = time.time()
        inventory, bg_dist, norm_acc = _transcode_to_blosc2(
            partial_dir, specs, effective_rpc, zstd_clevel, n_jobs, events
        )
        print(f'Transcode finished in {time.time() - t_trans:.1f}s.')

        baseline = _load_baseline_stats(baseline_stats) if baseline_stats else None
        if baseline_stats and baseline is None:
            print(f'  (baseline comparison skipped: {baseline_stats} unavailable)', flush=True)

        side_bytes: dict[str, int] = {}
        for fname, arr in (('icr.npy', icr_arr), (SKILLS_FILE, skills_arr),
                           (MODALITY_FILE, modality_arr)):
            path = os.path.join(partial_dir, fname)
            np.save(path, arr)
            _fsync_file(path)
            side_bytes[os.path.splitext(fname)[0]] = os.path.getsize(path)

        params = {
            'out_dir': out_dir,
            'pool_size': int(pool_size),
            'n_timesteps': int(context_steps),
            'sim_hours': float(sim_hours),
            'warmup_hours': float(warmup_hours),
            'warmup_offset_steps': int(warmup_offset_steps),
            'dt_minutes': float(DT_MINUTES),
            'hypo_oversample': float(hypo_oversample),
            'hypo_min_frac': float(hypo_min_frac),
            'hypo_threshold': float(hypo_threshold),
            'max_attempts': int(max_attempts),
            'rail_high': float(rail_high),
            'rail_low': float(rail_low),
            'rail_pin_min': float(rail_pin_min),
            'tail_reject_below': float(tail_reject_below),
            'seed_salt': int(seed_salt),
            'rows_per_chunk': int(effective_rpc),
            'zstd_clevel': int(zstd_clevel),
            'channels': list(channel_names(events)),
            'context_steps': int(context_steps),
            'tail_steps': int(tail_steps),
            'tail_arms': list(TAIL_ARMS),
            'tail_channels': list(tail_channel_names(events)),
            'skills': list(SKILL_NAMES),
            'cache_format': CACHE_FORMAT_VERSION,
            'modality': modality,
            'modality_mdi_fraction': float(mdi_share),
            'pump_aid_fraction': float(aid_share),
            'baseline_stats': baseline['source'] if baseline else None,
        }
        report = _finalize_report(acc, params, inventory, side_bytes, bg_dist, baseline)
        # The stats files land before the meta.json sentinel, fsync'd in the same flow.
        curves_acc, events_acc = _split_norm_acc(norm_acc)
        for fname, acc_part in ((NORM_STATS_FILE, curves_acc),
                                (NORM_STATS_EVENTS_FILE, events_acc)):
            if acc_part is None:
                continue
            norm_stats_path = os.path.join(partial_dir, fname)
            with open(norm_stats_path, 'w') as f:
                json.dump(_finalize_norm_stats(acc_part), f, indent=2)
            _fsync_file(norm_stats_path)
        # meta.json is the last file written -- its presence marks a complete
        # cache. fsync every file and the staging dir before the atomic rename so
        # a power loss cannot surface a sentinel-present, data-truncated cache.
        meta_path = os.path.join(partial_dir, 'meta.json')
        with open(meta_path, 'w') as f:
            json.dump(report, f, indent=2)
        _fsync_file(meta_path)
        _fsync_dir(partial_dir)

        old_dir = out_dir + '.old'
        if os.path.exists(out_dir):
            _remove_path(old_dir)
            os.rename(out_dir, old_dir)
        os.rename(partial_dir, out_dir)
        _fsync_dir(os.path.dirname(out_dir))
        _remove_path(old_dir)
    except BaseException:
        gc.collect()
        if os.path.exists(partial_dir):
            shutil.rmtree(partial_dir, ignore_errors=True)
        raise

    if dataset_md:
        # Relative to the cache, not the caller's cwd — matching --rerender-report,
        # which already joins onto the cache dir. Building from the repo root
        # otherwise drops the report into the repo and leaves the cache without one.
        md_path = (dataset_md if os.path.isabs(dataset_md)
                   else os.path.join(out_dir, dataset_md))
        with open(md_path, 'w') as f:
            f.write(_render_dataset_md(report))
        print(f'Wrote dataset report to {md_path}')

    print(f'Wrote cache to {out_dir}')
    return report


def _print_class_ratios(report: dict[str, Any]) -> None:
    gly = report['glycemia']
    print()
    print('Temporal class ratios (fraction of CGM time):')
    print(f'  hypo     (< 70 mg/dL): {100 * gly["class_hypo"]:6.2f}%')
    print(f'  in-range (70-180)    : {100 * gly["class_in_range"]:6.2f}%')
    print(f'  hyper    (> 180 mg/dL): {100 * gly["class_hyper"]:6.2f}%')


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Pre-generate a compressed pool of T1DMSIM trajectories + a DATASET.md report.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--out-dir', type=str, default='simulator_cache',
                        help='Output directory for the cached arrays.')
    parser.add_argument('--pool-size', type=int, default=50000,
                        help='Number of patient trajectories to generate.')
    parser.add_argument('--context-steps', type=int, default=DEFAULT_CONTEXT_STEPS,
                        help='Steps of behaviour-on context kept per patient. The '
                             'default is the contract (SPEC/cache.md).')
    parser.add_argument('--tail-steps', type=int, default=DEFAULT_TAIL_STEPS,
                        help='Steps of each behaviour-off counterfactual tail. The '
                             'default is the contract (SPEC/cache.md).')
    parser.add_argument('--warmup-hours', type=float, default=DEFAULT_WARMUP_HOURS,
                        help='Fixed hours discarded from the start of every run, '
                             'before the row\'s own uniform offset.')
    parser.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help='Worker processes (1 disables multiprocessing).')
    parser.add_argument('--rows-per-chunk', type=int, default=DEFAULT_ROWS_PER_CHUNK,
                        help='Compressed-chunk granularity in rows. Larger = faster '
                             'parallel transcode + slightly better ratio, but more '
                             'bytes decompressed per random-row read.')
    parser.add_argument('--zstd-clevel', type=int, default=DEFAULT_ZSTD_CLEVEL,
                        help='zstd compression level (1-9).')
    parser.add_argument('--hypo-oversample', type=float, default=0.0,
                        help='Extent of hypo oversampling: fraction of rows forced to be '
                             'hypo-rich via seed rejection sampling (0 disables).')
    parser.add_argument('--hypo-min-frac', type=float, default=DEFAULT_HYPO_MIN_FRAC,
                        help='Extent per row: min fraction of time below --hypo-threshold '
                             'a hypo-designated row must reach.')
    parser.add_argument('--hypo-threshold', type=float, default=BG_LOW,
                        help='BG cutoff (mg/dL) defining "hypo" for oversampling; lower it '
                             '(e.g. 54) to oversample more severe hypoglycemia.')
    parser.add_argument('--max-attempts', type=int, default=DEFAULT_MAX_ATTEMPTS,
                        help='Soft rejection cap per row for meeting the hypo target.')
    parser.add_argument('--rail-high', type=float, default=DEFAULT_RAIL_HIGH,
                        help='Ceiling (mg/dL) a window may not sit pinned against.')
    parser.add_argument('--rail-pin-min', type=float, default=DEFAULT_RAIL_PIN_MIN,
                        help='Discard a window with a run this long (min) at or above --rail-high.')
    parser.add_argument('--rail-low', type=float, default=DEFAULT_RAIL_LOW,
                        help='Discard a window with any bg_observed <= this (mg/dL).')
    parser.add_argument('--tail-reject-below', type=float, default=DEFAULT_TAIL_REJECT_BELOW,
                        help='Re-draw a row whose bg_observed in any tail arm dips below '
                             'this (mg/dL); 0 disables.')
    parser.add_argument('--seed-salt', type=int, default=0,
                        help='Salt folded into every seed; change to draw an independent corpus.')
    parser.add_argument('--dataset-md', type=str, default='DATASET.md',
                        help='Path for the rendered statistics report (empty to skip).')
    parser.add_argument('--baseline-stats', type=str, default=DEFAULT_BASELINE_STATS,
                        help='diff/stats.json to source the unbiased-simulator baseline for '
                             'the DATASET.md distribution comparison.')
    parser.add_argument('--no-baseline', action='store_true',
                        help='Skip the baseline distribution comparison in DATASET.md.')
    parser.add_argument('--force', action='store_true',
                        help='Replace an existing --out-dir once the new cache is built.')
    parser.add_argument('--events', action='store_true',
                        help='Also cache each dose as a point event at its onset step '
                             f'({", ".join(EVENT_CHANNELS)}) and fit '
                             f'{NORM_STATS_EVENTS_FILE}.')
    parser.add_argument('--modality', choices=MODALITIES, default='mixed',
                        help='Therapy of every patient: mdi, sap (sensor-augmented pump), aid '
                             '(automated delivery), or the simulator\'s mixed population. '
                             'Single-modality builds skip the mixed-population baseline.')
    parser.add_argument('--rerender-report', type=str, default=None, metavar='CACHE_DIR',
                        help='Re-emit DATASET.md for an already-built cache from its '
                             'meta.json, without regenerating any trajectories.')
    args = parser.parse_args()

    if args.rerender_report:
        meta_path = os.path.join(args.rerender_report, 'meta.json')
        with open(meta_path) as f:
            report = json.load(f)
        got = report.get('cache_format')
        if got != CACHE_FORMAT_VERSION:
            print(f'{meta_path}: cache_format {got!r}, not {CACHE_FORMAT_VERSION!r}. '
                  f'Rebuild the cache; its report cannot be rendered from here.',
                  file=sys.stderr)
            return 2
        md_path = os.path.join(args.rerender_report, args.dataset_md)
        with open(md_path, 'w') as f:
            f.write(_render_dataset_md(report))
        print(f'Wrote dataset report to {md_path}')
        _print_class_ratios(report)
        return 0

    report = build_cache(
        out_dir=args.out_dir,
        pool_size=args.pool_size,
        context_steps=args.context_steps,
        tail_steps=args.tail_steps,
        warmup_hours=args.warmup_hours,
        n_jobs=args.jobs,
        rows_per_chunk=args.rows_per_chunk,
        zstd_clevel=args.zstd_clevel,
        hypo_oversample=args.hypo_oversample,
        hypo_min_frac=args.hypo_min_frac,
        hypo_threshold=args.hypo_threshold,
        max_attempts=args.max_attempts,
        rail_high=args.rail_high,
        rail_low=args.rail_low,
        rail_pin_min=args.rail_pin_min,
        tail_reject_below=args.tail_reject_below,
        seed_salt=args.seed_salt,
        dataset_md=args.dataset_md,
        baseline_stats=None if args.no_baseline else args.baseline_stats,
        force=args.force,
        events=args.events,
        modality=args.modality,
    )
    _print_class_ratios(report)
    return 0


if __name__ == '__main__':
    sys.exit(main())
