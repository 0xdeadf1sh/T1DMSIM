"""Compatibility test for the flat top-level meta.json keys the T1DMAI loader reads.

T1DMAI's T1DMDataset._load_cache validates a set of FLAT top-level keys, which
_finalize_report mirrors out of report['params']. The geometry keys are what a
consumer gates on in place of a simulated-hours scalar."""

import json
import os
import sys

import numpy as np
import pytest

pytest.importorskip("blosc2")  # cache_simulator imports blosc2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cache_simulator as cs  # noqa: E402


def test_meta_carries_flat_compat_keys(tmp_path):
    out_dir = str(tmp_path / "cache")
    cs.build_cache(
        out_dir=out_dir,
        pool_size=6,
        context_steps=666,
        warmup_hours=48.0,
        n_jobs=1,
        dataset_md='',
        baseline_stats=None,
        force=True,
    )

    with open(os.path.join(out_dir, "meta.json")) as f:
        meta = json.load(f)

    required = (
        'pool_size', 'n_timesteps', 'sim_hours', 'simulator_warmup_hours',
        'patient_uniform_sample_prob', 'dt_minutes', 'channels', 'cache_format',
        'context_steps', 'tail_steps', 'tail_arms', 'tail_channels',
    )
    for key in required:
        assert key in meta, f"meta.json missing flat key {key!r}"

    assert meta['pool_size'] == 6
    assert meta['n_timesteps'] == 666
    assert meta['sim_hours'] == 55.5
    assert meta['simulator_warmup_hours'] == 48.0
    assert meta['patient_uniform_sample_prob'] == 0.0
    assert meta['dt_minutes'] == 5
    assert tuple(meta['channels']) == cs.CHANNEL_NAMES
    assert meta['cache_format'] == 'blosc2-ndarray-v5'
    assert meta['modality_mdi_fraction'] == cs.simulator.MODALITY_MDI_FRACTION
    modality = np.load(os.path.join(out_dir, cs.MODALITY_FILE))
    assert modality.shape == (6,) and modality.dtype == np.int8
    assert set(modality.tolist()) <= set(cs.MODALITY_CODES.values())

    # The context alone is n_timesteps; the tails are their own arrays.
    assert meta['context_steps'] == 666
    assert meta['tail_steps'] == cs.DEFAULT_TAIL_STEPS
    assert tuple(meta['tail_arms']) == cs.TAIL_ARMS
    assert tuple(meta['tail_channels']) == cs.TAIL_CHANNEL_NAMES


def test_rerender_refuses_a_foreign_cache_format(tmp_path, monkeypatch, capsys):
    cache = tmp_path / 'old'
    cache.mkdir()
    (cache / 'meta.json').write_text(json.dumps({'cache_format': 'blosc2-ndarray-v2'}))
    monkeypatch.setattr(sys, 'argv',
                        ['cache_simulator.py', '--rerender-report', str(cache)])
    assert cs.main() == 2
    err = capsys.readouterr().err
    assert 'blosc2-ndarray-v2' in err and cs.CACHE_FORMAT_VERSION in err
    assert not (cache / 'DATASET.md').exists()


def test_contract_geometry_is_the_default():
    # SPEC/cache.md fixes both; a cache built to other arithmetic cannot train.
    assert cs.DEFAULT_CONTEXT_STEPS == cs.MAX_CONTEXT_PATCHES * cs.PATCH_SIZE == 2016
    assert cs.DEFAULT_TAIL_STEPS == 96 and cs.DEFAULT_TAIL_STEPS % cs.PATCH_SIZE == 0
    assert cs.DEFAULT_WARMUP_OFFSET_STEPS == 288
    assert cs.TAIL_ARMS == ('none', 'bolus', 'carbs', 'bolus_carbs')
    assert cs.SKILL_NAMES == ('dietary_discipline', 'attentiveness',
                              'dosing_competence', 'lifestyle_consistency')
