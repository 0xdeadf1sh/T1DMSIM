"""Tests for the hypo-oversampling shift of a built pool."""

import os
import sys

import pytest

pytest.importorskip("blosc2")  # cache_simulator imports blosc2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cache_simulator as cs  # noqa: E402


def _build(tmp_path, name, **kw):
    defaults = dict(
        # 24 h of warmup: a shorter lead-in leaves the 333 min Sg transient in the pool.
        pool_size=36, context_steps=216, warmup_hours=24.0, n_jobs=1,
        dataset_md='', seed_salt=7,
    )
    defaults.update(kw)
    return cs.build_cache(out_dir=str(tmp_path / name), **defaults)


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    tp = tmp_path_factory.mktemp("caches")
    base = _build(tp, "unbiased", hypo_oversample=0.0)
    over = _build(tp, "oversampled", hypo_oversample=1.0, hypo_min_frac=0.06)
    return base, over


def test_oversampled_shifts_relative_to_unbiased(reports):
    base, over = reports
    assert over['glycemia']['frac_below70'] > base['glycemia']['frac_below70']
    assert over['glycemia']['bg_mean'] < base['glycemia']['bg_mean']


def test_oversampled_build_is_deterministic(tmp_path):
    r1 = _build(tmp_path, "d1", hypo_oversample=0.5)
    r2 = _build(tmp_path, "d2", hypo_oversample=0.5)
    assert r1['glycemia'] == r2['glycemia']
