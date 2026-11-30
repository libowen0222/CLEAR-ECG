"""Unit tests for fixed-statistics normalization and streaming equivalence."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.pipeline import robust_scale  # noqa: E402


def test_robust_scale_record_stats():
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 2.0, size=5000)
    scaled, stats = robust_scale(x)
    assert np.median(scaled) == np.clip(np.median(scaled), -5.0, 5.0)
    assert abs(np.median(scaled)) < 1e-6
    assert stats["source"] == "record"


def test_robust_scale_fixed_stats():
    rng = np.random.default_rng(1)
    fixed = {"median": 0.5, "mad": 1.2}
    x = rng.normal(0.5, 1.2, size=5000)
    scaled, stats = robust_scale(x, fixed_stats=fixed)
    assert stats["median"] == fixed["median"]
    assert stats["mad"] == fixed["mad"]
    assert stats["source"] == "fixed_train"
    scaled2, _ = robust_scale(x, fixed_stats=fixed)
    assert np.array_equal(scaled, scaled2)


def test_robust_scale_fixed_matches_record_when_identical():
    rng = np.random.default_rng(2)
    x = rng.normal(size=4000)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    s_record, _ = robust_scale(x)
    s_fixed, _ = robust_scale(x, fixed_stats={"median": med, "mad": mad})
    assert np.allclose(s_record, s_fixed)