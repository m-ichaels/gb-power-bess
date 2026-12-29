import numpy as np
import pytest

from gbpower.stats import auc, block_days, bootstrap_daily, bootstrap_grouped, brier


def test_auc_known_cases():
    y = np.array([0, 0, 1, 1])
    assert auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    # one of four positive-negative pairs misordered
    assert auc(y, np.array([0.1, 0.85, 0.8, 0.9])) == 0.75


def test_auc_matches_pair_count():
    rng = np.random.default_rng(1)
    y = rng.random(300) < 0.4
    s = np.round(rng.normal(size=300) + y, 1)  # rounding creates ties
    pos, neg = s[y], s[~y]
    pairs = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    assert auc(y, s) == pytest.approx(pairs)


def test_fast_auc_on_row_subsets_matches_the_direct_formula():
    from gbpower.stats import auc_on_rows

    rng = np.random.default_rng(8)
    y = rng.random(2000) < 0.45
    s = np.round(rng.normal(size=2000) + 0.8 * y, 2)
    f = auc_on_rows(y, s)
    assert f(np.arange(2000)) == pytest.approx(auc(y, s))
    ix = rng.integers(0, 2000, 2000)  # a bootstrap resample, with repeats
    assert f(ix) == pytest.approx(auc(y[ix], s[ix]))


def test_brier():
    assert brier(np.array([1, 0]), np.array([1.0, 0.0])) == 0.0
    assert brier(np.array([1, 0]), np.array([0.5, 0.5])) == 0.25


def test_block_days_shape_and_range():
    rng = np.random.default_rng(0)
    idx = block_days(100, 7, rng)
    assert len(idx) == 100 and idx.min() >= 0 and idx.max() < 100


def test_bootstrap_mean_interval_has_textbook_width():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, 2000)
    est, lo, hi = bootstrap_daily(x, block=1, n_boot=2000, seed=3)
    assert lo < est < hi
    assert hi - lo == pytest.approx(2 * 1.96 / np.sqrt(2000), rel=0.15)


def test_blocks_widen_the_interval_under_autocorrelation():
    rng = np.random.default_rng(4)
    e = rng.normal(size=3000)
    x = np.empty_like(e)
    x[0] = e[0]
    for t in range(1, len(e)):
        x[t] = 0.8 * x[t - 1] + e[t]
    _, lo1, hi1 = bootstrap_daily(x, block=1, n_boot=1000, seed=5)
    _, lo2, hi2 = bootstrap_daily(x, block=30, n_boot=1000, seed=5)
    # long-run s.d. of an AR(1) with phi = 0.8 is 1/(1-0.8) = 5 times the innovation's,
    # against 1/sqrt(1-0.64) = 1.67 for the marginal: blocks should widen the interval ~3x
    assert (hi2 - lo2) > 2.0 * (hi1 - lo1)


def test_grouped_bootstrap_on_day_labels():
    rng = np.random.default_rng(6)
    day = np.repeat(np.arange(200), 48)
    v = rng.normal(5, 1, len(day))
    est, lo, hi = bootstrap_grouped(day, lambda ix: v[ix].mean(), n_boot=300, seed=1)
    assert lo < est < hi and est == pytest.approx(5, abs=0.05)
