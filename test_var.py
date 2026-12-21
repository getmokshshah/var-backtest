import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from var import WINDOW, breach_after_breach, coverage_test, ewma_volatility, var_forecasts


def normal_returns(n=20_000, sigma=0.01, seed=0):
    return pd.Series(np.random.default_rng(seed).normal(0, sigma, n))


def test_all_models_find_the_true_var_of_normal_returns():
    f = var_forecasts(normal_returns())
    np.testing.assert_allclose(f.mean(), norm.ppf(0.99) * 0.01, rtol=0.04)


def test_ewma_by_hand():
    r = pd.Series([0.01] * 20 + [0.03, 0.0])
    v = ewma_volatility(r)
    assert v.iloc[20] == pytest.approx(0.01)        # the 3% day is not known yet
    assert v.iloc[21] == pytest.approx(np.sqrt(0.94 * 0.01**2 + 0.06 * 0.03**2))


def test_forecasts_ignore_the_future():
    r = normal_returns(1500)
    changed = r.copy()
    changed.iloc[1000:] *= 10
    a, b = var_forecasts(r), var_forecasts(changed)
    pd.testing.assert_frame_equal(a.loc[:1000], b.loc[:1000])
    assert not np.allclose(a.loc[1001:], b.loc[1001:])


def test_historical_var_is_a_quantile_of_the_window():
    r = normal_returns(1000)
    t = 700
    expected = -np.quantile(r.iloc[t - WINDOW:t], 0.01)
    assert var_forecasts(r)["Fixed historical"].loc[t] == pytest.approx(expected)


def test_coverage_test():
    exact = pd.Series([True] * 10 + [False] * 990)
    assert coverage_test(exact)["p_value"] > 0.9
    too_many = pd.Series([True] * 25 + [False] * 975)
    assert coverage_test(too_many)["p_value"] < 0.001


def test_clustering_measure():
    alone = pd.Series(np.arange(5000) % 100 == 0)
    pairs = pd.Series(np.isin(np.arange(5000) % 200, (0, 1)))
    assert breach_after_breach(alone)["followed"] == 0
    assert breach_after_breach(pairs)["followed"] == pytest.approx(0.5, abs=0.03)
