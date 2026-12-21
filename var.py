"""Four one-day Value-at-Risk forecasts from two yes/no choices, and the test that judges them.

Choice 1, volatility:  FIXED (standard deviation of the last 500 days) or EWMA (recent days count more).
Choice 2, tail shape:  NORMAL (bell curve) or HISTORICAL (quantile of what actually happened).

Losses are positive numbers. Every forecast for day t uses returns up to day t - 1 only.
"""
import numpy as np
import pandas as pd
from scipy.stats import binom, norm

WINDOW = 500                                        # trading days of history
DECAY = 0.94                                        # RiskMetrics daily decay factor


def ewma_volatility(returns, decay=DECAY):
    """sigma_t^2 = decay * sigma_{t-1}^2 + (1 - decay) * r_{t-1}^2, a forecast made at the end of day t - 1."""
    r2 = returns.to_numpy() ** 2
    var = np.empty(len(r2))
    var[0] = r2[:20].mean()                         # starting guess; forgotten long before it is used
    for t in range(1, len(r2)):
        var[t] = decay * var[t - 1] + (1 - decay) * r2[t - 1]
    return pd.Series(np.sqrt(var), returns.index)


def var_forecasts(returns, level=0.99, window=WINDOW):
    """One column per model: the loss that should be exceeded on 1 - level of days."""
    z = norm.ppf(level)
    past = returns.shift(1).rolling(window)         # days t - window ... t - 1
    ewma = ewma_volatility(returns)
    standardized = returns / ewma                   # each return in units of that day's forecast volatility
    past_standardized = standardized.shift(1).rolling(window)
    return pd.DataFrame({
        "Fixed normal": z * past.std(),
        "Fixed historical": -past.quantile(1 - level),
        "EWMA normal": z * ewma,
        "EWMA historical": -past_standardized.quantile(1 - level) * ewma,
    }).iloc[window + 20:]


def coverage_test(breaches, level=0.99):
    """If the model is right, the number of breaches is Binomial(n, 1 - level).

    Returns the count, the expected count, the central 95% range and a two-sided p-value.
    """
    n, x, p = len(breaches), int(breaches.sum()), 1 - level
    lower, upper = binom.cdf(x, n, p), binom.sf(x - 1, n, p)
    return {"days": n, "breaches": x, "expected": n * p,
            "range_low": int(binom.ppf(0.025, n, p)), "range_high": int(binom.ppf(0.975, n, p)),
            "p_value": min(1.0, 2 * min(lower, upper))}


def breach_after_breach(breaches):
    """Share of breaches that were followed by another within five trading days, and what chance would give."""
    b = breaches.to_numpy()
    followed = np.array([b[i + 1:i + 6].any() for i in np.flatnonzero(b) if i + 5 < len(b)])
    return {"followed": followed.mean(), "by_chance": 1 - (1 - b.mean()) ** 5}
