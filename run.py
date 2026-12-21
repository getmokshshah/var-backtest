"""Run the backtest in the README. Writes results.json, forecasts.json and the figures.

Prices come from Yahoo Finance on the first run and are cached in data/.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotstyle import AXIS, BLUE, GRID, ORANGE, RED, save, title
from var import breach_after_breach, coverage_test, var_forecasts

HERE = Path(__file__).parent
WEIGHTS = {"SPY": 0.6, "IEF": 0.4}                  # stocks and 7-10 year Treasuries, rebalanced daily
START, END = "2002-07-01", "2026-12-19"             # END is exclusive


def load_returns():
    path = HERE / "data" / "prices.csv"
    if not path.exists():
        import yfinance as yf
        close = yf.download(list(WEIGHTS), start=START, end=END, auto_adjust=True, progress=False)["Close"].dropna()
        path.parent.mkdir(exist_ok=True)
        close.to_csv(path)
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    return (prices.pct_change().dropna() * pd.Series(WEIGHTS)).sum(axis=1)


def fig_counts(counts, days):
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    names = list(counts)[::-1]
    c0 = counts[names[0]]
    ax.axvspan(c0["range_low"], c0["range_high"], color=GRID, alpha=0.8, linewidth=0, label="95% range if the model is right")
    ax.axvline(c0["expected"], color=ORANGE, label="Expected")
    ax.barh(names, [counts[n]["breaches"] for n in names], height=0.5, color=BLUE)
    for i, n in enumerate(names):
        ax.text(counts[n]["breaches"] + 1.5, i, str(counts[n]["breaches"]), va="center", fontsize=9)
    ax.grid(axis="y", visible=False); ax.set_xlabel("Days the loss was larger than the 99% VaR")
    ax.set_xlim(0, 1.16 * max(c["breaches"] for c in counts.values())); ax.legend(loc="lower right")
    title(ax, "Only the model with both fixes has the right number of breaches",
          f"{days:,} one-day forecasts of the 99% VaR for a 60/40 portfolio")
    save(fig, "breach-counts")


def fig_covid(loss, f):
    fig, ax = plt.subplots()
    w = slice("2020-01-15", "2020-06-30")
    ax.bar(loss[w].index, 100 * loss[w], width=1, color=BLUE, alpha=0.45, label="Daily loss")
    ax.plot(100 * f["Fixed historical"][w], color=RED, label="Fixed historical VaR")
    ax.plot(100 * f["EWMA historical"][w], color=ORANGE, label="EWMA historical VaR")
    ax.axhline(0, color=AXIS, lw=0.8); ax.set_ylabel("Loss, % of portfolio"); ax.legend(loc="upper right")
    title(ax, "A fixed window learns about a crash after it is over", "60/40 portfolio, January to June 2020")
    save(fig, "covid")


def fig_by_year(breaches):
    fig, ax = plt.subplots()
    yearly = breaches[["Fixed historical", "EWMA historical"]].groupby(breaches.index.year).sum()
    x = np.arange(len(yearly))
    ax.bar(x - 0.2, yearly["Fixed historical"], width=0.38, color=RED, label="Fixed historical")
    ax.bar(x + 0.2, yearly["EWMA historical"], width=0.38, color=ORANGE, label="EWMA historical")
    ax.axhline(2.52, color=BLUE, lw=1.2, label="Expected, about 2.5 a year")
    ax.set_xticks(x[::3], yearly.index[::3]); ax.set_yticks(range(0, 25, 5)); ax.set_ylabel("Breaches in the year"); ax.legend(loc="upper right")
    title(ax, "The fixed window fails in bunches", "Breaches of the 99% VaR by calendar year")
    save(fig, "by-year")
    return yearly


if __name__ == "__main__":
    returns = load_returns()
    f = var_forecasts(returns)
    loss = -returns.loc[f.index]
    breaches = f.lt(loss, axis=0)
    f95 = var_forecasts(returns, level=0.95)
    counts = {m: {**coverage_test(breaches[m]), **breach_after_breach(breaches[m]), "average_var": f[m].mean(),
                  "average_loss_on_breach": loss[breaches[m]].mean()} for m in f}
    fig_counts(counts, len(f)); fig_covid(loss, f); yearly = fig_by_year(breaches)
    r = returns.loc[f.index]
    results = {
        "first": str(f.index[0].date()), "last": str(f.index[-1].date()), "counts_99": counts,
        "counts_95": {m: coverage_test(f95[m].lt(loss), 0.95) for m in f95},
        "excess_kurtosis": r.kurt(), "daily_volatility": r.std(), "worst_loss": loss.max(), "worst_day": str(loss.idxmax().date()),
        "worst_in_std": loss.max() / r.std(), "by_year": {str(y): row.to_dict() for y, row in yearly.iterrows()},
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=1, default=float))
    series = {"dates": [str(d.date()) for d in f.index], "loss": (100 * loss).round(3).tolist(),
              "var99": {m: (100 * f[m]).round(3).tolist() for m in f}}
    (HERE / "forecasts.json").write_text(json.dumps(series, separators=(",", ":")))
    print(json.dumps(results, default=lambda x: round(float(x), 5)))
