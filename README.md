# Why do VaR models fail, and what fixes them?

A 99% one-day Value-at-Risk is a loss that should be exceeded on one day in a hundred. That makes it easy to check: count the days it was exceeded. I forecast the VaR of a 60/40 stock and bond portfolio on each of 5,617 days from August 2004 to December 2026, using four models that differ in two choices. The expected count is 56. The textbook model, a normal distribution with a fixed window, was exceeded 136 times. Fixing the tails alone gives 94, and fixing the volatility alone gives 120. Doing both gives 64, the only count of the four that is consistent with a correct model.

## Two choices, four models

Every simple VaR model answers two questions.

**How volatile is tomorrow?**

- *Fixed*: the standard deviation of the last 500 days, each day counting the same.
- *EWMA*: an exponentially weighted average, in which recent days count more:

$$\sigma_t^2 = 0.94\,\sigma_{t-1}^2 + 0.06\,r_{t-1}^2 .$$

**What shape is the distribution?**

- *Normal*: a bell curve, so the 99% VaR is $2.33\,\sigma$.
- *Historical*: no assumed shape. Take the 1% quantile of the last 500 returns.

That gives four models:

| | Normal | Historical |
|---|---|---|
| **Fixed** | $2.33 \times$ the 500-day standard deviation | 1% quantile of the last 500 returns |
| **EWMA** | $2.33 \times \sigma_t$ | 1% quantile of the last 500 values of $r_s/\sigma_s$, times $\sigma_t$ |

The last cell combines the two ideas. Dividing each past return by the volatility forecast for its day puts calm days and wild days on the same scale. The quantile of those scaled returns gives the shape of the tail, and multiplying by today's $\sigma_t$ puts it back at today's level of risk. This is known as filtered historical simulation.

All forecasts for day $t$ use returns up to day $t-1$. The 0.94 is the RiskMetrics value and the 500 days are fixed; neither is fitted. The portfolio is 60% SPY and 40% IEF (7-10 year Treasuries), rebalanced daily, with dividends included.

## The test

Call a day a *breach* if the loss was larger than the VaR. If a model is right, each day is a breach with probability 1%, independently of the others. The number of breaches in $n$ days is then binomial, with mean $0.01\,n$ and standard deviation

$$\sqrt{n \times 0.01 \times 0.99} .$$

For $n = 5{,}617$ that is $56.2 \pm 7.5$, and a correct model should land between 42 and 71 about 95% of the time.

![Only the model with both fixes has the right number of breaches](figures/breach-counts.png)

| Model | Breaches | p-value | Followed by another within 5 days | Expected by chance |
|---|---|---|---|---|
| Fixed normal | 136 | < 0.0001 | 47% | 12% |
| Fixed historical | 94 | < 0.0001 | 38% | 8% |
| EWMA normal | 120 | < 0.0001 | 17% | 10% |
| EWMA historical | 64 | 0.32 | 11% | 6% |

The two fixes solve two different problems.

**The normal distribution has the wrong tail.** Going from normal to historical cuts the count from 136 to 94, and from 120 to 64. Losses of more than three standard deviations happened on 51 days, and a normal distribution allows for about 8. The worst day, 12 March 2020, lost 5.7%, which is 8.4 standard deviations.

**The fixed window has the wrong volatility.** This shows in the timing. With a fixed window, 38% to 47% of breaches are followed by another within five days, when chance would give about 10%. Large moves come in clusters, and a 500-day average barely notices when one starts.

![A fixed window learns about a crash after it is over](figures/covid.png)

From 21 February to 13 March 2020 the fixed historical VaR went from 1.5% to 1.8%, while losses reached 4.3% and 5.7%. The EWMA model went from 0.9% to 8.1%. Both missed the first two days, 24 and 25 February. No model that looks only at past returns can see the first day coming; the difference is what happens next.

![The fixed window fails in bunches](figures/by-year.png)

In 2008 the fixed historical model had 21 breaches against an expected 2.5. The EWMA version had 2.

## The 95% level hides the problem

The same test at the 95% level, where 281 breaches are expected and 249 to 313 is the 95% range:

| Model | Breaches at 95% | p-value |
|---|---|---|
| Fixed normal | 273 | 0.66 |
| Fixed historical | 306 | 0.13 |
| EWMA normal | 296 | 0.37 |
| EWMA historical | 288 | 0.68 |

All four pass the count test. It says nothing about whether the breaches bunch together. A normal curve with the right standard deviation is a decent description of a one-in-twenty day and a bad one of a one-in-a-hundred day. A model that passes at 95% has not been tested where it matters.

## What I would run

EWMA historical. It is the only model of the four with the right number of breaches at 99%, it needs no fitted parameters, and each part of it can be explained in a sentence. It has two costs. Its VaR moves quickly, so a trading limit tied to it tightens right after a loss, when selling is most expensive. And its breaches still bunch together: 11% are followed by another within five days, against 6% by chance. The number of breaches is right, but they are not independent of each other.

## What this does not show

- **VaR says nothing about how bad a breach is.** On breach days the average loss was 1.6% for EWMA historical and 2.2% for fixed historical. Expected shortfall, the average loss beyond the VaR, is the measure for that.
- **One simple portfolio.** It has two liquid assets and no options. With options, the portfolio's return is not a fixed weighted sum and past returns would need full repricing.
- **The binomial test only counts.** It assumes breaches are independent and does not test it, which is why I report clustering separately.
- **500 days gives a rough 1% quantile.** It rests on the five worst days in the window.

## Next step

Forecast and test expected shortfall with the same four models. Bank capital rules now use it in place of VaR, and it measures the thing VaR leaves out.

## Reproduce

```
pip install -r requirements.txt
python -m pytest
python run.py
```

`var.py` has the forecasts and the tests of them. `run.py` downloads prices from Yahoo Finance, caches them in `data/`, and writes `results.json`, `forecasts.json` and the figures.

## References

- Barone-Adesi, G., Giannopoulos, K. and Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets* 19(5), 583-602.
- J.P. Morgan/Reuters (1996). *RiskMetrics Technical Document*, 4th edition.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives* 3(2), 73-84.
