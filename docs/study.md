# Moving-average selection and cross-asset performance

The original group study asked two related questions. Can a moving-average rule tuned on past S&P 500 prices beat a fixed rule in the next period? Can a classifier built from the same price history improve on either a fixed rule or passive exposure in other markets?

## What the original experiments recorded

The team used Yahoo Finance daily adjusted closing prices from 2010 through December 2024, subject to listing history. The first notebook recorded 3,773 observations each for the S&P 500, Apple and GLD, 3,758 for Bitcoin and 3,907 for EUR/USD. The second notebook retained the same comparison tables despite a failed download in its saved session. The figures below are archived outputs. The original daily snapshot was unavailable for an independent rerun.

### S&P 500

The fixed crossover earned a reported **7.87% CAGR** against **11.66%** for buy-and-hold. Annualized volatility fell from 17.24% to 13.67%, yet both paths recorded a maximum drawdown of 33.92%. Lower average volatility did little to soften the deepest loss in this sample.

The best full-history window pair was 20/180. Restricting selection to the pre-2020 period gave 50/120. The latter beat 50/200 on the single holdout under the original procedure, but the [five expanding-window tests](walk-forward.svg) show that this result depended on the evaluation period. Fold four alone contributed a +0.54 gap. Across the other four folds, the average gap was about −0.07 using rounded scores.

### Five-asset comparison

The table gives the original 2020–2024 **CAGR divided by annualized volatility**, rounded to two decimals. The original code called this measure Sharpe and assigned a score of zero when volatility was zero.

| Instrument | Buy and hold | SMA 50/200 | Logistic rule |
| --- | ---: | ---: | ---: |
| S&P 500 index | 0.61 | 0.51 | 0.63 |
| Apple | 0.92 | 0.70 | 0.62 |
| SPDR Gold Shares | 0.71 | 0.42 | 0.77 |
| Bitcoin / USD | 0.79 | 0.67 | 0.84 |
| EUR / USD | −0.19 | −0.19 | 0.00 |

On Apple, passive exposure led the classifier by 0.30. The classifier's lead over passive exposure was only 0.02 on the index. A score of 0.00 for EUR/USD can reflect sitting in cash, so it gives little evidence of forecasting ability.

The original standalone holdout and cross-asset table produced different scores for the same fixed index rule. The standalone test restarted both rolling windows at the split, whereas the cross-asset analysis retained prior prices. Restarting a 200-observation average can keep the strategy in cash for much of the first test year. The current code carries prior history into every test period.

## Current experiment design

### Signal timing

For a return from close *t−1* to close *t*, the decision uses prices through *t−1*. Both active strategies are long or flat. Buy-and-hold remains fully invested. Cash earns zero. This convention assumes execution at the signal close, with no slippage or costs.

- **Fixed rule.** Hold when the 50-observation simple moving average exceeds the 200-observation average. A tie means cash.
- **Logistic rule.** Fit a separate L2-regularized model per asset. The inputs are the moving-average spread divided by price, the distance from the 200-observation average divided by price, and the trailing 50-observation standard deviation of simple returns. Hold when the estimated probability of a positive 20-observation forward return exceeds 55%. Reevaluate daily.
- **Training boundary.** Construct forward returns using only prices before 2020-01-01. Discard training rows whose targets have yet to mature. Fit the scaler and model once. Retain forecasts through the final test date, including dates with no observable future label.

### S&P 500 model selection

The grid crosses short windows from 20 to 100 in steps of 10 with long windows from 120 to 300 in steps of 20. All 90 candidates begin scoring after 300 observations. The fixed baseline experiment separately starts after 200 observations.

Select the highest training Sharpe ratio, then score the selected rule and fixed 50/200 rule on identical test dates. Run this protocol once at the 2020 cutoff and separately on five expanding training windows with consecutive test blocks. These exercises overlap in time. The full-history heatmap is descriptive and never selects a test rule.

### Measurement and uncertainty

For simple returns with mean $\bar r$, sample standard deviation $s$ and $A$ observations per year, the annualized Sharpe ratio is $\sqrt{A}\,\bar r/s$ at a zero risk-free rate. Zero volatility yields an undefined score. CAGR compounds the realized returns, and drawdown starts from unit wealth. The annualization convention is 365 for Bitcoin and 252 for the other series.

The bootstrap draws 5,000 samples with replacement from the fixed rule's realized S&P 500 returns. Each draw matches the observed series length. The 2.5th, 50th and 97.5th percentiles describe the simulated CAGR distribution. Independent resampling breaks serial dependence and does not establish outperformance over a benchmark.

Trading uses each asset's own observed dates. For correlation and PCA, prices are first restricted to common dates so returns cover matching intervals. K-means uses five standardized return histories as its five observations. Clusters are exploratory. The original notebook clustered dates and then attached asset names to the first few labels, so the historical cluster interpretation is excluded.

## Limits

The five instruments were chosen in advance of this implementation and represent a small universe. There is no modeled spread, tax, market impact, FX carry or funding cost. The S&P 500 price index omits reinvested dividends. Overlapping 20-observation labels reduce the effective sample size. A fresh download can also reflect revisions to historical prices. Use a fixed local snapshot and the recorded package versions when comparing changes to the code.
