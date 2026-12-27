# Fake skill: how a volatility model can score R² = 0.91 on pure noise

**[Try it in your browser](https://haykalrubiarto.github.io/volatility-forecasting/)**: slide the sheets apart and watch the score fall.

![R² by test setup, on noise and on SPY](fake_skill.png)

Many volatility forecasting projects report R² above 0.9. This one asks how much of that the
model earns and how much the test setup invents.

The trick is to use markets where the right answer is known:

1. **Pure noise.** There is nothing to forecast, so any skill a setup reports is fake.
2. **A simulated market.** The perfect forecast is known, so we can see whether a scoring method recognises it.

## Results

**1. A linear model and a small LSTM, five test setups**

| Setup | Noise, linear | Noise, LSTM | SPY, linear | SPY, LSTM (range over 5 seeds) |
|---|---:|---:|---:|---:|
| Next day, honest | 0.00 | 0.00 | 0.05 | 0.03 (-0.03 to 0.07) |
| Next day, series decomposed (EMD) before splitting | 0.49 | 0.48 | 0.55 | 0.52 (0.47 to 0.55) |
| Next 22 days, honest | -0.02 | -0.04 | 0.20 | 0.19 (0.15 to 0.23) |
| Next 22 days, data scaled before splitting | -0.02 | -0.04 | 0.20 | 0.19 (0.15 to 0.23) |
| Tomorrow's 22-day window, 21 days already known | 0.91 | 0.90 | 0.98 | 0.97 (0.96 to 0.98) |

All values are R² on unseen days. The true value on noise is 0. Noise columns average 30 markets.
Compare each shortcut with the honest row for the same horizon.

- **The setup matters far more than the model.** On SPY, decomposing first lifts the linear model from 0.05 to 0.55,
  and using a mostly known target lifts it from 0.20 to 0.98. The LSTM stays within 0.08 of the
  linear model in every SPY row, for all five seeds.
- **The biggest problem is not a data leak.** Tomorrow's 22-day rolling volatility is 21 days
  that already happened plus one that has not. Both models pass a look-ahead test and still score
  about 0.9 on noise, in line with the (21/22)² = 0.91 that theory predicts.
- **Copying yesterday's number scores 0.98 on SPY**, slightly ahead of all five LSTM runs, with no model at all.
- **Scaling too early, the most familiar warning, barely matters here.** It cannot affect least squares. It
  does change the LSTM's forecasts, but not its average score to two decimals.
- **Decomposing the full series first is a real leak.** Each past value is computed using future ones.

**2. Can the score recognise a perfect forecast?** The true volatility of a simulated GARCH market
against yesterday's rolling volatility, over 200 markets:

| Score | Perfect forecast wins |
|---|---:|
| RMSE against rolling volatility | 0% |
| QLIKE against the next day's return | 100% |

Grading a one-day forecast against a 22-day average makes the perfect model lose every time. SPY shows the
same reversal: GARCH(1,1) loses on the first score (0.254 vs 0.068) and wins on the second (0.999 vs 1.066).
A "neural network beats GARCH" result built on the first score says little about either model.

## Why these setups

They come from reading the code of 11 public volatility forecasting projects. Four used a target that was mostly
already known, two scaled before splitting and one decomposed before splitting. This is a small,
hand-picked sample, not an estimate of how common the problems are.

## Run it

```bash
pip install yfinance arch matplotlib EMD-signal torch
python fake_skill.py           # both experiments, saves the chart (about 3 minutes)
python fake_skill.py --check   # self-test, no internet needed
```

## Limits

- The LSTM is small (16 units, last 5 values as input) and untuned. Its similar scores
  are not evidence that LSTMs cannot beat linear models.
- SPY is one asset and one test period, and the GARCH comparison has no significance test.
- Yahoo prices update daily, so SPY numbers will drift slightly.

## Related work

- Kapoor and Narayanan, [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048)
- Hewamalage et al., [Forecast Evaluation for Data Scientists](https://arxiv.org/abs/2203.10716)
- Albelali and Ahmed, [Hidden Leaks in Time Series Forecasting](https://arxiv.org/abs/2512.06932)
