# Fake skill: how a volatility model can score R² = 0.91 on pure noise

![R² by test setup, on noise and on SPY](fake_skill.png)

Many volatility forecasting projects report R² above 0.9. This one asks how much of that the
model earns and how much the test setup invents.

The trick is to use markets where the right answer is known:

1. **Pure noise.** There is nothing to forecast, so any skill a setup reports is fake.
2. **A simulated market.** The perfect forecast is known, so we can see whether a scoring method recognises it.

## Results

**1. A linear model and a small LSTM, four test setups** (noise: average of 30 markets)

| Setup | Noise, linear | Noise, LSTM | SPY, linear | SPY, LSTM |
|---|---:|---:|---:|---:|
| Honest: forecast the next 22 days | -0.02 | -0.04 | 0.20 | 0.21 |
| Scale the data before splitting it | -0.02 | -0.04 | 0.20 | 0.21 |
| Decompose the series (EMD) before splitting it | 0.49 | 0.48 | 0.55 | 0.55 |
| Forecast tomorrow's 22-day rolling volatility | 0.91 | 0.90 | 0.98 | 0.97 |

All values are R² on unseen days. The true value on noise is 0.

- **The setup matters far more than the model.** Switching setups moves R² by up to 0.9. Switching from
  a linear model to an LSTM moves it by 0.02 at most.
- **The biggest problem is not a data leak.** Tomorrow's 22-day rolling volatility is 21 days
  that already happened plus one that has not. Both models pass a look-ahead test and still score
  about 0.9 on noise, in line with the (21/22)² = 0.91 that theory predicts.
- **Copying yesterday's number scores 0.98 on SPY**, slightly ahead of the LSTM, with no model at all.
- **Scaling too early, the most familiar warning, barely matters here.** It cannot affect least squares. It
  does change the LSTM's forecasts, but not its score to two decimals.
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

- The LSTM is small (16 units, last 5 values as input) and untuned, with one random seed. The near tie between
  models is not evidence that LSTMs cannot beat linear models.
- The decomposition row forecasts the size of the next day's move, because that is how those models are built.
  Its honest equivalent is 0.00 on noise and 0.05 on SPY.
- SPY is one asset and one test period, and the GARCH comparison has no significance test.
- Yahoo prices update daily, so SPY numbers will drift slightly.

## Related work

- Kapoor and Narayanan, [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048)
- Hewamalage et al., [Forecast Evaluation for Data Scientists](https://arxiv.org/abs/2203.10716)
- Albelali and Ahmed, [Hidden Leaks in Time Series Forecasting](https://arxiv.org/abs/2512.06932)
