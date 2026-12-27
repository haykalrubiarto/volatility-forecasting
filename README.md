<a href="https://haykalrubiarto.github.io/volatility-forecasting/">
  <img src="demo.gif" width="100%" alt="The interactive page: a blue sheet slides off a red one, and the model's score falls from 0.91 to about zero.">
</a>

# Fake skill

This volatility model scores **R² = 0.91 on random numbers**, where there is nothing to predict.
The model isn't good. The test is broken, in a way that turned up in 4 of 11 public forecasting projects reviewed for this.

**[Try it in your browser →](https://haykalrubiarto.github.io/volatility-forecasting/)**

## The trick

A common way to forecast volatility is to predict tomorrow's 22-day average. But 21 of those 22 days have
already happened, so the model only has to guess one. It's like guessing someone's average over 22 tests after
seeing 21 of the grades.

No future data leaks in, so the usual look-ahead checks pass. Theory says the overlap alone is worth
(21/22)² = 0.91, and both models score about that on noise.

## Results

![R² for five test setups, on random numbers and on SPY. Fair tests score near zero on noise; the 21-days-known test scores 0.91.](fake_skill.png)

- **The test matters far more than the model.** On real S&P 500 data (SPY), the same linear model scores 0.20 or 0.98
  depending on how it is tested. A small neural network lands within 0.08 of it every time.
- **0.98 takes no model at all.** Repeating yesterday's number scores 0.98 too.
- **Decomposing the series before splitting is a real leak.** Each past value is computed using future ones, which
  is worth about 0.49 on noise.
- **Scaling before splitting, the most familiar warning, barely matters here.** The average score doesn't move to
  two decimals.

<details>
<summary><b>All the numbers</b></summary>
<br>

| Test | Noise, linear | Noise, LSTM | SPY, linear | SPY, LSTM (range over 5 seeds) |
|---|---:|---:|---:|---:|
| Next day, fair | 0.00 | 0.00 | 0.05 | 0.03 (−0.03 to 0.07) |
| Next day, decomposed (EMD) before splitting | 0.49 | 0.48 | 0.55 | 0.54 (0.52 to 0.56) |
| 22-day window, fair | −0.02 | −0.04 | 0.20 | 0.19 (0.15 to 0.23) |
| 22-day window, scaled before splitting | −0.02 | −0.04 | 0.20 | 0.19 (0.15 to 0.23) |
| 22-day window, 21 days already known | 0.91 | 0.90 | 0.98 | 0.97 (0.96 to 0.98) |

All values are R² on unseen days. Noise columns average 30 random markets. Compare each flawed test with the
fair one for the same target.

</details>

## Can the score spot a perfect forecast?

In 200 simulated markets the true volatility is known, so a perfect forecast exists. Here it competes with simply
repeating yesterday's 22-day average.

| Scored by | Perfect forecast wins |
|---|---:|
| RMSE against the 22-day average | **0%** |
| QLIKE against the next day's return | **100%** |

Grading a one-day forecast against a 22-day average makes the perfect forecast lose every time. SPY shows the same
reversal: GARCH(1,1) loses on the first score (0.254 vs 0.068) and wins on the second (0.999 vs 1.066). So a "neural
network beats GARCH" result built on the first score says little about either model.

## Run it

```bash
pip install yfinance arch matplotlib EMD-signal torch
python fake_skill.py           # both experiments, saves the chart (about 3 minutes)
python fake_skill.py --check   # self-test, no internet needed
```

[`fake_skill.py`](fake_skill.py) holds both experiments. [`index.html`](index.html) is the interactive page, which
fits the same linear model live in your browser.

## Limits

- The 11 projects are a small, hand-picked sample, not an estimate of how common these problems are. Four used a
  mostly known target, two scaled before splitting and one decomposed before splitting.
- The LSTM is small (16 units, last 5 values as input) and untuned, so this doesn't show that LSTMs can't beat
  linear models.
- SPY is one asset and one test period, and the GARCH comparison has no significance test.
- Yahoo prices update daily, so SPY numbers will drift slightly.

## Related work

- Kapoor and Narayanan, [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048)
- Hewamalage et al., [Forecast Evaluation for Data Scientists](https://arxiv.org/abs/2203.10716)
- Albelali and Ahmed, [Hidden Leaks in Time Series Forecasting](https://arxiv.org/abs/2512.06932)
