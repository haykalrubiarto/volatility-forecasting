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
- **Scaling before splitting, the most familiar warning, barely matters here.** For the linear model that is
  guaranteed by the maths. The neural network is the real test, and its average score doesn't move to two decimals.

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

## Is it just the S&P 500, and is the fair score just luck?

The shortcut fools every asset tested. The fair score is a different story. The assets were chosen before looking at any
results, and all of them are shown.

| | Shortcut R² | Fair R² | Beats the past average? | Beats "same as last month"? |
|---|---:|---:|---:|---:|
| US stocks (SPY) | 0.98 | 0.20 | **yes**, p = 0.016 | no, p = 0.13 |
| Tech stocks (QQQ) | 0.98 | 0.18 | **yes**, p = 0.002 | no, p = 0.29 |
| Long US bonds (TLT) | 0.98 | 0.37 | **yes**, p < 0.001 | no, p = 0.75 |
| Gold (GLD) | 0.98 | 0.21 | **yes**, p = 0.020 | no, p = 0.07 |
| Oil (USO) | 0.98 | 0.23 | no, p = 0.06 | **yes**, p = 0.004 |
| Bitcoin | 0.96 | −0.74 | **yes**, p < 0.001 | no, p = 0.87 |

- **The fair scores look real, but modest.** The model beats always guessing the past average on five of six
  assets. It beats simply assuming next month will look like last month on only one.
- **Bitcoin's −0.74 is not a typo.** It became much calmer after the training years, so the model kept guessing too high.
  The past average did even worse.
- **The test accounts for overlap.** Neighbouring 22-day windows share most of their days, so 1,260 test days hold only
  about 57 separate windows. This is a one-sided Diebold-Mariano test with Newey-West errors, 5% level.
- **The test was tested too.** Against the past average it gives false alarms on about 3% of pure noise markets, and
  finds the skill in about three in four simulated markets that have it. With six assets, only the
  p-values below 0.008 survive a strict correction for multiple tests, so treat SPY and gold as suggestive.

## Can the score spot a perfect forecast?

In 200 simulated markets the true volatility is known, so a perfect forecast exists. Here it competes with simply
repeating yesterday's 22-day average.

| Scored by | Perfect forecast wins |
|---|---:|
| RMSE against the 22-day average | **0%** |
| QLIKE against the next day's return | **100%** |

Grading a one-day forecast against a 22-day average makes the perfect forecast lose every time. SPY shows the same
reversal: GARCH(1,1) loses on the first score (0.254 vs 0.068) and wins on the second (0.998 vs 1.066, p = 0.006). So a "neural
network beats GARCH" result built on the first score says little about either model.

## Run it

```bash
pip install yfinance arch matplotlib EMD-signal torch
python fake_skill.py           # every experiment, saves the chart (about 4 minutes)
python fake_skill.py --check   # self-test, no internet needed
```

[`fake_skill.py`](fake_skill.py) holds every experiment. [`index.html`](index.html) is the interactive page, which
fits the same linear model live in your browser.

## Limits

- The 11 projects are a small, hand-picked sample, not an estimate of how common these problems are. Four used a
  mostly known target, three scaled before splitting (one of them also among the four) and one decomposed before splitting.
- The LSTM is small (16 units, last 5 values as input) and untuned, so this doesn't show that LSTMs can't beat
  linear models.
- There is one test period per asset, and the assets move together, so six assets are not six independent tests.
- The neural network and GARCH were only run on SPY.
- Yahoo prices update daily, so the real-data numbers will drift slightly.

## Related work

- Kapoor and Narayanan, [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048)
- Hewamalage et al., [Forecast Evaluation for Data Scientists](https://arxiv.org/abs/2203.10716)
- Albelali and Ahmed, [Hidden Leaks in Time Series Forecasting](https://arxiv.org/abs/2512.06932)
