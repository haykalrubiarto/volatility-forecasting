# Fake skill in volatility forecasting

How much of a volatility model's score comes from the model, and how much from the way it was tested? This project
runs the same models through fair and flawed tests on random numbers, where any skill must be fake, and then on
real markets.

## Result

The same linear model scores R² 0.20 or 0.98 on the S&P 500 fund SPY, depending on the test. The test that gives 0.98
also gives 0.91 on random numbers, where there is nothing to predict.

[Try it in your browser](https://haykalrubiarto.github.io/volatility-forecasting/): drag the sheet and watch the score fall.

<a href="https://haykalrubiarto.github.io/volatility-forecasting/">
  <img src="demo.gif" width="100%" alt="The interactive page: a blue sheet slides off a red one, and the model's score falls from 0.91 to about zero.">
</a>

The flawed test asks for tomorrow's 22-day volatility. By then, 21 of the 22 days have already happened, so the model
only has to guess one. No future data leaks in, which means the usual look-ahead checks pass. On random returns,
theory puts the free score at about (21/22)² = 0.91.

![R² for five test setups, on random numbers and on SPY. Fair tests score near zero on noise; the 21-days-known test scores 0.91.](fake_skill.png)

| Test | Noise, linear | Noise, LSTM | SPY, linear | SPY, LSTM (range over 20 seeds) |
|---|---:|---:|---:|---:|
| Next day, fair | 0.00 | 0.00 | 0.05 | 0.03 (−0.01 to 0.07) |
| Next day, decomposed before splitting | 0.49 | 0.48 | 0.54 | 0.54 (0.50 to 0.56) |
| 22-day window, fair | −0.02 | −0.04 | 0.20 | 0.23 (0.13 to 0.27) |
| 22-day window, scaled before splitting | −0.02 | −0.04 | 0.20 | 0.23 (0.13 to 0.27) |
| 22-day window, 21 days already known | 0.91 | 0.90 | 0.98 | 0.97 (0.95 to 0.98) |

R² is measured on the last 30% of days, which the model never trained on. Noise columns average 30 random markets.

- The 0.98 needs no model. Repeating yesterday's number also scores 0.98.
- Splitting the series into fast and slow parts (EMD) before the train/test split is a real leak, because each past value
  is computed using future ones. It is worth 0.49 on noise.
- Scaling before the split barely matters here. For a linear model it cannot matter, and the LSTM's average score is the
  same to two decimals.

### Is the fair score more than luck?

The fair 22-day test on six assets, against two rivals that need no model:

| | Flawed R² | Fair R² | Beats the past average? | Beats "same as last month"? |
|---|---:|---:|---:|---:|
| US stocks (SPY) | 0.98 | 0.20 | yes, p = 0.026 | no, p = 0.13 |
| Tech stocks (QQQ) | 0.98 | 0.17 | yes, p = 0.005 | no, p = 0.26 |
| Long US bonds (TLT) | 0.98 | 0.36 | yes, p < 0.001 | no, p = 0.76 |
| Gold (GLD) | 0.98 | 0.22 | yes, p = 0.028 | yes, p = 0.042 |
| Oil (USO) | 0.98 | 0.20 | no, p = 0.074 | yes, p = 0.004 |
| Bitcoin | 0.95 | −1.08 | yes, p < 0.001 | no, p = 0.93 |

There is some skill, but it is modest. The model beats the past average on five of six assets, and beats simply
repeating last month on only two. After a strict correction for testing six assets (p < 0.008), three of
the five wins over the past average survive, and only oil survives against last month.

Bitcoin was much calmer in the test years than in the training years, so the model kept guessing too high. The past
average did even worse, which is how a score of −1.08 can still count as a win.

### Can the score recognise a perfect forecast?

In 200 simulated markets the true volatility is known, so the perfect forecast exists. It competes with repeating
yesterday's 22-day volatility.

| Scored by | Perfect forecast wins |
|---|---:|
| RMSE against the 22-day volatility | 0% |
| QLIKE against the next day's return | 100% |

QLIKE compares a variance forecast with the return that follows, and lower is better. SPY shows the same reversal: a
standard GARCH(1,1) model loses on RMSE (0.251 vs 0.067) and wins on QLIKE (0.972 vs 1.041, p = 0.005). A claim that a
neural network beats GARCH says little if it rests on the first score.

## How it works

Everything is in [`fake_skill.py`](fake_skill.py). Each forecast uses the last five values of the series. The models train on
the first 70% of days and are scored on the rest.

- Random numbers come first because the right answer is known: a fair test must score about zero. Real data can't show
  whether a high score is earned.
- The fair test predicts the next 22 days, with no overlap with days already seen. The cost is a small sample: SPY's
  1,254 test days hold only 57 separate windows.
- Training stops 22 days before the test period starts. This loses a few rows, but without the gap the last training
  answers would contain test days.
- The p-values come from a one-sided Diebold-Mariano test with Newey-West errors, so overlapping windows don't count as
  independent evidence. On 1,000 simulated markets each, it gives false alarms on 3.1% of noise and finds the skill in
  75.9% of markets that have it. The target was 5% false alarms, so it errs on the cautious side.
- A linear model is the main model because it is easy to check. The small LSTM is there to see whether a neural network is
  fooled in the same way, and it is.

[`index.html`](index.html) fits the same linear model live in the browser, with no libraries.

## Limitations

- There is one test period per asset, and the fair score can depend on where it ends. Across six end dates from August to
  December 2026, SPY stays near 0.2 but Bitcoin ranges from −1.12 to −0.74.
- The LSTM has 16 units and was never tuned. Tuning could raise its fair scores, so these results don't rank LSTMs against linear
  models.
- Models are fitted once and never updated. Refitting every month would probably help most where volatility shifted, as with
  Bitcoin.
- Volatility is measured from daily closing prices. A single day's move is a noisy measure of that day's volatility, which pushes
  the fair next-day scores down.
- All six assets are still trading and were picked with that knowledge. Funds and coins that collapsed are missing, and they
  would probably be harder to forecast.
- The assets move together, so six assets are fewer than six independent tests. The LSTM and GARCH only ran on SPY.

## Run it

Tested with Python 3.12.

```bash
pip install -r requirements.txt
python fake_skill.py   # every experiment, saves the chart (about 5 minutes)
pytest                 # tests, no internet needed (about 1 minute)
```

Prices come from Yahoo Finance, from January 2010 (September 2014 for Bitcoin) to November 2026. The dates are fixed, so
a rerun uses the same days. LSTM scores can differ slightly between machines.

## Related work

- Kapoor and Narayanan, [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048)
- Hewamalage et al., [Forecast Evaluation for Data Scientists](https://arxiv.org/abs/2203.10716)
- Albelali and Ahmed, [Hidden Leaks in Time Series Forecasting](https://arxiv.org/abs/2512.06932)

The code is under the [MIT license](LICENSE). The Schibsted Grotesk font has its [own license](fonts/OFL.txt).
