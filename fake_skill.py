"""How much volatility forecasting "skill" can the evaluation setup invent?

Experiment 1: a linear model and a small LSTM, five ways of setting up the test. Run
on pure noise, where there is nothing to forecast and any skill is fake, then on SPY.

Experiment 2: a simulated market where the perfect forecast is known. Does the
usual scoring recognise it, or does it prefer yesterday's rolling average?

Experiment 3: six real assets. Does the shortcut fool all of them, and is the fair
score more than luck?

pip install yfinance arch matplotlib EMD-signal torch
python fake_skill.py           run every experiment and save fake_skill.png
python fake_skill.py --check   self-test (no internet)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from scipy.stats import norm
from torch import nn

WINDOW = 22  # trading days in a month
LAGS = 5
SETUPS = {
    "Next day: fair test": "honest_day",
    "Next day: decomposed before splitting": "decompose",
    "22-day window: fair test": "honest",
    "22-day window: scaled before splitting": "scale",
    "22-day window: 21 days already known": "overlap",
}
MODELS = ["linear", "lstm"]
# Chosen before looking at any results. All six are reported.
ASSETS = {"SPY": "US stocks", "QQQ": "Tech stocks", "TLT": "Long US bonds", "GLD": "Gold", "USO": "Oil", "BTC-USD": "Bitcoin"}


def load_returns(ticker):
    import yfinance as yf

    for wait in (2, 10, 0):  # Yahoo sometimes returns nothing on the first try
        close = yf.download(ticker, start="2010-01-01", auto_adjust=True, progress=False)["Close"].squeeze()
        if len(close) >= 1000:
            break
        time.sleep(wait)
    else:
        sys.exit(f"Not enough price data for {ticker!r}. Check the ticker and your connection.")
    # Percent, not decimals: GARCH fitting is unstable on tiny numbers.
    return 100 * np.log(close).diff().dropna()


def rolling_vol(returns):
    return np.sqrt((returns**2).rolling(WINDOW).mean())


def fit_predict(series, target, horizon, model="linear", scale_on_all=False):
    """Train on the first 70% of days, predict the rest from the last few values.

    Returns (actual, predicted) for the test days. Row t may use data up to day t only,
    unless scale_on_all lets the scaling see the test period too.
    """
    split = int(len(series) * 0.7)
    seen = series if scale_on_all else series.iloc[:split]
    low, size = seen.min(), seen.max() - seen.min()
    X = pd.concat([(series.shift(k) - low) / size for k in reversed(range(LAGS))], axis=1)
    y = (target - low) / size
    ok = X.notna().all(axis=1) & y.notna()
    # Stop training `horizon` days early so no training answer reaches into the test period.
    train = ok & (np.arange(len(series)) < split - horizon)
    test = ok & (np.arange(len(series)) >= split)
    fit = {"linear": linear, "lstm": lstm}[model]
    predicted = fit(X[train].to_numpy(), y[train].to_numpy(), X[test].to_numpy())
    return target[test], pd.Series(predicted * size + low, index=X.index[test])


def linear(X, y, X_test):
    beta = np.linalg.lstsq(np.c_[np.ones(len(X)), X], y, rcond=None)[0]
    return np.c_[np.ones(len(X_test)), X_test] @ beta


def lstm(X, y, X_test, hidden=16, epochs=20, batch=64):
    torch.set_num_threads(1)  # faster than many threads on a network this small
    X, y, X_test = (torch.tensor(a, dtype=torch.float32) for a in (X[..., None], y, X_test[..., None]))
    net, head = nn.LSTM(1, hidden, batch_first=True), nn.Linear(hidden, 1)

    def forward(x):
        return head(net(x)[0][:, -1])[:, 0]

    # shortcut: fixed settings, never tuned; tune on a validation period to compare models fairly
    optimizer = torch.optim.Adam([*net.parameters(), *head.parameters()], lr=0.005)
    for _ in range(epochs):
        for rows in torch.randperm(len(X)).split(batch):
            optimizer.zero_grad()
            nn.functional.mse_loss(forward(X[rows]), y[rows]).backward()
            optimizer.step()
    with torch.no_grad():
        return forward(X_test).double().numpy()


def decompose(series):
    """Split a series into slow-to-fast parts that sum back to it, using ALL of it at once.

    Plain EMD, the simplest member of the family that includes CEEMDAN.
    """
    from PyEMD import EMD

    for part in EMD().emd(series.to_numpy()):
        yield pd.Series(part, index=series.index)


def run_setup(returns, setup, model="linear", seed=0):
    torch.manual_seed(seed)
    vol, size = rolling_vol(returns), returns.abs()
    if setup == "honest_day":
        return fit_predict(size, size.shift(-1), 1, model)
    if setup == "honest":
        return fit_predict(vol, vol.shift(-WINDOW), WINDOW, model)
    if setup == "scale":
        return fit_predict(vol, vol.shift(-WINDOW), WINDOW, model, scale_on_all=True)
    if setup == "overlap":
        return fit_predict(vol, vol.shift(-1), 1, model)
    if setup == "decompose":
        predicted = sum(fit_predict(p, p.shift(-1), 1, model)[1] for p in decompose(size))
        return size.shift(-1)[predicted.index], predicted
    raise ValueError(setup)


def r2(actual, predicted):
    return 1 - ((actual - predicted) ** 2).sum() / ((actual - actual.mean()) ** 2).sum()


def noise(seed, n=4000):
    return pd.Series(np.random.default_rng(seed).normal(size=n))


def simulate_garch(seed, n=4000, omega=0.02, alpha=0.10, beta=0.88):
    """Returns plus the true variance of each day, which is fixed the evening before."""
    shocks = np.random.default_rng(seed).normal(size=n)
    r, var = np.zeros(n), np.ones(n)
    for t in range(n):
        if t:
            var[t] = omega + alpha * r[t - 1] ** 2 + beta * var[t - 1]
        r[t] = shocks[t] * np.sqrt(var[t])
    return pd.Series(r), pd.Series(var)


def qlike(returns, var):
    """Each day's error for a variance forecast; lower is better."""
    return np.log(var) + returns**2 / var


def compare(returns, model_var):
    """Model variance vs yesterday's rolling volatility, scored two ways (lower is better)."""
    truth = rolling_vol(returns)
    copy = truth.shift(1)
    days = copy.notna() & model_var.notna()
    r, v = returns[days], model_var[days]

    def rmse(vol):
        return np.sqrt(((truth[days] - vol) ** 2).mean())

    return pd.DataFrame({
        "RMSE vs rolling volatility": [rmse(np.sqrt(v)), rmse(copy[days])],
        "QLIKE vs next day's return": [qlike(r, v).mean(), qlike(r, copy[days] ** 2).mean()],
    }, index=["model", "copy yesterday"])


def p_value(rival_loss, model_loss):
    """Chance of a lead this large if the model were no better than its rival (Diebold-Mariano).

    Neighbouring 22-day windows share most of their days, so 1,260 test days hold only about
    57 separate windows. The Newey-West correction stops them counting as 1,260.
    """
    lead = np.asarray(rival_loss) - np.asarray(model_loss)
    fit = sm.OLS(lead, np.ones(len(lead))).fit(cov_type="HAC", cov_kwds={"maxlags": 2 * WINDOW, "use_correction": False})
    return norm.sf(fit.tvalues[0])


def is_it_luck(returns):
    """The fair 22-day test against two rivals that need no model, next to the shortcut test."""
    vol = rolling_vol(returns)
    actual, predicted = run_setup(returns, "honest")
    past_average = vol.iloc[: int(len(vol) * 0.7)].mean()
    last_month = vol[actual.index]
    loss = (actual - predicted) ** 2
    known, shortcut = run_setup(returns, "overlap")
    return {
        "shortcut R²": r2(known, shortcut),
        "fair R²": r2(actual, predicted),
        "last month again R²": r2(actual, last_month),
        "p, beats past average": p_value((actual - past_average) ** 2, loss),
        "p, beats last month again": p_value((actual - last_month) ** 2, loss),
    }


def garch_forecast(returns):
    from arch import arch_model

    split = int(len(returns) * 0.7)
    # shortcut: fitted once on the first 70%, refit monthly if used for real forecasts
    fit = arch_model(returns, mean="Zero", vol="GARCH", p=1, q=1).fit(last_obs=split, disp="off")
    var = fit.forecast(horizon=1, start=split - 1, reindex=False).variance["h.1"]
    return var.reindex(returns.index).shift(1)


def plot(noise_r2, spy_r2, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    # Same colours and font as the web page.
    paper, ink, fair, flawed = "#f1f3f8", "#1c1238", "#f15743", "#2e1b3a"
    fonts = Path(__file__).parent / "fonts"

    def font(size, weight="medium"):
        return FontProperties(fname=fonts / f"schibsted-grotesk-{weight}.ttf", size=size)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4), sharey=True, sharex=True, facecolor=paper)
    fig.subplots_adjust(left=0.265, right=0.975, top=0.79, bottom=0.12, wspace=0.08)
    rows = [0, 1, 2.75, 3.75, 4.75]  # a gap between the next-day and 22-day tests
    for ax, scores, title in [(axes[0], noise_r2, "On random numbers"), (axes[1], spy_r2, "On the S&P 500 (SPY)")]:
        for y, (name, linear_r2, lstm_r2) in zip(rows, scores[MODELS].itertuples()):
            ax.barh(y, linear_r2, height=0.94, color=fair if name.endswith("fair test") else flawed)
            ax.plot(lstm_r2, y, "o", ms=10, mfc="white", mec=ink, mew=2, clip_on=False)
            ax.text(max(linear_r2, lstm_r2, 0) + 0.05, y, f"{round(linear_r2, 2) + 0:.2f}".replace("-", "\u2212"),  # + 0 turns -0.00 into 0.00
                    va="center", color=ink, fontproperties=font(19))
        ax.axvline(0, color=ink, lw=1.5)
        ax.set_title(title, loc="left", x=0.045, pad=6, color=ink, fontproperties=font(15, "bold"))
        ax.set_facecolor(paper)
        ax.spines[:].set_visible(False)
        ax.set(xticks=[], yticks=[], xlim=(-0.06, 1.2), ylim=(5.25, -0.6))
    for y, name in zip(rows, SETUPS):
        group, label = name.split(": ")
        if label == "fair test":
            fig.text(0.025, axes[0].transData.transform((0, y - 0.7))[1] / fig.bbox.height, group,
                     va="baseline", color=ink, fontproperties=font(15, "bold"))
        fig.text(0.025, axes[0].transData.transform((0, y))[1] / fig.bbox.height, label.capitalize(),
                 va="center", color=ink, fontproperties=font(13.5))
    fig.text(0.025, 0.905, "Same model, same data. Only the test changed.", color=ink, fontproperties=font(27, "bold"))
    fig.text(0.975, 0.045, "R² on unseen days, where 1 is perfect", ha="right", color=ink, fontproperties=font(12.5))
    fig.legend(handles=[Patch(color=fair, label="Linear model, fair test"), Patch(color=flawed, label="Linear model, flawed test"),
                        Line2D([], [], ls="", marker="o", ms=9, mfc="white", mec=ink, mew=2, label="Neural network (LSTM)")],
               loc="lower left", bbox_to_anchor=(0.016, 0.018), ncols=3, frameon=False, prop=font(12.5), labelcolor=ink,
               handlelength=1.1, handleheight=1.1, columnspacing=1.6)
    fig.savefig(path, dpi=150, facecolor=paper)


def score_setups(returns, seed):
    """R² for every setup (rows) and model (columns)."""
    return pd.DataFrame({m: {name: r2(*run_setup(returns, s, m, seed)) for name, s in SETUPS.items()} for m in MODELS})


def main(noise_runs=30, runs=200, spy_seeds=5):
    # Download everything first, so a failed download stops the run before the slow part.
    assets = {name: load_returns(ticker) for ticker, name in ASSETS.items()}
    spy = assets["US stocks"]
    noise_by_setup = pd.concat({s: score_setups(noise(s), s) for s in range(noise_runs)}).groupby(level=1, sort=False)
    spy_by_setup = pd.concat({s: score_setups(spy, s) for s in range(spy_seeds)}).groupby(level=1, sort=False)
    noise_r2, spy_r2 = noise_by_setup.mean(), spy_by_setup.mean()
    print(f"\n1. Out-of-sample R², mean of {noise_runs} noise markets, and SPY averaged over {spy_seeds} LSTM seeds")
    print(pd.concat({"noise": noise_r2, "noise 5%": noise_by_setup.quantile(0.05),
                     "noise 95%": noise_by_setup.quantile(0.95)}, axis=1).round(3).to_string())
    print(pd.concat({"SPY": spy_r2, "SPY min": spy_by_setup.min(), "SPY max": spy_by_setup.max()},
                    axis=1).round(3).to_string())

    vol = rolling_vol(spy)
    actual, _ = run_setup(spy, "overlap")
    print(f"\nSPY overlap setup, copying yesterday's number with no model: R² {r2(actual, vol[actual.index]):.3f}")

    wins = pd.DataFrame([compare(*simulate_garch(s)).idxmin() for s in range(runs)]).eq("model").mean()
    print(f"\n2. How often each score picks the PERFECT forecast over copying yesterday, {runs} simulated markets")
    print(wins.map("{:.0%}".format).to_string())
    garch = garch_forecast(spy)
    print(f"\nSame comparison on SPY, model = GARCH(1,1), lower is better\n{compare(spy, garch).round(4).to_string()}")
    loss = pd.DataFrame({"copy": qlike(spy, vol.shift(1) ** 2), "garch": qlike(spy, garch)}).dropna()
    print(f"GARCH's QLIKE lead on SPY: p = {p_value(loss['copy'], loss['garch']):.4f}")

    luck = pd.DataFrame({name: is_it_luck(returns) for name, returns in assets.items()}).T
    print(f"\n3. Six assets, linear model, 22-day window\n{luck.round(4).to_string()}")

    plot(noise_r2, spy_r2, Path(__file__).with_name("fake_skill.png"))
    print("\nSaved fake_skill.png")


def check():
    scores = pd.DataFrame([{s: r2(*run_setup(noise(i), s)) for s in SETUPS.values()} for i in range(20)]).mean()
    print(scores.round(3).to_string())
    assert scores["honest"] < 0.02 and scores["honest_day"] < 0.02, "found skill in pure noise"
    # Two 22-day windows sharing 21 days have correlation 21/22 when returns are independent.
    assert abs(scores["overlap"] - (21 / 22) ** 2) < 0.03
    assert abs(scores["scale"] - scores["honest"]) < 1e-9
    assert scores["decompose"] > 0.3

    net = {s: r2(*run_setup(noise(0), s, "lstm")) for s in ("honest", "overlap")}
    assert net["honest"] < 0.02 and net["overlap"] > 0.85, net

    # Rewrite the future and see whether the first test-day forecast moves. Only true leaks should.
    r = noise(0)
    changed = r.copy()
    changed.iloc[int(len(r) * 0.7) + 1:] *= 3
    for model in MODELS:
        moved = {s: bool(abs(run_setup(r, s, model)[1].iloc[0] - run_setup(changed, s, model)[1].iloc[0]) > 1e-9)
                 for s in SETUPS.values()}
        print(f"{model} forecast moves when the future changes:", moved)
        assert not moved["honest"] and not moved["honest_day"] and moved["decompose"]
        assert not moved["overlap"], "overlap is a badly chosen question, not a leak"

    assert np.allclose(sum(decompose(r)), r), "parts must add back up to the series"

    for seed in range(5):
        winners = compare(*simulate_garch(seed)).idxmin().tolist()
        assert winners == ["copy yesterday", "model"], "only QLIKE should recognise the perfect forecast"
    r, _ = simulate_garch(0)
    changed = r.copy()
    changed.iloc[-1] = 50
    pd.testing.assert_series_equal(garch_forecast(r), garch_forecast(changed))

    # The significance test must stay quiet on noise and speak up when the skill is real.
    on_noise = pd.DataFrame([is_it_luck(noise(s)) for s in range(200)])
    false_alarms = (on_noise["p, beats past average"] < 0.05).mean()
    found = np.mean([is_it_luck(simulate_garch(s)[0])["p, beats past average"] < 0.05 for s in range(200)])
    print(f"significance test: {false_alarms:.0%} false alarms on noise, finds real skill in {found:.0%} of GARCH markets")
    assert false_alarms < 0.08 and found > 0.5
    # On noise last month says nothing about next month, so repeating it must lose to the model.
    assert (on_noise["p, beats last month again"] < 0.05).mean() > 0.9
    print("self-check passed")


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
