"""Run with `pytest`. No internet needed."""
import numpy as np
import pandas as pd
import pytest

from fake_skill import (MODELS, SETUPS, WINDOW, compare, decompose, garch_forecast, how_reliable, is_it_luck, noise,
                        p_value, r2, rolling_vol, run_setup, simulate_garch)


def test_rolling_vol_by_hand():
    returns = pd.Series([3.0, -4.0] * WINDOW)
    vol = rolling_vol(returns)
    assert vol.iloc[: WINDOW - 1].isna().all()
    assert np.allclose(vol.iloc[WINDOW - 1:], np.sqrt((9 + 16) / 2))


def test_r2_by_hand():
    actual = pd.Series([1.0, 2.0, 3.0])
    assert r2(actual, actual) == 1
    assert r2(actual, pd.Series([2.0, 2.0, 2.0])) == 0
    assert r2(actual, pd.Series([1.0, 2.0, 5.0])) == -1  # 1 - 4/2


def test_p_value_is_one_sided():
    better, worse = noise(0), noise(1) + 1
    assert p_value(worse, better) < 0.001
    assert p_value(better, worse) == pytest.approx(1 - p_value(worse, better))


def test_linear_scores_on_noise():
    scores = pd.DataFrame([{s: r2(*run_setup(noise(i), s)) for s in SETUPS.values()} for i in range(20)]).mean()
    assert scores["honest"] < 0.02 and scores["honest_day"] < 0.02, "found skill in pure noise"
    # Two 22-day windows sharing 21 days have correlation 21/22 when returns are independent.
    assert abs(scores["overlap"] - (21 / 22) ** 2) < 0.03
    assert abs(scores["scale"] - scores["honest"]) < 1e-9
    assert scores["decompose"] > 0.3


def test_lstm_scores_on_noise():
    assert r2(*run_setup(noise(0), "honest", "lstm")) < 0.02
    assert r2(*run_setup(noise(0), "overlap", "lstm")) > 0.85


@pytest.mark.parametrize("model", MODELS)
def test_only_true_leaks_react_to_the_future(model):
    """Rewrite the future and see whether the first test-day forecast moves."""
    r = noise(0)
    changed = r.copy()
    changed.iloc[int(len(r) * 0.7) + 1:] *= 3
    moved = {s: abs(run_setup(r, s, model)[1].iloc[0] - run_setup(changed, s, model)[1].iloc[0]) > 1e-9
             for s in SETUPS.values()}
    assert not moved["honest"] and not moved["honest_day"] and moved["decompose"]
    assert not moved["overlap"], "overlap is a badly chosen question, not a leak"


def test_decomposed_parts_add_back_up():
    r = noise(0)
    assert np.allclose(sum(decompose(r)), r)


@pytest.mark.parametrize("seed", range(5))
def test_only_qlike_recognises_the_perfect_forecast(seed):
    assert compare(*simulate_garch(seed)).idxmin().tolist() == ["copy yesterday", "model"]


def test_garch_forecast_ignores_the_day_it_predicts():
    r, _ = simulate_garch(0)
    changed = r.copy()
    changed.iloc[-1] = 50
    pd.testing.assert_series_equal(garch_forecast(r), garch_forecast(changed))


def test_significance_test_is_quiet_on_noise_and_finds_real_skill():
    false_alarms, found = how_reliable(200)
    assert false_alarms < 0.08 and found > 0.5


def test_model_beats_last_month_on_noise():
    # On noise last month says nothing about next month, so repeating it must lose to the model.
    assert np.mean([is_it_luck(noise(s))["p, beats last month again"] < 0.05 for s in range(50)]) > 0.9
