import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from mmm import MMM, ChannelParams, adstock, hill, ridge_fit, transform, r2  # noqa: E402


def test_adstock_carries_over():
    np.testing.assert_allclose(adstock(np.array([100, 0, 0, 0]), 0.5), [100, 50, 25, 12.5])
    np.testing.assert_allclose(adstock(np.array([1, 1, 1]), 0.0), [1, 1, 1])


def test_hill_shape():
    x = np.array([0, 50, 100, 1e9])
    h = hill(x, alpha=2, gamma=50)
    assert h[0] == 0 and h[1] == pytest.approx(0.5) and h[3] == pytest.approx(1)
    assert np.all(np.diff(hill(np.linspace(0, 200, 50), 1.5, 60)) > 0)   # always rising


def test_ridge_respects_positive_constraint():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = -3 * X[:, 0] + 2 * X[:, 1] + rng.normal(0, 0.1, 200)
    fit = ridge_fit(X, y, ["media", "other"], positive={"media"}, lam=0.01)
    assert fit.coef[0] == pytest.approx(0, abs=1e-9)      # would be negative, clipped to 0
    free = ridge_fit(X, y, ["media", "other"], positive=set(), lam=0.01)
    assert free.coef[0] < -2.5


def synthetic(weeks=208, seed=1):
    """Two channels with known carry-over and saturation, plus trend and seasonality."""
    rng = np.random.default_rng(seed)
    dates = pd.Series(pd.date_range("2020-01-06", periods=weeks, freq="W-MON"))
    tv = np.where(rng.random(weeks) < 0.4, rng.uniform(20e3, 80e3, weeks), 0)
    search = rng.uniform(5e3, 15e3, weeks)
    true = {"tv": ChannelParams(0.6, 2.0, 0.5), "search": ChannelParams(0.1, 1.0, 0.6)}
    df = pd.DataFrame({"date": dates, "tv": tv, "search": search})
    contrib_tv = 300e3 * transform(tv, true["tv"])
    contrib_search = 150e3 * transform(search, true["search"])
    t = np.arange(weeks)
    base = 1e6 + 500 * t + 150e3 * np.sin(2 * np.pi * dates.dt.dayofyear / 365.25)
    y = base + contrib_tv + contrib_search + rng.normal(0, 15e3, weeks)
    return df, y, true, {"tv": contrib_tv.sum(), "search": contrib_search.sum()}


def test_recovers_known_contributions_with_true_settings():
    df, y, true, contrib = synthetic()
    m = MMM(media=["tv", "search"], slow={"tv"}, lam=0.1).fit(df, y, true)
    dec = m.decompose(df)
    for c in ("tv", "search"):
        assert dec[c].sum() == pytest.approx(contrib[c], rel=0.15)
    # decomposition adds back up to the model's prediction
    np.testing.assert_allclose(dec.sum(axis=1), m.predict(df), rtol=1e-9)
    assert r2(y, m.predict(df)) > 0.9


def test_search_finds_the_long_carry_over():
    df, y, true, _ = synthetic()
    m = MMM(media=["tv", "search"], slow={"tv"}, lam=0.1)
    trials = m.search(df, y, n_iter=300, holdout=26, seed=3)
    best = trials.iloc[0]["params"]
    assert abs(best["tv"].theta - 0.6) < 0.2
    assert best["tv"].theta > best["search"].theta


def test_optimiser_keeps_budget_and_improves():
    df, y, true, _ = synthetic()
    m = MMM(media=["tv", "search"], slow={"tv"}, lam=0.1).fit(df, y, true)
    opt = m.optimise(df, bounds=(0.5, 1.5))
    assert sum(opt["spend_after"].values()) == pytest.approx(sum(opt["spend_before"].values()), rel=1e-6)
    assert opt["media_revenue_after"] >= opt["media_revenue_before"] - 1e-6
    for mult in opt["multipliers"].values():
        assert 0.5 - 1e-6 <= mult <= 1.5 + 1e-6


def test_response_curve_rises_and_flattens():
    df, y, true, _ = synthetic()
    m = MMM(media=["tv", "search"], slow={"tv"}, lam=0.1).fit(df, y, true)
    r = m.response(df, "search", np.array([0, 1, 2, 3]))
    assert r[0] == pytest.approx(0)
    assert np.all(np.diff(r) > 0)
    assert (r[3] - r[2]) < (r[1] - r[0])   # diminishing returns
