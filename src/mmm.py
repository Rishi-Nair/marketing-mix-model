"""
Marketing mix model (MMM) building blocks.

An MMM explains weekly revenue as

    revenue = base (trend + seasonality + outside factors)
              + sum over channels of  beta_c * saturation(adstock(spend_c))

* Adstock: an ad keeps working after the week it runs. Geometric adstock
  carries a share `theta` of last week's effect into this week.
* Saturation: the tenth thousand pounds buys less than the first. The Hill
  curve rises steeply, then flattens; `gamma` sets where it is half-way and
  `alpha` how sharply it bends.

No modelling library is used: the transforms, the constrained ridge regression,
the hyperparameter search and the budget optimiser are all written out here so
every step is visible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize


# ------------------------------------------------------------------ transforms

def adstock(x: np.ndarray, theta: float) -> np.ndarray:
    """Geometric adstock: out[t] = x[t] + theta * out[t-1]."""
    out = np.empty(len(x), dtype=float)
    carry = 0.0
    for t, v in enumerate(x):
        carry = v + theta * carry
        out[t] = carry
    return out


def hill(x: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
    """Hill saturation, 0 at 0 and approaching 1 as x grows; equals 0.5 at x = gamma."""
    x = np.maximum(np.asarray(x, dtype=float), 0)
    if gamma <= 0:
        return np.ones_like(x)
    xa = x ** alpha
    return xa / (xa + gamma ** alpha)


@dataclass
class ChannelParams:
    theta: float      # adstock carry-over, 0-1
    alpha: float      # Hill shape
    gamma_frac: float # half-saturation point as a share of the channel's peak adstocked spend


def transform(spend: np.ndarray, p: ChannelParams, ref_max: float | None = None) -> np.ndarray:
    a = adstock(spend, p.theta)
    peak = ref_max if ref_max is not None else a.max()
    return hill(a, p.alpha, p.gamma_frac * peak)


# ------------------------------------------------------------------ base features

def base_features(dates: pd.Series, extra: pd.DataFrame | None = None, n_fourier: int = 2) -> pd.DataFrame:
    """Trend, yearly seasonality (Fourier terms) and any outside factors."""
    d = pd.to_datetime(dates)
    feats = {"trend": ((d - d.iloc[0]).dt.days / 365.25).to_numpy()}  # years since the first week
    doy = d.dt.dayofyear.to_numpy()
    for k in range(1, n_fourier + 1):
        feats[f"sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        feats[f"cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    out = pd.DataFrame(feats, index=dates.index)
    if extra is not None:
        out = pd.concat([out, extra.reset_index(drop=True).set_index(dates.index)], axis=1)
    return out


# ------------------------------------------------------------------ regression

@dataclass
class Fit:
    coef: np.ndarray
    intercept: float
    columns: list[str]
    scale: np.ndarray
    center: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.intercept + ((X - self.center) / self.scale) @ self.coef


def ridge_fit(X: np.ndarray, y: np.ndarray, columns: list[str], positive: set[str],
              lam: float = 1.0) -> Fit:
    """Ridge regression with some coefficients forced to be >= 0 (media can't hurt sales).

    Columns are standardised; the ridge penalty is added as extra rows so a
    bounded least-squares solver can do the rest.
    """
    center = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0] = 1.0
    Z = (X - center) / scale
    yc = y - y.mean()
    k = Z.shape[1]
    A = np.vstack([Z, np.sqrt(lam) * np.eye(k)])
    b = np.concatenate([yc, np.zeros(k)])
    lower = np.array([0.0 if c in positive else -np.inf for c in columns])
    res = lsq_linear(A, b, bounds=(lower, np.full(k, np.inf)), method="bvls")
    return Fit(res.x, float(y.mean()), list(columns), scale, center)


def nrmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yhat) ** 2)) / (y.max() - y.min()))


def mape(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs((y - yhat) / y)) * 100)


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))


# ------------------------------------------------------------------ the model

THETA_RANGE = {"slow": (0.1, 0.8), "fast": (0.0, 0.4)}
ALPHA_RANGE = (0.5, 3.0)
GAMMA_RANGE = (0.3, 1.0)


@dataclass
class MMM:
    media: list[str]                    # spend columns
    organic: list[str] = field(default_factory=list)   # unpaid activity, also adstocked
    context: list[str] = field(default_factory=list)   # outside factors, used as they are
    slow: set[str] = field(default_factory=set)        # channels with long carry-over (TV, outdoor, print)
    lam: float = 1.0
    params: dict[str, ChannelParams] = field(default_factory=dict)
    fit_: Fit | None = None
    ref_max: dict[str, float] = field(default_factory=dict)

    def _design(self, df: pd.DataFrame, params: dict[str, ChannelParams]) -> tuple[np.ndarray, list[str]]:
        cols, mats = [], []
        for c in self.media + self.organic:
            ref = self.ref_max.get(c)
            mats.append(transform(df[c].to_numpy(float), params[c], ref))
            cols.append(c)
        base = base_features(df["date"], df[self.context] if self.context else None)
        for c in base.columns:
            mats.append(base[c].to_numpy(float))
            cols.append(c)
        return np.column_stack(mats), cols

    def _set_refs(self, df: pd.DataFrame, params: dict[str, ChannelParams]) -> None:
        self.ref_max = {c: adstock(df[c].to_numpy(float), params[c].theta).max()
                        for c in self.media + self.organic}

    def fit_params(self, df: pd.DataFrame, y: np.ndarray, params: dict[str, ChannelParams]) -> Fit:
        self._set_refs(df, params)
        X, cols = self._design(df, params)
        return ridge_fit(X, y, cols, positive=set(self.media + self.organic), lam=self.lam)

    def search(self, df: pd.DataFrame, y: np.ndarray, n_iter: int = 2000, holdout: int = 26,
               seed: int = 0) -> pd.DataFrame:
        """Random search over adstock and saturation settings, scored on the last `holdout` weeks."""
        rng = np.random.default_rng(seed)
        train, test = df.iloc[:-holdout], df.iloc[-holdout:]
        ytr, yte = y[:-holdout], y[-holdout:]
        trials = []
        for i in range(n_iter):
            params = {}
            for c in self.media + self.organic:
                lo, hi = THETA_RANGE["slow" if c in self.slow else "fast"]
                params[c] = ChannelParams(rng.uniform(lo, hi), rng.uniform(*ALPHA_RANGE), rng.uniform(*GAMMA_RANGE))
            fit = self.fit_params(train, ytr, params)
            # Score on unseen weeks. The design is built on the whole series so that
            # adstock carries over from training weeks into the test weeks.
            Xte, _ = self._design(df, params)
            pred = fit.predict(Xte)[-holdout:]
            Xtr, _ = self._design(train, params)
            trials.append({"trial": i, "params": params,
                           "nrmse_train": nrmse(ytr, fit.predict(Xtr)),
                           "nrmse_test": nrmse(yte, pred)})
        out = pd.DataFrame(trials)
        out["score"] = out["nrmse_train"] + out["nrmse_test"]
        return out.sort_values("score").reset_index(drop=True)

    def fit(self, df: pd.DataFrame, y: np.ndarray, params: dict[str, ChannelParams]) -> "MMM":
        self.params = params
        self.fit_ = self.fit_params(df, y, params)
        return self

    # ---- outputs

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X, _ = self._design(df, self.params)
        return self.fit_.predict(X)

    def decompose(self, df: pd.DataFrame) -> pd.DataFrame:
        """Weekly revenue split into the base and each channel's contribution."""
        X, cols = self._design(df, self.params)
        f = self.fit_
        parts = (X - f.center) / f.scale * f.coef  # centred contributions
        out = pd.DataFrame(index=df.index)
        drivers = self.media + self.organic
        # A channel's contribution is measured from zero activity, not from its average.
        for j, c in enumerate(cols):
            if c in drivers:
                out[c] = X[:, j] / f.scale[j] * f.coef[j]
        base = f.intercept + parts.sum(axis=1) - out.sum(axis=1)
        out.insert(0, "base", base)
        return out

    def response(self, df: pd.DataFrame, channel: str, multipliers: np.ndarray) -> np.ndarray:
        """Total contribution of a channel over the period if its spend were multiplied."""
        j = (self.media + self.organic).index(channel)
        f = self.fit_
        x = df[channel].to_numpy(float)
        out = []
        for m in multipliers:
            t = transform(x * m, self.params[channel], self.ref_max[channel])
            out.append(float((t / f.scale[j] * f.coef[j]).sum()))
        return np.array(out)

    def optimise(self, df: pd.DataFrame, bounds: tuple[float, float] = (0.5, 1.5)) -> dict:
        """Re-split the same total media budget to maximise modelled revenue.

        Each channel keeps its weekly pattern and is scaled by a multiplier
        within `bounds` of today's spend.
        """
        spend = np.array([df[c].sum() for c in self.media])
        total = spend.sum()

        def contribution(mults):
            return sum(self.response(df, c, np.array([m]))[0] for c, m in zip(self.media, mults))

        x0 = np.ones(len(self.media))
        before = contribution(x0)
        # Work in units of today's media revenue and budget so the solver sees numbers near 1.
        w = spend / total
        cons = [{"type": "eq", "fun": lambda m: (m * w).sum() - 1.0}]
        res = minimize(lambda m: -contribution(m) / before, x0, method="SLSQP",
                       bounds=[bounds] * len(self.media), constraints=cons,
                       options={"maxiter": 300, "ftol": 1e-10, "eps": 1e-4})
        after = contribution(res.x)
        return {
            "multipliers": dict(zip(self.media, res.x)),
            "spend_before": dict(zip(self.media, spend)),
            "spend_after": dict(zip(self.media, spend * res.x)),
            "media_revenue_before": before,
            "media_revenue_after": after,
        }
