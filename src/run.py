"""
Fit a marketing mix model to 4 years of weekly revenue and media spend, then
answer: what did each channel really drive, what was its return, and how should
the same budget be split next time?

Run:  python src/run.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mmm import MMM, mape, nrmse, r2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "dt_simulated_weekly.csv"
OUT = ROOT / "outputs"
RDATA_URL = "https://raw.githubusercontent.com/facebookexperimental/Robyn/main/R/data/dt_simulated_weekly.RData"

MEDIA = {"tv_S": "TV", "ooh_S": "Outdoor", "print_S": "Print", "search_S": "Search", "facebook_S": "Facebook"}
ORGANIC = {"newsletter": "Newsletter"}
SLOW = {"tv_S", "ooh_S", "print_S"}
HOLDOUT = 26
N_ITER = 3000

INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
# Categorical slots in fixed order (validated default palette), base in neutral grey.
COLOURS = {"base": "#c9c9c4", "tv_S": "#257de0", "ooh_S": "#f47230", "print_S": "#00b894",
           "search_S": "#f2a600", "facebook_S": "#ee7fac", "newsletter": "#6a4ce2"}


def load() -> pd.DataFrame:
    if not DATA.exists():
        import pyreadr  # only needed for the first download
        DATA.parent.mkdir(exist_ok=True)
        tmp = DATA.with_suffix(".RData")
        urllib.request.urlretrieve(RDATA_URL, tmp)
        pyreadr.read_r(tmp)["dt_simulated_weekly"].to_csv(DATA, index=False)
        tmp.unlink()
    df = pd.read_csv(DATA, parse_dates=["DATE"]).rename(columns={"DATE": "date"})
    df["events"] = (df["events"] != "na").astype(float)
    df["competitor_sales"] = df["competitor_sales_B"] / 1e6
    return df


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def money(v):
    return f"£{v/1e6:.1f}m" if abs(v) >= 1e6 else f"£{v/1e3:.0f}k"


def chart_fit(df, y, pred, path):
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=150)
    ax.axvspan(df["date"].iloc[-HOLDOUT], df["date"].iloc[-1], color="#f2f2f2", zorder=0)
    ax.text(df["date"].iloc[-HOLDOUT], y.max() / 1e6 * 1.02, "  held-out weeks", color=MUTED, fontsize=9, va="bottom")
    ax.plot(df["date"], y / 1e6, color=INK, lw=1.6, label="Actual revenue")
    ax.plot(df["date"], pred / 1e6, color="#257de0", lw=1.6, label="Model")
    ax.set_ylabel("Weekly revenue (£m)", color=MUTED)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    ax.set_title("The model tracks weekly revenue, including 26 weeks it never saw", loc="left", color=INK, fontsize=11)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_decomp(df, dec, path):
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    order = ["base"] + list(MEDIA) + list(ORGANIC)
    ax.stackplot(df["date"], *[dec[c].clip(lower=0) / 1e6 for c in order],
                 colors=[COLOURS[c] for c in order], edgecolor="white", linewidth=0.3,
                 labels=["Base (no marketing)"] + list(MEDIA.values()) + list(ORGANIC.values()))
    ax.set_ylabel("Weekly revenue (£m)", color=MUTED)
    ax.legend(frameon=False, loc="upper left", ncol=4, fontsize=8.5)
    ax.set_title("Where weekly revenue came from", loc="left", color=INK, fontsize=11)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_share(summary, path):
    s = summary.sort_values("spend_share")
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
    y = np.arange(len(s))
    h = 0.38
    ax.barh(y + h / 2 + 0.02, s["spend_share"], height=h, color="#c9c9c4", label="Share of media spend")
    ax.barh(y - h / 2 - 0.02, s["effect_share"], height=h, color="#257de0", label="Share of revenue driven by media")
    for yi, (a, b) in enumerate(zip(s["spend_share"], s["effect_share"])):
        ax.text(a + 0.6, yi + h / 2 + 0.02, f"{a:.0f}%", va="center", fontsize=8.5, color=INK)
        ax.text(b + 0.6, yi - h / 2 - 0.02, f"{b:.0f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, s["channel"], color=INK)
    ax.set_xlim(0, max(s["spend_share"].max(), s["effect_share"].max()) + 8)
    ax.set_xticks([])
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Spend share vs the share of media-driven revenue each channel delivered", loc="left", color=INK, fontsize=11)
    _clean(ax)
    ax.spines["bottom"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_curves(model, df, summary, path):
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
    mults = np.linspace(0, 2, 41)
    for c, name in MEDIA.items():
        spend = df[c].sum()
        resp = model.response(df, c, mults)
        ax.plot(mults * spend / 1e6, resp / 1e6, color=COLOURS[c], lw=2, label=name)
        cur = model.response(df, c, np.array([1.0]))[0]
        ax.scatter([spend / 1e6], [cur / 1e6], color=COLOURS[c], s=60, zorder=3, edgecolor="white", linewidth=2)
    ax.set_xlabel("Total spend over the 4 years (£m)", color=MUTED)
    ax.set_ylabel("Revenue driven (£m)", color=MUTED)
    ax.set_title("Response curves: what more (or less) spend would return\nDots = actual spend; flat curves mean extra money buys little",
                 loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_stability(stab, summary, path):
    s = stab.sort_values("roi_median")
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    y = np.arange(len(s))
    ax.hlines(y, s["roi_min"], s["roi_max"], color="#257de0", lw=3, alpha=0.35)
    ax.scatter(s["roi_median"], y, color="#257de0", s=60, zorder=3, edgecolor="white", linewidth=2)
    ax.axvline(1, color=MUTED, ls="--", lw=1)
    ax.text(1.1, -0.45, "£1 back per £1", color=MUTED, fontsize=8.5)
    for yi, (lo, med, hi) in enumerate(zip(s["roi_min"], s["roi_median"], s["roi_max"])):
        ax.text(hi + 0.3, yi, f"£{med:.1f}  (£{lo:.1f}-£{hi:.1f})", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, s.index, color=INK)
    ax.set_xlim(0, s["roi_max"].max() + 6)
    ax.set_xlabel("Revenue per £1 of spend (ROI)", color=MUTED)
    ax.set_title("Return on each £1, across the 20 best-fitting models\nDot = median, bar = lowest to highest", loc="left", color=INK, fontsize=11)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = load()
    y = df["revenue"].to_numpy(float)
    model = MMM(media=list(MEDIA), organic=list(ORGANIC), context=["competitor_sales", "events"], slow=SLOW, lam=1.0)

    # Three-way split in time order: settings are chosen on weeks 1-156 (judged on
    # weeks 131-156), then tested once on the last 26 weeks, which the search never saw.
    print(f"Searching {N_ITER} adstock / saturation settings ...")
    trials = model.search(df.iloc[:-HOLDOUT], y[:-HOLDOUT], n_iter=N_ITER, holdout=HOLDOUT, seed=7)
    best = trials.iloc[0]
    trials.drop(columns="params").head(20).round(4).to_csv(OUT / "search_top20.csv", index=False)

    # Test accuracy of the chosen settings (fit on the first 182 weeks only)
    model.fit(df.iloc[:-HOLDOUT], y[:-HOLDOUT], best["params"])
    pred_holdout = model.predict(df)
    test_metrics = {"r2": r2(y[-HOLDOUT:], pred_holdout[-HOLDOUT:]),
                    "mape": mape(y[-HOLDOUT:], pred_holdout[-HOLDOUT:]),
                    "nrmse": nrmse(y[-HOLDOUT:], pred_holdout[-HOLDOUT:])}
    chart_fit(df, y, pred_holdout, OUT / "model_fit.png")

    # Final model on all weeks
    model.fit(df, y, best["params"])
    pred = model.predict(df)
    fit_metrics = {"r2": r2(y, pred), "mape": mape(y, pred), "nrmse": nrmse(y, pred)}
    dec = model.decompose(df)
    chart_decomp(df, dec, OUT / "decomposition.png")

    total_rev = y.sum()
    media_rev = sum(dec[c].sum() for c in MEDIA)
    total_spend = sum(df[c].sum() for c in MEDIA)
    rows = []
    for c, name in MEDIA.items():
        spend = df[c].sum()
        contrib = dec[c].sum()
        # marginal return: extra revenue from the next 10% of spend, per pound
        r = model.response(df, c, np.array([1.0, 1.1]))
        rows.append({
            "channel": name,
            "spend": spend,
            "revenue_driven": contrib,
            "roi": contrib / spend,
            "marginal_roi": (r[1] - r[0]) / (0.1 * spend),
            "spend_share": spend / total_spend * 100,
            "effect_share": contrib / media_rev * 100,
            "adstock_theta": model.params[c].theta,
            "hill_alpha": model.params[c].alpha,
            "hill_gamma_frac": model.params[c].gamma_frac,
        })
    summary = pd.DataFrame(rows)
    summary.round(3).to_csv(OUT / "channel_summary.csv", index=False)
    chart_share(summary, OUT / "spend_vs_effect.png")
    chart_curves(model, df, summary, OUT / "response_curves.png")

    # Stability: refit the 20 best settings on all weeks. MMMs can fit the data
    # equally well with different stories, so report the range, not one number.
    roi_runs, direction = [], []
    for params in trials["params"].head(20):
        m = MMM(media=list(MEDIA), organic=list(ORGANIC), context=["competitor_sales", "events"], slow=SLOW, lam=1.0)
        m.fit(df, y, params)
        d = m.decompose(df)
        roi_runs.append({MEDIA[c]: d[c].sum() / df[c].sum() for c in MEDIA})
        o = m.optimise(df, bounds=(0.5, 1.5))
        direction.append({MEDIA[c]: np.sign(round(o["multipliers"][c] - 1, 3)) for c in MEDIA})
    roi_runs = pd.DataFrame(roi_runs)
    direction = pd.DataFrame(direction)
    stability = pd.DataFrame({
        "roi_median": roi_runs.median(), "roi_min": roi_runs.min(), "roi_max": roi_runs.max(),
        "pct_models_say_increase": (direction > 0).mean() * 100,
        "pct_models_say_cut": (direction < 0).mean() * 100,
    })
    stability.round(2).to_csv(OUT / "roi_stability.csv")
    chart_stability(stability, summary, OUT / "roi_stability.png")

    opt = model.optimise(df, bounds=(0.5, 1.5))
    plan = pd.DataFrame({
        "channel": [MEDIA[c] for c in MEDIA],
        "spend_now": [opt["spend_before"][c] for c in MEDIA],
        "spend_recommended": [opt["spend_after"][c] for c in MEDIA],
        "change_pct": [(opt["multipliers"][c] - 1) * 100 for c in MEDIA],
    })
    plan.round(1).to_csv(OUT / "budget_plan.csv", index=False)
    uplift = opt["media_revenue_after"] - opt["media_revenue_before"]

    results = {
        "weeks": len(df), "first_week": str(df["date"].iloc[0].date()), "last_week": str(df["date"].iloc[-1].date()),
        "total_revenue": total_rev, "total_media_spend": total_spend,
        "base_share_pct": dec["base"].sum() / total_rev * 100,
        "media_share_pct": media_rev / total_rev * 100,
        "newsletter_share_pct": dec["newsletter"].sum() / total_rev * 100,
        "media_roi": media_rev / total_spend,
        "fit_all_weeks": fit_metrics, "holdout_26_weeks": test_metrics,
        "optimiser_uplift": uplift,
        "optimiser_uplift_pct_of_media_revenue": uplift / opt["media_revenue_before"] * 100,
        "optimiser_uplift_pct_of_total_revenue": uplift / total_rev * 100,
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2, default=float))

    print(json.dumps(results, indent=2, default=float))
    print(summary.round(2).to_string(index=False))
    print(plan.round(1).to_string(index=False))
    print(stability.round(2).to_string())


if __name__ == "__main__":
    main()
