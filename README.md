# Marketing Mix Model

**Business question:** a brand spent £14.5m on TV, outdoor, print, search and Facebook over four years. Which channels actually drove revenue, what did each pound return, and how should the same budget be split next year?

**Answer in one line:** outdoor took **62% of the media budget but returned only about £1.90 per £1**, the lowest of any channel. The next pound spent on it returns less than a pound. Moving about 31% of outdoor money into TV, print, search and Facebook would bring in an estimated **£12.5m more revenue over four years with the same budget**, and all 20 of the best-fitting models agree on cutting outdoor.

![Where weekly revenue came from: base vs each channel](outputs/decomposition.png)

## What a marketing mix model is

Attribution (see my [attribution comparator](https://github.com/Rishi-Nair/marketing-attribution-comparator)) follows individual clicks. A **marketing mix model (MMM)** works from the top down instead: it takes weekly revenue and weekly spend per channel, and uses regression to work out how much of each week's revenue each channel explains. It needs no cookies or user tracking, and it covers channels nobody clicks on, like TV and billboards. That's why MMM is back in fashion now that privacy rules limit tracking.

Two ideas make it work:

- **Adstock (carry-over):** an ad keeps working after the week it runs. A TV burst this week still lifts sales next week, a bit less the week after, and so on.
- **Saturation (diminishing returns):** the first £10k on a channel buys more than the tenth £10k. Each channel's effect follows an S-shaped curve that flattens out.

## Key findings

| Channel | Spend | Share of media spend | Revenue per £1 (median of 20 models) | Range across models | Recommended change |
|---|---:|---:|---:|---:|---:|
| Outdoor | £8.99m | 62% | **£1.90** | £1.05 – £2.69 | **−31%** |
| TV | £3.09m | 21% | £4.97 | £2.99 – £8.20 | +50% |
| Search | £1.23m | 8% | £7.21 | £0.73 – £12.70 | +50% |
| Print | £0.78m | 5% | £10.78 | £5.07 – £21.92 | +50% |
| Facebook | £0.45m | 3% | £11.33 | £3.77 – £16.73 | +50% |

- **83% of revenue is "base"**: it would happen without any of this advertising (brand strength, seasonality, the market). Paid media drives about 15% and the newsletter about 2%. That's normal for an established brand, and it's the first thing an MMM is useful for: knowing how much marketing really moves.
- **Outdoor is over-funded.** It has the lowest return in 17 of the 20 best models (search is lowest in the other 3), all 20 advise cutting it, and at today's spend the next pound returns about £0.92.
- **The small channels are under-funded.** Print and Facebook return more than £10 per £1 but get 8% of the budget between them. Their curves haven't flattened yet.
- **Search is promising but uncertain.** The models disagree widely on it (£0.73 to £12.70), so it's the best candidate for a proper experiment before a big shift.

![Return per £1 with the range across the 20 best models](outputs/roi_stability.png)

## The budget plan

Keeping the total budget the same and limiting every channel to between 50% and 150% of its current spend, the optimiser recommends:

| Channel | Spend now (4 years) | Recommended | Change |
|---|---:|---:|---:|
| Outdoor | £8.99m | £6.22m | −31% |
| TV | £3.09m | £4.63m | +50% |
| Search | £1.23m | £1.85m | +50% |
| Print | £0.78m | £1.16m | +50% |
| Facebook | £0.45m | £0.67m | +50% |

Estimated effect: **+£12.5m revenue** over the period (+22% on media-driven revenue, +3.3% on total revenue). Four of the five channels hit the 150% limit, which says the money wants to move even further. A sensible next step is to make the shift in stages and check each one against the model.

![Response curves per channel](outputs/response_curves.png)

## How well it fits

![Actual vs modelled weekly revenue, including 26 held-out weeks](outputs/model_fit.png)

- On the **last 26 weeks, which the model never saw** while it was being built, it explains 98% of the week-to-week variation (R² 0.98) with an average error of 5.0%.
- Across all 208 weeks: R² 0.91, average error 6.6%.

## How it works

Everything is written from scratch in [`src/mmm.py`](src/mmm.py), with no MMM library, so each step can be read and explained:

1. **Transform each channel's weekly spend** with geometric adstock (a share θ of last week's effect carries into this week) and then a Hill saturation curve (shape α, half-way point γ).
2. **Add the base:** a trend, yearly seasonality (sine and cosine terms), competitor sales and two one-off events from the data.
3. **Fit a ridge regression** in which media coefficients can't go below zero (spending money can't reduce sales). The ridge penalty keeps the model stable when channels move together.
4. **Search 3,000 random settings** of θ, α and γ for each channel. The data is split in time order: settings are chosen using weeks 1 to 156 and checked on weeks 131 to 156, and the last 26 weeks are kept back for a final test.
5. **Check stability:** MMMs can fit the data almost equally well with different stories, so the 20 best settings are all refitted. The return-per-pound ranges and the "do they agree?" check come from those 20.
6. **Optimise the budget** with SLSQP: same total spend, each channel within ±50%, maximising modelled revenue.

[`src/run.py`](src/run.py) runs the whole pipeline in about 20 seconds and writes the charts and CSVs to `outputs/`.

## Run it yourself

```bash
pip install -r requirements.txt
python src/run.py
```

## Tests

```bash
pytest
```

7 tests check the adstock and saturation maths against hand-worked numbers, that media coefficients are never negative, that on synthetic data with **known** carry-over and effects the model recovers each channel's contribution within 15% and the search finds the long TV carry-over, that the channel contributions add up to the prediction, that response curves rise with diminishing returns, and that the optimiser keeps the budget fixed and the limits respected.

## Limits

- **The data is simulated.** It's the sample dataset Meta's open-source MMM project, Robyn, uses for its demos: realistic in shape, but not a real company's numbers.
- An MMM measures correlation over time, with structure added. It's strongest when spend varies a lot from week to week, and weakest for channels that are always on at the same level. Geo-holdout experiments are the best way to check its answers (see my [A/B test toolkit](https://github.com/Rishi-Nair/ab-test-toolkit)).
- Results move with the settings, which is why the README reports ranges across 20 models and not a single number.

## Tools

Python, NumPy, pandas, SciPy (bounded least squares and SLSQP), matplotlib, pytest.

## Data

`dt_simulated_weekly` from [Robyn](https://github.com/facebookexperimental/Robyn) by Meta (MIT licence): 208 weeks, November 2015 to November 2019, with revenue, spend on five channels, newsletter volume, competitor sales and events.
