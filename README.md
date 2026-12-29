# gb-power-bess

A Python package, `gbpower`, that studies the GB short-term power market on free Elexon data from 2024 to 2026: how predictable the imbalance price is, what a battery earns from day-ahead arbitrage and from imbalance exposure, and the price structure a short-term trader works in.

The question: how well can the sign and size of the imbalance price be predicted from what is known the day before and from what is known at gate closure, and how much of a battery's perfect-foresight revenue can a schedule built on such forecasts actually earn?

## Results

- **The direction of the imbalance is barely predictable a day ahead and only modestly at gate closure.** Out of sample over 52,392 half-hours (1 January 2024 to 27 December 2026), the frequency of a short system in each half-hour of the day gives an AUC of 0.585. Day-ahead wind, solar, and demand forecasts and the past week's imbalance lift it to 0.608 [0.596, 0.618]. At gate closure, adding the system's state four periods back, the latest wind forecast, and the two-hour de-rated margin lifts it to 0.660 [0.650, 0.669], and accuracy from 57.6 % to 61.5 %. Trading that call earns £1.46/MWh [0.84, 2.27] before costs, no more than the sign of the volume four periods back (£1.61/MWh).
- **The size of the imbalance spread is not predictable.** Against the climatological median of the imbalance price minus the market index (MAE £20.52/MWh [19.48, 21.51]), the best model, gradient-boosted trees at gate closure, gains £0.18/MWh [0.10, 0.26]. Every day-ahead model does worse than climatology.
- **Realised forecast errors explain little of the imbalance.** Wind, solar, and demand forecast errors together give an R² of 0.044 [0.033, 0.057] for the net imbalance volume, consistent with participants trading most of them away before gate closure. Solar is the one that shows through: each MW of solar above the day-ahead forecast leaves the system 0.109 MWh [0.080, 0.138] longer in the half-hour.
- **A next-day price forecast cuts the error by 27 % against last week's price.** Made at 09:00 London time the day before from recent prices, the wind and demand forecasts, and the calendar, a ridge forecast for each half-hour of the market index has MAE £20.52/MWh [19.02, 21.96], against £28.25/MWh for the same half-hour a week earlier and £26.39/MWh two days earlier (relative MAE 0.726 [0.682, 0.774]). Boosted trees do no better (£20.60/MWh). Both lose ground in 2026 (ridge £28.13/MWh), when the index averaged £118.6/MWh against £79.9/MWh in 2025.
- **A battery scheduled on that forecast earns 69 % of perfect-foresight arbitrage.** A 1 MW / 2 MWh battery (88 % round trip, one cycle a day) earns £33.0k per MW-year [30.5, 35.4] from day-ahead arbitrage with perfect foresight, rising from £27.9k in 2024 to £39.0k in 2026. Scheduled at 09:00 the day before on the ridge forecast it earns £22.7k [20.4, 24.9], or 68.7 % [65.9, 71.2] of that; on the prices two days before, £14.4k (43.7 %).
- **The imbalance price pays more for the same shape, and re-planning at gate closure adds nothing.** Left to the imbalance price, the perfect day-ahead schedule earns £40.8k [37.1, 44.9], 123.7 % [119.2, 129.4] of trading it at the index, because the imbalance price swings further around the same daily shape. Perfect foresight of the imbalance price is worth £64.4k [60.0, 69.1] (£96.4k at two cycles a day, against £40.5k for day-ahead arbitrage). Re-planning the rest of the day at every gate closure on the gate-closure forecasts earns £37.3k [33.4, 42.0], no more than a schedule fixed the day before on the index plus the day-ahead spread forecast (£38.6k).
- **Spreads widened, negative prices did not become more common, and the largest moves come at the edges of the evening peak.** The daily two-hour spread of the index (the mean of the four dearest half-hours minus the mean of the four cheapest) rose from £58.8/MWh in 2024 to £66.6/MWh in 2025 and £83.2/MWh [76.0, 90.0] in 2026. The index was below zero in 2.82 % of half-hours in 2024, 2.79 % in 2025, and 2.04 % in 2026; the imbalance price in 6.11 %, 6.40 %, and 3.95 %. The half-hourly change in the index has a standard deviation of £24.6/MWh [12.5, 36.0] into 19:00 local time, where the evening peak ends, and £13.7/MWh into 15:00, against £6.7/MWh for the median half-hour.

| | 2024 | 2025 | 2026 (to 27 Dec) |
|---|---|---|---|
| mean market index (£/MWh) | 71.4 | 79.9 | 118.6 |
| daily two-hour spread of the index (£/MWh) | 58.8 | 66.6 | 83.2 |
| half-hours with the index below zero (%) | 2.82 | 2.79 | 2.04 |
| AUC for a short system, logistic at gate closure | 0.664 | 0.657 | 0.661 |
| next-day price forecast MAE, ridge (£/MWh) | 15.71 | 17.83 | 28.13 |
| battery, day-ahead with perfect foresight (£k per MW-year) | 27.9 | 32.3 | 39.0 |
| battery, day-ahead on the ridge forecast (£k per MW-year) | 17.9 | 23.9 | 26.3 |
| battery, imbalance re-planned at each gate closure (£k per MW-year) | 30.4 | 39.0 | 42.7 |
| battery, imbalance with perfect foresight (£k per MW-year) | 57.4 | 63.2 | 72.8 |

![structure](results/figures/structure.png)
![imbalance](results/figures/imbalance.png)
![battery](results/figures/battery.png)

All numbers, with their intervals, are in `results/summary.md`; the detail is in [docs/method.md](docs/method.md). Intervals are 95 % moving-block bootstrap intervals over days.

## How it works

- **Data and timing.** Elexon's free Insights Solution API: imbalance prices and net imbalance volume, the APX (EPEX SPOT) market index, generation by fuel, demand outturn and forecast, every published vintage of the wind forecast, the day-ahead solar forecast, and the two-hour de-rated margin. Each model sees only what was published by its decision time: 09:00 London time the day before (before the day-ahead auctions close), 17:00 UTC the day before, or gate closure an hour before delivery, when the latest published imbalance price is four periods old.
- **Settlement periods.** 48 half-hours a day, 46 on the spring clock change, and 50 in autumn, computed from local midnight and checked against the API's own start time on every row.
- **Forecasting models.** Logistic regression, ridge, and gradient-boosted trees, walk-forward on an expanding window refitted every quarter with a two-day embargo, against climatology and persistence. Scored by AUC, accuracy, Brier score, and MAE.
- **Battery.** Each day is a linear programme in charge, discharge, and state of charge, with power, state-of-charge, efficiency, and cycle limits, and the day ends half full; HiGHS solves it through scipy. When negative prices make the LP charge and discharge at once, the day is re-solved as a mixed-integer programme. A schedule fixed from a forecast is settled at realised prices; the gate-closure strategy re-plans the rest of the day every half-hour and keeps only the next action.

## Tests

`python -m pytest -q` runs 53 tests on cases with known answers:

- **Settlement periods.** 46, 48, and 50-period days from 2024 to 2026; period start times as the API returns them on 31 March 2024; the missing and repeated local hours on clock-change days; continuity of every half-hour from July 2023 to December 2026; and the four-period look-back across midnight and the 50-period day.
- **Battery LP.** A two-price day whose revenue is worked out by hand (£61 at 81 % round trip); flat prices earning nothing; binding cycle and state-of-charge limits with exact revenues; every constraint on random 46, 48, and 50-period days; no simultaneous charge and discharge at negative prices; and re-planning on the true prices earning exactly the perfect-foresight revenue.
- **Statistics and walk-forward.** AUC against a direct pair count, bootstrap interval widths against the textbook value and under autocorrelation, and a model that records its training dates to show that no fit sees its test quarter.

## Limitations

- The market index is Elexon's APX (EPEX SPOT) index of short-term exchange trades, not the day-ahead auction price. The N2EX index has volume in only 149 of 61,250 half-hours, so it is not used.
- The two imbalance schedules built on the index treat it as known once the day-ahead auctions clear. It also contains some later trading, so they are slightly optimistic. Built entirely on forecasts made the day before (the 09:00 price forecast plus the day-ahead spread forecast), the imbalance schedule earns £23.0k per MW-year [20.0, 26.1].
- Imbalance prices and volumes are the latest settlement run, not the first values a trader saw at gate closure.
- Wind outturn is transmission-metered output net of curtailment, so the wind forecast error mixes genuine error with curtailment, which is the likely reason it explains so little.
- The battery is a price-taker with one revenue stream at a time: no Balancing Mechanism bids and offers, ancillary services, capacity market, degradation cost beyond the cycle limit, trading fees, or network charges.
- "Trading the call" is a score before bid-offer costs, not a tested strategy.
- The Irish market is not covered. SEMO's public reports API answers in plain JSON, but its imbalance-price endpoint returns only the half-hours since 29 September 2026, too short for this study.

## Run

```
pip install -e .[test]
python -m pytest -q              # 53 tests, under a minute
python scripts/download.py       # 2,125 requests 1.2 s apart (about 45 minutes); resumes if stopped
python scripts/run_all.py all    # every stage on one core, under half an hour
```

Raw and derived data are not committed. `data/provenance.json` records each dataset's endpoint, request count, record count, and retrieval time; `data/raw/manifest.jsonl` logs every request with its SHA-256. Contains BMRS data © Elexon Limited copyright and database right 2026.
