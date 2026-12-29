# Method

## Data and timing

All data come from Elexon's Insights Solution API (BMRS), which is free and needs no key. `scripts/download.py` fetches settlement dates 1 July 2023 to 27 December 2026 at no more than one request every 1.2 s and logs every request (URL, parameters, retrieval time, and SHA-256); `data/provenance.json` summarises the log. The first six months only train the first models: every result is out of sample from 1 January 2024.

| column | dataset | published |
|---|---|---|
| imbalance price `sip`, net imbalance volume `niv` | system prices (DISEBSP), latest settlement run | after the period |
| market index `mid` | Market Index Data (MID), APX/EPEX provider | after the period |
| wind outturn `wind_out` | FUELHH (transmission-metered wind, net of curtailment) | end of the period |
| demand outturn `indo` | initial national demand outturn (INDO) | end of the period |
| demand forecast `ndf` | earliest national demand forecast (NDF) | 08:45 London time the day before |
| wind forecast `wind_am`, `wind_pm`, `wind_gc` | every WINDFOR vintage (hourly, eight a day) | see below |
| solar forecast `solar_da` | day-ahead wind and solar forecast (DGWS / B1440) | about 16:45 UTC the day before |
| solar outturn `solar_out` | actual or estimated wind and solar (AGWS / B1630) | hours to a day later |
| de-rated margin `drm2`, `lolp2` | loss-of-load probability and de-rated margin, two hours ahead (LOLPDRM) | about two hours ahead |

Each decision has a cut-off, and a forecast published after it is set to missing:

- **09:00 London time the day before** (`am`), before the GB day-ahead auctions close (09:20 and 09:50): the next-day price forecast for the battery.
- **17:00 UTC the day before** (`pm`): the day-ahead view of the imbalance.
- **Gate closure** (`gc`), one hour before the period starts: the last moment a Balancing Mechanism party can change its position. Prices for a period are published up to about half an hour after it ends, so the latest period known at gate closure is four periods back.

The wind forecast at a cut-off is taken from the latest WINDFOR publication at or before it and interpolated linearly from the hourly points to the middle of each half-hour.

## Settlement periods

A settlement day is a local day of 48 half-hours, 46 on the last Sunday of March, and 50 on the last Sunday of October. `gbpower/sp.py` computes the UTC start of every period from local midnight, and the build checks it against the start time the API returns for every row. Time-of-day effects (the evening peak and the ramps) use local clock time. In the day-by-half-hour tables that feed the models, the 50-period day's repeated hour is averaged and the 46-period day's missing hour is filled from its neighbours.

## Market structure

- Negative prices: the share of half-hours with the market index or imbalance price below zero.
- Two-hour spread: each day, the mean of the four dearest half-hours minus the mean of the four cheapest (what a two-hour battery could capture at one cycle before losses).
- Evening premium: mean index from 16:00 to 19:00 local minus the daily mean.
- Ramp volatility: standard deviation of the half-hour-to-half-hour price change (attributed to the later half-hour) in the morning ramp (06:00 to 09:00 local), around the evening peak (15:00 to 20:00, which takes in the fall at 19:00), and in the rest of the day, and for each local half-hour.

## Imbalance price

Targets: whether the system is short (net imbalance volume above zero), and the spread between the imbalance price and the market index.

- Day-ahead inputs (`pm`): time of day, weekday, and season; the wind, solar, and demand forecasts and forecast net demand; the morning-to-evening wind revision; the slot's mean net imbalance and spread over the seven days to D-2; and D-2's daily means.
- Gate-closure inputs (`gc`): the day-ahead set plus net imbalance volume four, five, and six periods back and its mean over the eight periods to four back; the spread and price four periods back; the latest wind forecast and its revision since the day before; the wind and demand forecast errors four periods back; and the two-hour de-rated margin and loss-of-load probability.
- Models: logistic regression and ridge (median imputation, standardised inputs), and histogram gradient-boosted trees (200 trees of 31 leaves, at least 200 rows a leaf). For the spread the trees are fitted twice: with absolute-error loss (a conditional median, scored by MAE) and with squared loss (a conditional mean, the right input for a schedule that maximises expected revenue).
- Baselines: climatology (the training window's frequency of a short system, or median spread, in each half-hour of the day) and persistence: for the direction, a one-variable logistic regression on the slot's seven-day mean volume (day ahead) or on the volume four periods back (gate closure); for the spread, the slot's seven-day mean spread (day ahead) or the spread four periods back (gate closure).
- Walk-forward: an expanding window refitted every quarter, trained on settlement dates up to two days before the quarter starts.
- Scores: AUC, accuracy, and Brier score; MAE and RMSE for the spread. "P&L of trading the call" is the mean of sign x spread per MWh, where sign is +1 when the model says short (be long into the imbalance) and -1 otherwise: a measure of the call's value, not a strategy net of trading costs.
- Ex post: an in-sample regression of net imbalance volume on the realised wind, solar, and demand forecast errors.

## Next-day price forecast

Inputs known at 09:00 London the day before: the index in the same local half-hour two, three, and seven days before; D-2's daily mean, minimum, and maximum; the wind and demand forecasts for the half-hour and their daily means; D-2's wind and demand outturns; forecast net demand; and calendar terms. Models: a ridge per local half-hour (the LEAR layout of Lago et al. 2021, with an L2 penalty) and one boosted-tree model with absolute-error loss; baselines are the same half-hour two days and seven days before. Same walk-forward scheme as above.

## Battery

A 1 MW / 2 MWh battery with 88 % round-trip efficiency (93.8 % each way), state of charge between 5 % and 95 %, at most one full cycle of usable energy (1.8 MWh drawn from storage) a day, and each day starting and ending half full. Each day is a linear programme in charge, discharge, and state of charge, solved with HiGHS through scipy. When prices are negative the LP relaxation can charge and discharge at once to burn energy in the losses; those days are re-solved as a mixed-integer programme with one binary per half-hour (18 of 2,166 perfect-foresight solves at two cycles a day, none at one).

Strategies, all settled at realised prices:

- Day-ahead, perfect foresight: scheduled on the day's realised market index.
- Day-ahead from a forecast: scheduled at 09:00 the day before on the D-2 index, the ridge forecast, or the boosted-tree forecast.
- Imbalance, perfect foresight: scheduled on the realised imbalance price (unattainable; an upper bound).
- Imbalance, the perfect day-ahead schedule left to the imbalance price: the first schedule, settled at the imbalance price instead of the index.
- Imbalance from forecasts only: scheduled at 09:00 the day before on the ridge price forecast plus the day-ahead spread forecast (boosted trees, squared loss).
- Imbalance from the index: scheduled on the market index plus the day-ahead spread forecast.
- Imbalance re-planned at each gate closure: at every gate closure the rest of the day is re-optimised on the market index plus the gate-closure spread forecast for the period being fixed and the day-ahead spread forecast for later periods (both boosted trees, squared loss); only the first action is kept. A unit test checks that this re-planning earns exactly the perfect-foresight revenue when its forecasts are the realised prices.

The last two treat the market index as known once the day-ahead auctions have cleared. Days with a missing index value (9 of 1,092) are left out of the battery results.

Revenue is reported per MW-year (mean daily revenue x 365.25) with moving-block bootstrap intervals over days.
