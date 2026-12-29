"""Feature sets for each decision time. Nothing in a set is published after its cut-off.

- ``am`` (09:00 London time the day before, before the day-ahead auctions): price history to
  D-2, the latest wind forecast and the demand forecast (published at 08:45 local).
- ``pm`` (17:00 UTC the day before): adds the wind forecast published by 17:00 and the
  day-ahead solar forecast (published about 16:45); imbalance history to D-2.
- ``gc`` (gate closure, an hour before delivery): adds the system's own state four
  periods back (the last period whose prices are published by gate closure), the
  latest wind forecast, recent forecast errors and the two-hour de-rated margin.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def add_basics(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    p["spread"] = p.sip - p.mid
    p["short"] = (p.niv > 0).astype(float)
    p.loc[p.niv.isna(), "short"] = np.nan
    p["weekday"] = p.settlement_date.dt.weekday
    p["doy"] = p.settlement_date.dt.dayofyear
    p["year"] = p.settlement_date.dt.year
    p["month"] = p.settlement_date.dt.to_period("M").dt.to_timestamp()
    p["hour"] = p.local_start.dt.hour
    p["wind_err_pm"] = p.wind_out - p.wind_pm
    p["wind_err_gc"] = p.wind_out - p.wind_gc
    p["solar_err"] = p.solar_out - p.solar_da
    p["demand_err"] = p.indo - p.ndf
    return p


def day_slot(p: pd.DataFrame, col: str) -> pd.DataFrame:
    """Daily x local-slot table (mean over the autumn day's repeated slots)."""
    t = p.pivot_table(index="settlement_date", columns="slot", values=col, aggfunc="mean")
    full = pd.date_range(t.index.min(), t.index.max(), freq="D")
    t = t.reindex(full).reindex(columns=range(48))
    # the spring day has no 01:00-02:00 local: fill those slots from their neighbours
    return t.T.interpolate(limit_direction="both").T


def lookup(p: pd.DataFrame, table: pd.DataFrame, days_back: int) -> np.ndarray:
    """table value for (settlement_date - days_back, slot) of every row."""
    shifted = table.shift(days_back)
    s = shifted.stack(future_stack=True)
    idx = pd.MultiIndex.from_arrays([p.settlement_date, p.slot.astype(int)])
    return s.reindex(idx).to_numpy()


def daily(p: pd.DataFrame, col: str, how: str = "mean") -> pd.Series:
    s = p.groupby("settlement_date")[col].agg(how)
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))


def lookup_daily(p: pd.DataFrame, s: pd.Series, days_back: int) -> np.ndarray:
    return s.shift(days_back).reindex(p.settlement_date).to_numpy()


def calendar_terms(p: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=p.index)
    ang = 2 * np.pi * (p.slot.to_numpy() + 0.5) / 48
    for k in (1, 2, 3, 4):
        f[f"tod_s{k}"] = np.sin(k * ang)
        f[f"tod_c{k}"] = np.cos(k * ang)
    yr = 2 * np.pi * p.doy.to_numpy() / 365.25
    f["doy_s"], f["doy_c"] = np.sin(yr), np.cos(yr)
    for d in range(7):
        f[f"wd{d}"] = (p.weekday == d).astype(float)
    f["slot"] = p.slot.astype(float)
    return f


def price_features_am(p: pd.DataFrame) -> pd.DataFrame:
    """Next-day price forecast inputs, known by 06:00 UTC the day before delivery."""
    f = calendar_terms(p)
    mid = day_slot(p, "mid")
    for k in (2, 3, 7):
        f[f"mid_d{k}"] = lookup(p, mid, k)
    for how in ("mean", "min", "max"):
        f[f"mid_d2_{how}"] = lookup_daily(p, daily(p, "mid", how), 2)
    f["wind_fc"] = p.wind_am
    p2 = p.assign(_w=p.wind_am)
    f["wind_fc_day"] = lookup_daily(p, daily(p2, "_w"), 0)
    f["demand_fc"] = p.ndf
    f["demand_fc_day"] = lookup_daily(p, daily(p, "ndf"), 0)
    f["wind_out_d2"] = lookup_daily(p, daily(p, "wind_out"), 2)
    f["demand_out_d2"] = lookup_daily(p, daily(p, "indo"), 2)
    f["net_demand_fc"] = f.demand_fc - f.wind_fc
    return f


def imbalance_features_pm(p: pd.DataFrame) -> pd.DataFrame:
    """Day-ahead inputs for the imbalance price, known by 17:00 UTC the day before."""
    f = calendar_terms(p)
    f["wind_fc"] = p.wind_pm
    f["solar_fc"] = p.solar_da
    f["demand_fc"] = p.ndf
    f["net_demand_fc"] = p.ndf - p.wind_pm
    f["wind_revision_am_pm"] = p.wind_pm - p.wind_am
    niv = day_slot(p, "niv")
    spr = day_slot(p, "spread")
    with warnings.catch_warnings():  # the first days have no history: their mean is missing
        warnings.simplefilter("ignore", RuntimeWarning)
        f["niv_slot_7d"] = np.nanmean(np.column_stack([lookup(p, niv, k) for k in range(2, 9)]), axis=1)
        f["spread_slot_7d"] = np.nanmean(np.column_stack([lookup(p, spr, k) for k in range(2, 9)]), axis=1)
    f["niv_d2_mean"] = lookup_daily(p, daily(p, "niv"), 2)
    f["spread_d2_mean"] = lookup_daily(p, daily(p, "spread"), 2)
    return f


def imbalance_features_gc(p: pd.DataFrame, lag: int = 4) -> pd.DataFrame:
    """Gate-closure inputs: the day-ahead set plus the system's state ``lag`` periods back."""
    f = imbalance_features_pm(p)
    for k in (lag, lag + 1, lag + 2):
        f[f"niv_l{k}"] = p.niv.shift(k)
    f[f"spread_l{lag}"] = p.spread.shift(lag)
    f[f"sip_l{lag}"] = p.sip.shift(lag)
    f[f"niv_mean_l{lag}_{lag + 7}"] = p.niv.shift(lag).rolling(8, min_periods=4).mean()
    f["wind_fc_gc"] = p.wind_gc
    f["wind_revision_pm_gc"] = p.wind_gc - p.wind_pm
    f[f"wind_err_l{lag}"] = (p.wind_out - p.wind_gc).shift(lag)
    f[f"demand_err_l{lag}"] = (p.indo - p.ndf).shift(lag)
    f["drm2"] = p.drm2
    f["lolp2_log"] = np.log10(p.lolp2.clip(lower=1e-12))
    return f
