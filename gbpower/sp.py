"""GB settlement periods and clock changes.

A settlement day is a UK local calendar day cut into half-hour periods numbered
from 1 at local midnight: 48 periods on a normal day, 46 on the last Sunday of
March (clocks go forward at 01:00 UTC) and 50 on the last Sunday of October
(clocks go back at 01:00 UTC). Local midnight is never ambiguous in the UK, so
period p of day D starts at local_midnight_utc(D) + 30 min x (p - 1).
"""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

LONDON = ZoneInfo("Europe/London")
HALF_HOUR = pd.Timedelta(minutes=30)


def local_midnight_utc(d: dt.date) -> pd.Timestamp:
    """UTC time of local midnight starting settlement day ``d``."""
    return pd.Timestamp(dt.datetime(d.year, d.month, d.day), tz=LONDON).tz_convert("UTC")


def periods_in_day(d: dt.date) -> int:
    """46, 48 or 50."""
    span = local_midnight_utc(d + dt.timedelta(days=1)) - local_midnight_utc(d)
    return int(span / HALF_HOUR)


def period_start_utc(d: dt.date, p: int) -> pd.Timestamp:
    n = periods_in_day(d)
    if not 1 <= p <= n:
        raise ValueError(f"{d} has {n} settlement periods, not {p}")
    return local_midnight_utc(d) + (p - 1) * HALF_HOUR


def settlement_of(ts: pd.Timestamp) -> tuple[dt.date, int]:
    """(settlement date, period) of the period containing UTC time ``ts``."""
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    d = ts.tz_convert(LONDON).date()
    p = int((ts - local_midnight_utc(d)) // HALF_HOUR) + 1
    return d, p


def calendar(start: dt.date, end: dt.date) -> pd.DataFrame:
    """One row per settlement period for settlement dates start..end inclusive.

    Columns: settlement_date (datetime64, midnight), period, n_periods, start_utc,
    local_start (London wall-clock time, tz-naive) and slot (local half-hour of the
    day, 0..47; on the 50-period day two periods share slots 2 and 3, and on the
    46-period day slots 2 and 3 do not occur).
    """
    days = pd.date_range(start, end, freq="D")
    mids = days.tz_localize(LONDON).tz_convert("UTC")
    nxt = (days + pd.Timedelta(days=1)).tz_localize(LONDON).tz_convert("UTC")
    n = ((nxt - mids) / HALF_HOUR).astype(int).to_numpy()
    rep_days = np.repeat(days.to_numpy(), n)
    rep_mid = np.repeat(mids.to_numpy(), n)
    period = np.concatenate([np.arange(1, k + 1) for k in n])
    start_utc = pd.DatetimeIndex(rep_mid).tz_localize("UTC") if pd.DatetimeIndex(rep_mid).tz is None else pd.DatetimeIndex(rep_mid)
    start_utc = start_utc + pd.to_timedelta((period - 1) * 30, unit="min")
    local = start_utc.tz_convert(LONDON)
    out = pd.DataFrame(
        {
            "settlement_date": rep_days,
            "period": period.astype(np.int16),
            "n_periods": np.repeat(n, n).astype(np.int16),
            "start_utc": start_utc,
            "local_start": local.tz_localize(None),
            "slot": (local.hour * 2 + local.minute // 30).astype(np.int16),
        }
    )
    return out


def gate_closure_utc(start_utc: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Balancing Mechanism gate closure: one hour before the period starts."""
    return start_utc - pd.Timedelta(hours=1)
