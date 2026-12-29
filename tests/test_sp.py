import datetime as dt

import pandas as pd
import pytest

from gbpower import sp

D = dt.date


@pytest.mark.parametrize(
    "day,n",
    [
        (D(2024, 3, 31), 46), (D(2024, 10, 27), 50), (D(2025, 3, 30), 46), (D(2025, 10, 26), 50),
        (D(2026, 3, 29), 46), (D(2026, 10, 25), 50), (D(2024, 6, 1), 48), (D(2024, 1, 1), 48),
        (D(2024, 3, 30), 48), (D(2024, 4, 1), 48), (D(2024, 10, 26), 48), (D(2024, 10, 28), 48),
    ],
)
def test_periods_per_day(day, n):
    assert sp.periods_in_day(day) == n


@pytest.mark.parametrize(
    "day,p,utc",
    [
        # the first and last rows Elexon returns for system prices on 31 Mar 2024
        (D(2024, 3, 31), 1, "2024-03-31T00:00Z"),
        (D(2024, 3, 31), 46, "2024-03-31T22:30Z"),
        # in summer time a settlement day starts at 23:00 UTC the day before
        (D(2024, 4, 1), 1, "2024-03-31T23:00Z"),
        (D(2024, 4, 1), 3, "2024-04-01T00:00Z"),
        (D(2024, 10, 27), 1, "2024-10-26T23:00Z"),
        (D(2024, 10, 27), 50, "2024-10-27T23:30Z"),
        (D(2024, 10, 28), 1, "2024-10-28T00:00Z"),
        (D(2025, 1, 15), 35, "2025-01-15T17:00Z"),
    ],
)
def test_period_start(day, p, utc):
    assert sp.period_start_utc(day, p) == pd.Timestamp(utc)
    assert sp.settlement_of(pd.Timestamp(utc)) == (day, p)


def test_out_of_range_period_rejected():
    with pytest.raises(ValueError):
        sp.period_start_utc(D(2024, 3, 31), 47)
    with pytest.raises(ValueError):
        sp.period_start_utc(D(2024, 6, 1), 49)
    with pytest.raises(ValueError):
        sp.period_start_utc(D(2024, 6, 1), 0)


def test_calendar_is_continuous_and_round_trips():
    cal = sp.calendar(D(2023, 7, 1), D(2026, 12, 31))
    steps = cal.start_utc.diff().dropna().unique()
    assert len(steps) == 1 and steps[0] == pd.Timedelta(minutes=30)
    # spring and autumn days cancel: a year has 48 periods a day on average
    for year, days in [(2024, 366), (2025, 365), (2026, 365)]:
        assert (cal.settlement_date.dt.year == year).sum() == 48 * days
    sample = cal.iloc[::97]
    for row in sample.itertuples():
        assert sp.settlement_of(row.start_utc) == (row.settlement_date.date(), row.period)
    assert cal.groupby("settlement_date").period.max().equals(cal.groupby("settlement_date").n_periods.first().astype(cal.period.dtype))


def test_local_slots_on_clock_change_days():
    cal = sp.calendar(D(2024, 3, 31), D(2024, 10, 27)).set_index(["settlement_date", "period"])
    spring = cal.loc[pd.Timestamp("2024-03-31")]
    assert list(spring.slot.iloc[:4]) == [0, 1, 4, 5]  # 01:00-02:00 local does not exist
    assert spring.slot.iloc[-1] == 47
    autumn = cal.loc[pd.Timestamp("2024-10-27")]
    assert list(autumn.slot.iloc[:8]) == [0, 1, 2, 3, 2, 3, 4, 5]  # 01:00-02:00 local happens twice
    assert autumn.slot.iloc[-1] == 47


def test_gate_closure_one_hour_before():
    t = pd.Series(pd.to_datetime(["2025-01-15T17:00Z"]))
    assert sp.gate_closure_utc(t).iloc[0] == pd.Timestamp("2025-01-15T16:00Z")
