import datetime as dt

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from gbpower import features as F
from gbpower import sp
from gbpower.models import SlotMean, walk_forward


class Spy(BaseEstimator):
    """Records the latest training date it was shown; predicts the training mean."""

    seen = []

    def fit(self, X, y):
        Spy.seen.append(X["date"].max())
        self.m_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m_)


def test_walk_forward_never_trains_on_the_future():
    dates = pd.Series(pd.date_range("2023-07-01", "2024-12-31", freq="D").repeat(2))
    X = pd.DataFrame({"date": dates})
    y = pd.Series(np.arange(len(dates), dtype=float))
    Spy.seen = []
    pred, log = walk_forward(dates, X, y, Spy, first_test="2024-01-01", months=3, embargo_days=2, kind="value")
    assert np.isnan(pred[dates < "2024-01-01"]).all()
    assert not np.isnan(pred[dates >= "2024-01-01"]).any()
    for entry, last_seen in zip(log, Spy.seen):
        assert last_seen < entry["test_start"] - pd.Timedelta(days=2)
        assert entry["train_last"] == last_seen
    assert [e["test_start"] for e in log] == list(pd.to_datetime(["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01"]))


def test_slot_climatology():
    X = pd.DataFrame({"slot": [0, 0, 1, 1]})
    m = SlotMean().fit(X, [1.0, 3.0, 10.0, 20.0])
    np.testing.assert_allclose(m.predict(pd.DataFrame({"slot": [1, 0, 5]})), [15.0, 2.0, 8.5])


def _panel(start, end):
    cal = sp.calendar(start, end)
    day = (cal.settlement_date - cal.settlement_date.min()).dt.days.astype(float)
    cal["mid"] = 1000 * day + cal.slot  # encodes (day, slot)
    return cal


def test_day_lags_use_only_complete_earlier_days():
    p = _panel(dt.date(2024, 3, 20), dt.date(2024, 4, 10))
    t = F.day_slot(p, "mid")
    lag2 = F.lookup(p, t, 2)
    day = (p.settlement_date - p.settlement_date.min()).dt.days.to_numpy()
    ok = day >= 2
    # every lag-2 value comes from the same local slot two days earlier ...
    expect = 1000 * (day - 2) + p.slot.to_numpy()
    spring = p.settlement_date.to_numpy() - np.timedelta64(2, "D") == np.datetime64("2024-03-31")
    np.testing.assert_allclose(lag2[ok & ~spring], expect[ok & ~spring])
    # ... and the spring day's missing 01:00-02:00 slots are filled from neighbours on that day
    filled = lag2[ok & spring]
    assert np.all((filled >= 1000 * (11 - 0)) & (filled < 1000 * 12))
    assert np.isnan(lag2[~ok]).all()


def test_gate_closure_lag_is_published_before_gate_closure():
    # prices for a period are published up to about 30 minutes after it ends; with
    # gate closure one hour before the start, the latest safe lag is four periods
    start = pd.Timestamp("2025-01-15T17:00Z")
    gc = start - pd.Timedelta(hours=1)
    for lag, safe in [(3, False), (4, True)]:
        lag_end = start - pd.Timedelta(minutes=30 * (lag - 1))
        assert (lag_end + pd.Timedelta(minutes=30) <= gc) == safe


def test_gate_closure_features_look_back_four_periods_across_midnight_and_clock_changes():
    p = sp.calendar(dt.date(2024, 10, 26), dt.date(2024, 10, 28))
    n = len(p)
    p = p.assign(niv=np.arange(n, dtype=float), sip=np.arange(n) * 2.0, mid=np.ones(n), wind_pm=1.0, wind_am=1.0,
                 wind_gc=1.0, wind_out=1.0, solar_da=0.0, solar_out=0.0, ndf=2.0, indo=2.0, drm2=1.0, lolp2=0.0)
    p = F.add_basics(p)
    f = F.imbalance_features_gc(p)
    lagged = f["niv_l4"].to_numpy()
    assert np.isnan(lagged[:4]).all()
    np.testing.assert_array_equal(lagged[4:], np.arange(n - 4))
    # four rows back is always exactly two hours earlier, including over the 50-period day
    gaps = (p.start_utc - p.start_utc.shift(4)).dropna().unique()
    assert len(gaps) == 1 and gaps[0] == pd.Timedelta(hours=2)
    np.testing.assert_array_equal(f["spread_l4"].to_numpy()[4:], (np.arange(n - 4) * 2.0) - 1.0)
