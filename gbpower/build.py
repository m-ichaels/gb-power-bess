"""Raw Elexon chunks -> one half-hourly panel (data/panel.parquet).

Every forecast column carries the vintage a trader could have used. Cut-offs:

- ``am``: 09:00 London time on the day before delivery (before the GB day-ahead
  auctions close at 09:20 and 09:50);
- ``pm``: 17:00 UTC on the day before delivery (after them);
- ``gc``: gate closure, one hour before the period starts.

A forecast whose publish time is later than its cut-off is set to missing.
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import sp

UTC_NS = "datetime64[ns, UTC]"


def load_raw(raw_dir: Path, name: str) -> pd.DataFrame:
    files = sorted((Path(raw_dir) / name).glob("*.json.gz"))
    if not files:
        raise FileNotFoundError(f"no raw files for {name} in {raw_dir}")
    rows = []
    for f in files:
        with gzip.open(f, "rb") as fh:
            rows.extend(json.loads(fh.read()))
    return pd.DataFrame(rows)


def _ts(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True).astype(UTC_NS)


def _key(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["settlement_date"] = pd.to_datetime(df["settlementDate"]).astype("datetime64[ns]")
    df["period"] = df["settlementPeriod"].astype(np.int16)
    return df


def _latest(df: pd.DataFrame, keys: list[str], by: str = "publishTime") -> pd.DataFrame:
    return df.sort_values(by).drop_duplicates(keys, keep="last")


def system_prices(raw: Path) -> pd.DataFrame:
    df = _key(load_raw(raw, "system_prices"))
    df = df.sort_values("createdDateTime").drop_duplicates(["settlement_date", "period"], keep="last")
    gap = (df.systemBuyPrice - df.systemSellPrice).abs().max()
    if gap > 1e-6:
        raise ValueError(f"buy and sell prices differ by up to {gap}: expected a single cash-out price")
    out = pd.DataFrame(
        {
            "settlement_date": df.settlement_date,
            "period": df.period,
            "api_start": _ts(df.startTime),
            "sip": df.systemSellPrice.astype(float),
            "niv": df.netImbalanceVolume.astype(float),
            "price_code": df.priceDerivationCode.astype(str),
            "rsp": df.reserveScarcityPrice.astype(float),
        }
    )
    return out


def market_index(raw: Path) -> pd.DataFrame:
    df = _key(load_raw(raw, "mid"))
    df = df.drop_duplicates(["settlement_date", "period", "dataProvider"], keep="last")
    apx = df[df.dataProvider == "APXMIDP"][["settlement_date", "period", "price", "volume"]]
    apx = apx.rename(columns={"price": "mid", "volume": "mid_vol"})
    apx.loc[apx.mid_vol <= 0, "mid"] = np.nan  # no trades: the published zero is not a price
    n2 = df[df.dataProvider == "N2EXMIDP"][["settlement_date", "period", "volume"]].rename(columns={"volume": "n2ex_vol"})
    return apx.merge(n2, on=["settlement_date", "period"], how="outer")


def fuel(raw: Path) -> pd.DataFrame:
    df = _key(load_raw(raw, "fuelhh"))
    df = _latest(df, ["settlement_date", "period", "fuelType"])
    wide = df.pivot_table(index=["settlement_date", "period"], columns="fuelType", values="generation", aggfunc="last")
    ints = [c for c in wide.columns if str(c).startswith("INT")]
    out = pd.DataFrame(index=wide.index)
    out["wind_out"] = wide["WIND"]
    out["ccgt_out"] = wide.get("CCGT")
    out["ps_out"] = wide.get("PS")
    out["interconnector_out"] = wide[ints].sum(axis=1, min_count=1)
    out["fuel_pub"] = df.groupby(["settlement_date", "period"]).publishTime.max().pipe(_ts)
    return out.reset_index()


def demand(raw: Path) -> pd.DataFrame:
    df = _key(load_raw(raw, "demand_outturn"))
    df = _latest(df, ["settlement_date", "period"])
    return pd.DataFrame(
        {
            "settlement_date": df.settlement_date,
            "period": df.period,
            "indo": df.initialDemandOutturn.astype(float),
            "indo_pub": _ts(df.publishTime),
        }
    )


def demand_forecast(raw: Path) -> pd.DataFrame:
    df = _key(load_raw(raw, "ndf_earliest"))
    df = df[df.boundary == "N"] if "boundary" in df else df
    df = df.sort_values("publishTime").drop_duplicates(["settlement_date", "period"], keep="first")
    return pd.DataFrame(
        {
            "settlement_date": df.settlement_date,
            "period": df.period,
            "ndf": df.nationalDemand.astype(float),
            "ndf_pub": _ts(df.publishTime),
        }
    )


def wind_solar_da(raw: Path) -> pd.DataFrame:
    df = _key(load_raw(raw, "dgws_da"))
    df = df.sort_values("publishTime").drop_duplicates(["settlement_date", "period", "psrType"], keep="first")
    wide = df.pivot_table(index=["settlement_date", "period"], columns="psrType", values="quantity", aggfunc="first")
    out = pd.DataFrame(index=wide.index)
    out["solar_da"] = wide["Solar"]
    out["wind_da_b1440"] = wide["Wind Onshore"] + wide["Wind Offshore"]
    out["dgws_pub"] = df.groupby(["settlement_date", "period"]).publishTime.max().pipe(_ts)
    return out.reset_index()


def wind_solar_actual(raw: Path) -> pd.DataFrame:
    df = _key(load_raw(raw, "agws"))
    df = _latest(df, ["settlement_date", "period", "psrType"])
    wide = df.pivot_table(index=["settlement_date", "period"], columns="psrType", values="quantity", aggfunc="last")
    out = pd.DataFrame(index=wide.index)
    out["solar_out"] = wide["Solar"]
    out["wind_out_b1630"] = wide["Wind Onshore"] + wide["Wind Offshore"]
    return out.reset_index()


def margin(raw: Path) -> pd.DataFrame:
    df = _key(load_raw(raw, "lolpdrm"))
    df = df[df.forecastHorizon == 2]
    df = _latest(df, ["settlement_date", "period"])
    return pd.DataFrame(
        {
            "settlement_date": df.settlement_date,
            "period": df.period,
            "drm2": df.deratedMargin.astype(float),
            "lolp2": df.lossOfLoadProbability.astype(float),
            "drm2_pub": _ts(df.publishTime),
        }
    )


def wind_vintages(raw: Path, cal: pd.DataFrame, cutoffs: dict[str, pd.Series]) -> pd.DataFrame:
    """WINDFOR (hourly, every vintage) -> half-hourly forecast as published by each cut-off.

    The value for a half-hour is interpolated linearly to its midpoint from the two
    hourly points either side, both taken from the latest publication at or before
    the cut-off that covers them.
    """
    w = load_raw(raw, "windfor")
    w = pd.DataFrame({"pub": _ts(w.publishTime), "t": _ts(w.startTime), "gen": w.generation.astype(float)})
    w = w.drop_duplicates(["pub", "t"]).sort_values("pub")
    mid = cal.start_utc + pd.Timedelta(minutes=15)
    h0 = mid.dt.floor("h")
    frac = ((mid - h0) / pd.Timedelta(hours=1)).to_numpy()
    out = {}
    for name, cut in cutoffs.items():
        vals = []
        for h in (h0, h0 + pd.Timedelta(hours=1)):
            q = pd.DataFrame({"t": h.astype(UTC_NS).to_numpy(), "cut": cut.astype(UTC_NS).to_numpy(), "row": np.arange(len(cal))})
            q = q.sort_values("cut")
            m = pd.merge_asof(q, w, left_on="cut", right_on="pub", by="t", direction="backward")
            vals.append(m.sort_values("row").gen.to_numpy())
        out[f"wind_{name}"] = (1 - frac) * vals[0] + frac * vals[1]
    return pd.DataFrame(out, index=cal.index)


def build(raw: Path, start: dt.date, end: dt.date) -> pd.DataFrame:
    cal = sp.calendar(start, end)
    cal["start_utc"] = cal.start_utc.astype(UTC_NS)
    key = ["settlement_date", "period"]
    panel = cal.copy()
    for part in (system_prices(raw), market_index(raw), fuel(raw), demand(raw), demand_forecast(raw),
                 wind_solar_da(raw), wind_solar_actual(raw), margin(raw)):
        part["settlement_date"] = part.settlement_date.astype("datetime64[ns]")
        part["period"] = part.period.astype(np.int16)
        panel = panel.merge(part, on=key, how="left", validate="one_to_one")
    # the API's period start times must agree with the calendar (clock-change days included)
    ok = panel.api_start.isna() | (panel.api_start == panel.start_utc)
    if not ok.all():
        bad = panel.loc[~ok, key + ["start_utc", "api_start"]].head()
        raise ValueError(f"settlement period start mismatch:\n{bad}")
    panel = panel.drop(columns="api_start")
    day_before = panel.settlement_date.dt.tz_localize("UTC").astype(UTC_NS) - pd.Timedelta(days=1)
    nine_local = (panel.settlement_date - pd.Timedelta(days=1) + pd.Timedelta(hours=9)).dt.tz_localize(sp.LONDON)
    panel["cut_am"] = nine_local.dt.tz_convert("UTC").astype(UTC_NS)
    panel["cut_pm"] = day_before + pd.Timedelta(hours=17)
    panel["cut_gc"] = sp.gate_closure_utc(panel.start_utc)
    winds = wind_vintages(raw, panel, {"am": panel.cut_am, "pm": panel.cut_pm, "gc": panel.cut_gc})
    panel = pd.concat([panel, winds], axis=1)
    # forecasts published after their cut-off are not usable
    panel.loc[panel.ndf_pub > panel.cut_am, "ndf"] = np.nan
    panel.loc[panel.dgws_pub > panel.cut_pm, ["solar_da", "wind_da_b1440"]] = np.nan
    panel.loc[panel.drm2_pub > panel.cut_gc, ["drm2", "lolp2"]] = np.nan
    return panel.sort_values("start_utc").reset_index(drop=True)
