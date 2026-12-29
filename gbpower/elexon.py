"""Polite client for Elexon's free Insights Solution API (no key needed).

Every request is logged to ``data/raw/manifest.jsonl`` with its URL, parameters,
HTTP status, retrieval time (UTC), record count and the SHA-256 of the stored file,
so each raw file can be traced to the request that produced it.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import requests

BASE = "https://data.elexon.co.uk/bmrs/api/v1"
MIN_GAP_S = 1.2  # at least one second between requests


@dataclass(frozen=True)
class Dataset:
    """One Elexon endpoint and how to chunk it."""

    name: str
    path: str  # may contain {date}
    kind: str  # "per_date", "settlement_range", "time_range", "publish_range"
    chunk_days: int = 31
    extra: tuple = ()
    description: str = ""


DATASETS = {
    d.name: d
    for d in [
        Dataset("system_prices", "/balancing/settlement/system-prices/{date}", "per_date",
                description="System (imbalance) prices and net imbalance volume per settlement period (DISEBSP)"),
        Dataset("mid", "/datasets/MID/stream", "time_range", 31,
                description="Market Index Data: price and volume per settlement period, APX and N2EX providers (MID)"),
        Dataset("fuelhh", "/datasets/FUELHH/stream", "settlement_range", 31,
                description="Half-hourly generation outturn by fuel type, transmission-metered (FUELHH)"),
        Dataset("demand_outturn", "/demand/outturn/stream", "settlement_range", 31,
                description="Initial national and transmission demand outturn (INDO, ITSDO)"),
        Dataset("ndf_earliest", "/forecast/demand/day-ahead/earliest/stream", "time_range", 31,
                description="Earliest published national demand forecast per period (NDF), with its publish time"),
        Dataset("windfor", "/datasets/WINDFOR/stream", "publish_range", 31,
                description="Every published wind generation forecast vintage, hourly, BM-metered wind (WINDFOR)"),
        Dataset("dgws_da", "/forecast/generation/wind-and-solar/day-ahead", "time_range", 6,
                extra=(("processType", "day ahead"),),
                description="Day-ahead wind and solar generation forecast (DGWS / B1440), published about 16:45 UTC the day before"),
        Dataset("agws", "/generation/actual/per-type/wind-and-solar", "time_range", 6,
                description="Actual or estimated wind and solar generation (AGWS / B1630)"),
        Dataset("lolpdrm", "/forecast/system/loss-of-load", "time_range", 6,
                description="Loss-of-load probability and de-rated margin forecasts at 1, 2, 4, 8 and 12 hours ahead (LOLPDRM)"),
    ]
}


class Client:
    def __init__(self, raw_dir: Path, min_gap_s: float = MIN_GAP_S, timeout: float = 120.0):
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.min_gap_s = min_gap_s
        self.timeout = timeout
        self._last = 0.0
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "gb-power-bess research client (python-requests)"
        self.manifest = self.raw_dir / "manifest.jsonl"

    def _wait(self) -> None:
        gap = time.monotonic() - self._last
        if gap < self.min_gap_s:
            time.sleep(self.min_gap_s - gap)
        self._last = time.monotonic()

    def get(self, path: str, params: dict) -> tuple[int, object]:
        url = BASE + path
        for attempt in range(6):
            self._wait()
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:  # network hiccup: back off and retry
                time.sleep(5 * (attempt + 1))
                last_err = str(exc)
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(10 * (attempt + 1))
                last_err = f"HTTP {r.status_code}"
                continue
            try:
                payload = r.json()
            except ValueError:
                payload = {"text": r.text[:2000]}
            return r.status_code, payload
        raise RuntimeError(f"giving up on {url} {params}: {last_err}")

    def fetch(self, ds: Dataset, chunk_id: str, path: str, params: dict) -> int:
        """Fetch one chunk unless already stored; return its record count."""
        out = self.raw_dir / ds.name / f"{chunk_id}.json.gz"
        if out.exists():
            return -1
        out.parent.mkdir(parents=True, exist_ok=True)
        status, payload = self.get(path, params)
        if status != 200:
            raise RuntimeError(f"{ds.name} {chunk_id}: HTTP {status}: {str(payload)[:500]}")
        records = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
        if not isinstance(records, list):
            raise RuntimeError(f"{ds.name} {chunk_id}: unexpected payload {str(payload)[:300]}")
        blob = json.dumps(records, separators=(",", ":")).encode()
        tmp = out.with_suffix(".tmp")
        with gzip.open(tmp, "wb") as fh:
            fh.write(blob)
        tmp.replace(out)
        entry = {
            "dataset": ds.name,
            "chunk": chunk_id,
            "url": BASE + path,
            "params": params,
            "status": status,
            "retrieved_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "records": len(records),
            "sha256_uncompressed": hashlib.sha256(blob).hexdigest(),
        }
        with open(self.manifest, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return len(records)


def _iso(d: dt.datetime) -> str:
    return d.strftime("%Y-%m-%dT%H:%MZ")


def chunks(ds: Dataset, start: dt.date, end: dt.date):
    """Yield (chunk_id, path, params) covering settlement dates start..end inclusive.

    Windows in UTC are widened by a day on each side where needed, because a
    settlement date in British Summer Time starts at 23:00 UTC the day before;
    the build step keeps only the settlement dates it needs and removes duplicates.
    """
    extra = dict(ds.extra)
    if ds.kind == "per_date":
        d = start
        while d <= end:
            yield d.isoformat(), ds.path.format(date=d.isoformat()), dict(extra)
            d += dt.timedelta(days=1)
        return
    step = dt.timedelta(days=ds.chunk_days)
    lo = start
    while lo <= end:
        hi = min(lo + step - dt.timedelta(days=1), end)  # inclusive settlement dates
        cid = f"{lo.isoformat()}_{hi.isoformat()}"
        if ds.kind == "settlement_range":
            params = {"settlementDateFrom": lo.isoformat(), "settlementDateTo": hi.isoformat()}
        else:
            t0 = dt.datetime.combine(lo, dt.time()) - dt.timedelta(days=1)
            t1 = dt.datetime.combine(hi, dt.time()) + dt.timedelta(days=1)
            if ds.kind == "time_range" and ds.chunk_days <= 6:
                # endpoints limited to seven days: keep the window inside the limit
                t0 = dt.datetime.combine(lo, dt.time()) - dt.timedelta(hours=2)
                t1 = dt.datetime.combine(hi, dt.time()) + dt.timedelta(hours=23, minutes=59)
            if ds.kind == "publish_range":
                # forecasts for a settlement date are published from about three days
                # before it until the day itself: contiguous publish-time windows,
                # shifted back three days, with the last one running past the end date
                t0 = dt.datetime.combine(lo, dt.time()) - dt.timedelta(days=3)
                t1 = dt.datetime.combine(hi, dt.time()) - dt.timedelta(days=2)
                if hi == end:
                    t1 = dt.datetime.combine(end, dt.time()) + dt.timedelta(days=1)
                params = {"publishDateTimeFrom": _iso(t0), "publishDateTimeTo": _iso(t1)}
            else:
                params = {"from": _iso(t0), "to": _iso(t1)}
        params.update(extra)
        yield cid, ds.path, params
        lo = hi + dt.timedelta(days=1)
