"""Download the raw Elexon data (free, no key) into data/raw and record provenance.

    python scripts/download.py                     # every dataset, 1 Jul 2023 to 27 Dec 2026
    python scripts/download.py --only mid fuelhh   # a subset

Requests are at least 1.2 s apart. Finished chunks are skipped, so an interrupted
run resumes where it stopped. Each request is logged to data/raw/manifest.jsonl
and summarised in data/provenance.json (committed).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gbpower.elexon import BASE, DATASETS, Client, chunks  # noqa: E402

START = dt.date(2023, 7, 1)
END = dt.date(2026, 12, 27)
ORDER = ["mid", "fuelhh", "demand_outturn", "ndf_earliest", "windfor", "dgws_da", "agws", "lolpdrm", "system_prices"]


def pin_cpu() -> None:
    try:
        import psutil

        psutil.Process().cpu_affinity([2])
    except Exception:  # not fatal on machines without CPU 2
        pass


def write_provenance(raw_dir: Path, out: Path, start: dt.date, end: dt.date) -> None:
    per = defaultdict(lambda: {"requests": 0, "records": 0, "first_utc": None, "last_utc": None})
    manifest = raw_dir / "manifest.jsonl"
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            p = per[e["dataset"]]
            p["requests"] += 1
            p["records"] += e["records"]
            t = e["retrieved_utc"]
            p["first_utc"] = t if p["first_utc"] is None or t < p["first_utc"] else p["first_utc"]
            p["last_utc"] = t if p["last_utc"] is None or t > p["last_utc"] else p["last_utc"]
    doc = {
        "source": "Elexon Insights Solution API (BMRS), " + BASE + " (free, no key)",
        "licence_note": "Contains BMRS data (c) Elexon Limited copyright and database right; "
                        "includes NESO forecasts published through BMRS.",
        "settlement_dates": [start.isoformat(), end.isoformat()],
        "datasets": {
            name: {"endpoint": DATASETS[name].path, "description": DATASETS[name].description, **per[name]}
            for name in ORDER if name in per
        },
        "per_request_log": "data/raw/manifest.jsonl (not committed; one line per request with URL, "
                           "parameters, status, retrieval time and SHA-256)",
    }
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--start", default=START.isoformat())
    ap.add_argument("--end", default=END.isoformat())
    args = ap.parse_args()
    pin_cpu()
    start, end = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    raw = ROOT / "data" / "raw"
    client = Client(raw)
    names = args.only or ORDER
    for name in names:
        ds = DATASETS[name]
        todo = list(chunks(ds, start, end))
        t0 = time.time()
        got = 0
        for i, (cid, path, params) in enumerate(todo):
            n = client.fetch(ds, cid, path, params)
            got += max(n, 0)
            if (i + 1) % 50 == 0 or i + 1 == len(todo):
                print(f"{name}: {i + 1}/{len(todo)} chunks, {got} new records, {time.time() - t0:.0f} s", flush=True)
        write_provenance(raw, ROOT / "data" / "provenance.json", start, end)
    print("done", flush=True)


if __name__ == "__main__":
    main()
