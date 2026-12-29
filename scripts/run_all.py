"""Run the pipeline stage by stage (each a few minutes on one core).

    python scripts/run_all.py build       # raw chunks -> data/panel.parquet
    python scripts/run_all.py structure   # spreads, negative prices, ramps
    python scripts/run_all.py imbalance   # walk-forward direction and spread models, then their scores
    python scripts/run_all.py imbalance_score   # the scores alone, from saved predictions
    python scripts/run_all.py forecast    # walk-forward next-day price forecasts
    python scripts/run_all.py battery     # daily LPs for every strategy
    python scripts/run_all.py rolling     # battery re-planned at every gate closure
    python scripts/run_all.py report      # figures and results/summary.md
    python scripts/run_all.py all
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA = ROOT / "data"
DERIVED = DATA / "derived"
RES = ROOT / "results"
START, END = dt.date(2023, 7, 1), dt.date(2026, 12, 27)


def pin_cpu() -> None:
    try:
        import psutil

        psutil.Process().cpu_affinity([2])
    except Exception:
        pass


def panel() -> pd.DataFrame:
    from gbpower.features import add_basics

    return add_basics(pd.read_parquet(DATA / "panel.parquet"))


def save(df: pd.DataFrame, name: str) -> None:
    RES.mkdir(exist_ok=True)
    df.to_csv(RES / f"{name}.csv", index=False, float_format="%.6g")


def stage_build() -> None:
    from gbpower.build import build

    p = build(DATA / "raw", START, END)
    p.to_parquet(DATA / "panel.parquet", index=False)
    info = {
        "rows": len(p),
        "settlement_dates": [str(p.settlement_date.min().date()), str(p.settlement_date.max().date())],
        "missing": {c: int(p[c].isna().sum()) for c in p.columns if p[c].isna().any()},
        "n2ex_nonzero_volume_periods": int((p.n2ex_vol > 0).sum()),
        "mid_zero_volume_periods": int((p.mid_vol <= 0).sum()),
    }
    (RES / "panel_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


def stage_structure() -> None:
    from gbpower.analysis import structure

    out = structure(panel())
    for k, v in out.items():
        save(v, f"structure_{k}")
        print(k, v.to_string(), sep="\n")


def stage_imbalance() -> None:
    from gbpower import analysis as A
    from gbpower import features as F

    p = panel()
    X_pm = F.imbalance_features_pm(p)
    X_gc = F.imbalance_features_gc(p)
    t0 = time.time()
    preds = A.imbalance_predictions(p, X_pm, X_gc)
    print(f"predictions {time.time() - t0:.0f} s")
    DERIVED.mkdir(exist_ok=True)
    preds.to_parquet(DERIVED / "imbalance_predictions.parquet")
    stage_imbalance_score(p)


def stage_imbalance_score(p: pd.DataFrame | None = None) -> None:
    from gbpower import analysis as A

    p = panel() if p is None else p
    preds = pd.read_parquet(DERIVED / "imbalance_predictions.parquet")
    t0 = time.time()
    scores = A.score_imbalance(p, preds)
    print(f"scores {time.time() - t0:.0f} s")
    for k, v in scores.items():
        save(v, f"imbalance_{k}")
        print(k, v.round(4).to_string(), sep="\n")
    ep = A.ex_post(p)
    save(ep, "imbalance_ex_post")
    save(A.spread_vs_niv(p), "imbalance_spread_vs_niv")
    print(ep.round(4).to_string())


def stage_forecast() -> None:
    from gbpower import analysis as A
    from gbpower import features as F

    p = panel()
    X_am = F.price_features_am(p)
    t0 = time.time()
    f = A.price_forecasts(p, X_am)
    print(f"forecasts {time.time() - t0:.0f} s")
    DERIVED.mkdir(exist_ok=True)
    f.to_parquet(DERIVED / "price_forecasts.parquet")
    s = A.score_price_forecasts(p, f)
    save(s, "forecast_scores")
    print(s.round(3).to_string())


def stage_battery() -> None:
    from gbpower import analysis as A
    from gbpower.battery import Battery

    p = panel()
    f = pd.read_parquet(DERIVED / "price_forecasts.parquet")
    preds = pd.read_parquet(DERIVED / "imbalance_predictions.parquet")
    t0 = time.time()
    days = A.battery_days(p, f, preds["spread_gbmmean_pm"].to_numpy())
    print(f"battery {time.time() - t0:.0f} s; solution methods {days.attrs['methods']}")
    days.to_csv(DERIVED / "battery_days.csv", index=False)
    two = A.battery_days(p, f[["naive_d2"]], preds["spread_gbmmean_pm"].to_numpy(), Battery(cycles_per_day=2.0))
    print(f"two cycles: methods {two.attrs['methods']}")
    two.to_csv(DERIVED / "battery_days_2cycles.csv", index=False)
    (RES / "battery_methods.json").write_text(json.dumps(
        {"one_cycle": {k: int(v) for k, v in days.attrs["methods"].items()},
         "two_cycles": {k: int(v) for k, v in two.attrs["methods"].items()},
         "note": "solution used for the perfect-foresight day-ahead and imbalance schedules: lp = the LP was already "
                 "exclusive; milp = re-solved with binaries because the LP charged and discharged at once"}, indent=2) + "\n")


def stage_rolling(year: str | None = None) -> None:
    from gbpower import analysis as A

    p = panel()
    preds = pd.read_parquet(DERIVED / "imbalance_predictions.parquet")
    if year:
        keep = (p.settlement_date.dt.year == int(year)).to_numpy()
        p, preds = p[keep], preds[keep]
    t0 = time.time()
    r = A.rolling_gate_closure(p, preds["spread_gbmmean_pm"].to_numpy(), preds["spread_gbmmean_gc"].to_numpy())
    print(f"rolling {year or 'all'}: {len(r)} days in {time.time() - t0:.0f} s")
    r.to_csv(DERIVED / f"battery_rolling_{year or 'all'}.csv", index=False)


def stage_report() -> None:
    from gbpower.report import report

    report(panel(), RES, DERIVED)


def main() -> None:
    pin_cpu()
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    stages = {"build": stage_build, "structure": stage_structure, "imbalance": stage_imbalance,
              "imbalance_score": stage_imbalance_score,
              "forecast": stage_forecast, "battery": stage_battery, "report": stage_report}
    if stage == "rolling":
        stage_rolling(sys.argv[2] if len(sys.argv) > 2 else None)
    elif stage == "all":
        for name in ("build", "structure", "imbalance", "forecast", "battery"):
            stages[name]()
        for year in ("2024", "2025", "2026"):
            stage_rolling(year)
        stage_report()
    else:
        stages[stage]()


if __name__ == "__main__":
    main()
