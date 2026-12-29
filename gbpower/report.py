"""Figures and results/summary.md from the stage outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import analysis as A  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"mid": "market index", "sip": "imbalance price"}

STRATEGIES = [
    ("da_perfect", "Day-ahead, perfect foresight"),
    ("da_naive_d2", "Day-ahead, schedule from D-2 prices"),
    ("da_ridge", "Day-ahead, schedule from ridge forecast"),
    ("da_gbm", "Day-ahead, schedule from boosted-tree forecast"),
    ("imb_perfect", "Imbalance, perfect foresight"),
    ("imb_da_schedule", "Imbalance, the perfect day-ahead schedule left to the imbalance price"),
    ("imb_ridge", "Imbalance, schedule from ridge price and spread forecasts (ex ante)"),
    ("imb_dayahead", "Imbalance, schedule from the index plus spread forecast"),
    ("imb_gate_closure", "Imbalance, re-planned at each gate closure"),
]


def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.title.set_color(INK)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)


def load_battery(derived: Path) -> pd.DataFrame:
    days = pd.read_csv(derived / "battery_days.csv", parse_dates=["settlement_date"])
    rolls = [pd.read_csv(f, parse_dates=["settlement_date"]) for f in sorted(derived.glob("battery_rolling_*.csv"))]
    if rolls:
        r = pd.concat(rolls).drop_duplicates("settlement_date")
        days = days.merge(r, on="settlement_date", how="left")
    return days


def fig_structure(res: Path, out: Path) -> None:
    neg = pd.read_csv(res / "structure_negative.csv")
    month = pd.read_csv(res / "structure_daily_by_month.csv", parse_dates=["month"])
    vol = pd.read_csv(res / "structure_vol_by_half_hour.csv")
    hh = vol.half_hour.str.slice(0, 2).astype(int) + vol.half_hour.str.slice(3, 5).astype(int) / 60
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    x = np.arange(len(neg))
    w = 0.38
    for k, (col, colour, label) in enumerate((("mid", BLUE, "market index"), ("sip", ORANGE, "imbalance price"))):
        est = neg[f"{col}_negative_pct"]
        err = np.vstack([est - neg[f"{col}_negative_lo"], neg[f"{col}_negative_hi"] - est])
        ax[0].bar(x + (k - 0.5) * w, est, w * 0.92, color=colour, label=label, yerr=err, ecolor=INK2, capsize=2, error_kw={"linewidth": 0.8})
    ax[0].set_xticks(x, [str(y) + (" (to 27 Dec)" if y == 2026 else "") for y in neg.year])
    ax[0].set_ylabel("% of half-hours below zero")
    ax[0].set_title("Negative prices", fontsize=10, loc="left")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(month.month, month.spread2h, color=BLUE, linewidth=2, label="market index")
    ax[1].plot(month.month, month.sip_spread2h, color=ORANGE, linewidth=2, label="imbalance price")
    ax[1].set_ylabel("GBP/MWh, monthly mean")
    ax[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax[1].set_title("Daily spread: 4 dearest minus 4 cheapest half-hours", fontsize=10, loc="left")
    ax[1].legend(frameon=False, fontsize=8)
    ax[2].plot(hh + 0.25, vol.d_mid, color=BLUE, linewidth=2, label="market index")
    ax[2].plot(hh + 0.25, vol.d_sip, color=ORANGE, linewidth=2, label="imbalance price")
    for lo, hi in ((6, 9), (15, 20)):
        ax[2].axvspan(lo, hi, color=GRID, alpha=0.6, linewidth=0)
    ax[2].set_xlim(0, 24)
    ax[2].set_xticks(range(0, 25, 3))
    ax[2].set_xlabel("local time of the half-hour (ramps shaded)")
    ax[2].set_ylabel("s.d. of half-hourly change, GBP/MWh")
    ax[2].set_title("Price-change volatility by half-hour", fontsize=10, loc="left")
    ax[2].legend(frameon=False, fontsize=8)
    for a in ax:
        _style(a)
    fig.tight_layout()
    fig.savefig(out / "structure.png", dpi=150)
    plt.close(fig)


def fig_imbalance(res: Path, out: Path) -> None:
    sign = pd.read_csv(res / "imbalance_sign.csv")
    curve = pd.read_csv(res / "imbalance_spread_vs_niv.csv")
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
    y = np.arange(len(sign))[::-1]
    colours = [INK2 if m.startswith("climatology") else (BLUE if "day ahead" in m else ORANGE) for m in sign.model]
    ax[0].barh(y, sign.auc - 0.5, left=0.5, color=colours, height=0.6)
    ax[0].errorbar(sign.auc, y, xerr=np.vstack([sign.auc - sign.auc_lo, sign.auc_hi - sign.auc]), fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    for yy, a in zip(y, sign.auc):
        ax[0].text(a + 0.012, yy, f"{a:.3f}", va="center", fontsize=8, color=INK)
    ax[0].set_yticks(y, sign.model, fontsize=8)
    ax[0].set_xlim(0.5, 1.0)
    ax[0].set_xlabel("AUC for 'system short' (0.5 = no skill)")
    ax[0].set_title("Direction of the imbalance, out of sample 2024-2026", fontsize=10, loc="left")
    ax[1].fill_between(curve.niv, curve.spread_q25, curve.spread_q75, color=BLUE, alpha=0.18, linewidth=0, label="interquartile range")
    ax[1].plot(curve.niv, curve.spread_median, color=BLUE, linewidth=2, label="median")
    ax[1].axhline(0, color=INK2, linewidth=0.8)
    ax[1].axvline(0, color=INK2, linewidth=0.8)
    ax[1].set_xlabel("net imbalance volume, MWh (positive = system short)")
    ax[1].set_ylabel("imbalance price minus market index, GBP/MWh")
    ax[1].set_title("The imbalance spread follows the system's direction", fontsize=10, loc="left")
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    for a in ax:
        _style(a)
    ax[0].grid(axis="x", color=GRID, linewidth=0.8)
    ax[0].grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "imbalance.png", dpi=150)
    plt.close(fig)


def fig_battery(days: pd.DataFrame, summ: pd.DataFrame, out: Path) -> None:
    show = [("da_perfect", BLUE), ("da_ridge", ORANGE), ("imb_perfect", AQUA), ("imb_gate_closure", YELLOW)]
    show = [(c, col) for c, col in show if c in summ.columns]
    names = dict(STRATEGIES)
    yrs = summ[summ.year != "all"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.9))
    x = np.arange(len(yrs))
    w = 0.8 / len(show)
    for k, (c, colour) in enumerate(show):
        est = yrs[c].astype(float)
        err = np.vstack([est - yrs[c + "_lo"], yrs[c + "_hi"] - est])
        ax[0].bar(x + (k - (len(show) - 1) / 2) * w, est, w * 0.9, color=colour, label=names[c], yerr=err, ecolor=INK2, capsize=2, error_kw={"linewidth": 0.8})
    ax[0].set_xticks(x, [str(y) + (" (to 27 Dec)" if str(y) == "2026" else "") for y in yrs.year])
    ax[0].set_ylabel("GBP thousand per MW-year")
    ax[0].set_title("By year (95 % intervals)", fontsize=10, loc="left")
    m = days.copy()
    m["month"] = m.settlement_date.dt.to_period("M").dt.to_timestamp()
    g = m.groupby("month")[[c for c, _ in show]].mean() * 365.25 / 1000
    for c, colour in show:
        ax[1].plot(g.index, g[c], color=colour, linewidth=2, label=names[c])
    ax[1].set_ylabel("GBP thousand per MW-year, monthly")
    ax[1].set_title("By month", fontsize=10, loc="left")
    ax[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    for a in ax:
        _style(a)
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("1 MW / 2 MWh battery, 88 % round trip, one cycle a day", fontsize=10, x=0.01, y=1.07, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "battery.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _fmt_ci(est, lo, hi, nd=1):
    return f"{est:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def report(p: pd.DataFrame, res: Path, derived: Path) -> None:
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_structure(res, out)
    fig_imbalance(res, out)
    days = load_battery(derived)
    cols = [c for c, _ in STRATEGIES if c in days.columns]
    summ = A.battery_summary(days, cols)
    summ.to_csv(res / "battery_by_year.csv", index=False, float_format="%.6g")
    fig_battery(days, summ, out)
    caps = []
    for num, den in (("da_naive_d2", "da_perfect"), ("da_ridge", "da_perfect"), ("da_gbm", "da_perfect"),
                     ("imb_ridge", "imb_perfect"), ("imb_dayahead", "imb_perfect"), ("imb_gate_closure", "imb_perfect"),
                     ("imb_da_schedule", "da_perfect"), ("imb_gate_closure", "da_perfect")):
        if num in days.columns:
            est, lo, hi = A.capture(days.dropna(subset=[num, den]), num, den)
            caps.append({"strategy": num, "relative_to": den, "pct": est, "lo": lo, "hi": hi})
    caps = pd.DataFrame(caps)
    caps.to_csv(res / "battery_capture.csv", index=False, float_format="%.6g")
    two = pd.read_csv(derived / "battery_days_2cycles.csv", parse_dates=["settlement_date"])
    two_s = A.battery_summary(two, ["da_perfect", "da_naive_d2", "imb_perfect"])
    two_s.to_csv(res / "battery_by_year_2cycles.csv", index=False, float_format="%.6g")
    write_summary(res, summ, caps, two_s, days)


def write_summary(res: Path, summ, caps, two_s, days) -> None:
    info = json.loads((res / "panel_info.json").read_text())
    L = ["# Results", "", "Generated by `scripts/run_all.py report` from the stage outputs in `results/` and `data/derived/`.",
         "Intervals are 95 % moving-block bootstrap intervals over days (blocks of 7 days).", ""]
    L += ["## Data", "", f"- Half-hours in the panel: {info['rows']:,} (settlement dates {info['settlement_dates'][0]} to {info['settlement_dates'][1]}); evaluation from 2024-01-01.",
          f"- N2EX market index periods with non-zero volume: {info['n2ex_nonzero_volume_periods']} (so only the APX/EPEX index is used); APX periods with zero volume: {info['mid_zero_volume_periods']} (treated as missing).", ""]
    neg = pd.read_csv(res / "structure_negative.csv")
    L += ["## Market structure", "", "| year | half-hours | market index < 0 (%) | imbalance price < 0 (%) |", "|---|---|---|---|"]
    for r in neg.itertuples():
        L.append(f"| {r.year} | {r.half_hours:,} | {_fmt_ci(r.mid_negative_pct, r.mid_negative_lo, r.mid_negative_hi, 2)} ({r.mid_negative_n:,}) | "
                 f"{_fmt_ci(r.sip_negative_pct, r.sip_negative_lo, r.sip_negative_hi, 2)} ({r.sip_negative_n:,}) |")
    dy = pd.read_csv(res / "structure_daily_by_year.csv")
    L += ["", "| year | days | 2-hour spread, index (GBP/MWh) | 2-hour spread, imbalance | evening peak (16-19 local) minus daily mean | daily mean index |", "|---|---|---|---|---|---|"]
    for r in dy.itertuples():
        L.append(f"| {r.year} | {r.days} | {_fmt_ci(r.spread2h, r.spread2h_lo, r.spread2h_hi)} | {_fmt_ci(r.sip_spread2h, r.sip_spread2h_lo, r.sip_spread2h_hi)} | "
                 f"{_fmt_ci(r.evening_premium, r.evening_premium_lo, r.evening_premium_hi)} | {_fmt_ci(r.mean, r.mean_lo, r.mean_hi)} |")
    rp = pd.read_csv(res / "structure_ramps.csv")
    L += ["", "Standard deviation of the half-hour-to-half-hour price change (GBP/MWh):", "",
          "| year | series | morning ramp 06-09 | evening ramp 15-20 | rest of day | evening / rest | morning / rest |", "|---|---|---|---|---|---|---|"]
    for _, r in rp.iterrows():
        L.append(f"| {r.year} | {SERIES[r.series]} | {r['morning ramp 06-09']:.1f} | {r['evening ramp 15-20']:.1f} | {r['rest of day']:.1f} | {_fmt_ci(r.evening_to_rest, r.evening_to_rest_lo, r.evening_to_rest_hi, 2)} | "
                 f"{_fmt_ci(r.morning_to_rest, r.morning_to_rest_lo, r.morning_to_rest_hi, 2)} |")
    vp = pd.read_csv(res / "structure_vol_peaks.csv")
    L += ["", "Standard deviation of the price change into chosen half-hours, 2024-2026 (GBP/MWh), against the median over all 48 half-hours:", "",
          "| series | half-hour starting | s.d. | median half-hour |", "|---|---|---|---|"]
    for r in vp.itertuples():
        L.append(f"| {SERIES[r.series]} | {r.half_hour} | {_fmt_ci(r.sd, r.sd_lo, r.sd_hi)} | {r.median_half_hour_sd:.1f} |")
    n = pd.read_csv(res / "imbalance_n_eval.csv").iloc[0]
    sign = pd.read_csv(res / "imbalance_sign.csv")
    L += ["", "## Imbalance price", "", f"Out of sample: {int(n.half_hours):,} half-hours on {int(n.days):,} days; the system was short in {n.share_short_pct:.1f} % of them.", "",
          "| model | AUC | AUC minus climatology | accuracy (%) | Brier | P&L of trading the call (GBP/MWh) |", "|---|---|---|---|---|---|"]
    for r in sign.itertuples():
        L.append(f"| {r.model} | {_fmt_ci(r.auc, r.auc_lo, r.auc_hi, 3)} | {_fmt_ci(r.auc_minus_climatology, r.d_lo, r.d_hi, 3)} | "
                 f"{_fmt_ci(r.accuracy_pct, r.acc_lo, r.acc_hi, 1)} | {r.brier:.4f} | {_fmt_ci(r.pnl_per_mwh, r.pnl_lo, r.pnl_hi, 2)} |")
    size = pd.read_csv(res / "imbalance_size.csv")
    L += ["", "Spread (imbalance price minus market index), GBP/MWh:", "", "| model | MAE | MAE minus climatology | RMSE | R2 vs climatology |", "|---|---|---|---|---|"]
    for r in size.itertuples():
        L.append(f"| {r.model} | {_fmt_ci(r.mae, r.mae_lo, r.mae_hi, 2)} | {_fmt_ci(r.mae_minus_climatology, r.d_lo, r.d_hi, 2)} | {r.rmse:.2f} | {r.r2_vs_climatology:.3f} |")
    by = pd.read_csv(res / "imbalance_sign_by_year.csv")
    L += ["", "AUC by year:", "", "| year | short (%) | " + " | ".join(by.columns[2:]) + " |", "|---" * (len(by.columns)) + "|"]
    for r in by.itertuples(index=False):
        L.append(f"| {r[0]} | {r[1]:.1f} | " + " | ".join(f"{v:.3f}" for v in r[2:]) + " |")
    ep = pd.read_csv(res / "imbalance_ex_post.csv")
    L += ["", "Ex post (in sample): net imbalance volume (MWh per half-hour) regressed on realised forecast errors (MW); coefficients in MWh of net imbalance volume per MW of error:", "",
          "| wind forecast used | R2 | wind error | solar error | demand error |", "|---|---|---|---|---|"]
    for r in ep.itertuples():
        L.append(f"| {r[1]} | {_fmt_ci(r.r2, r.r2_lo, r.r2_hi, 3)} | {_fmt_ci(r.wind_err, r.wind_err_lo, r.wind_err_hi, 3)} | "
                 f"{_fmt_ci(r.solar_err, r.solar_err_lo, r.solar_err_hi, 3)} | {_fmt_ci(r.demand_err, r.demand_err_lo, r.demand_err_hi, 3)} |")
    fc = pd.read_csv(res / "forecast_scores.csv")
    L += ["", "## Next-day price forecasts (made at 09:00 London the day before)", "", "| forecast | year | MAE (GBP/MWh) | MAE relative to D-7 | RMSE |", "|---|---|---|---|---|"]
    fc_names = {"naive_d2": "same half-hour two days before", "naive_d7": "same half-hour seven days before",
                "ridge": "ridge per half-hour", "gbm": "boosted trees"}
    for r in fc.itertuples():
        L.append(f"| {fc_names[r.forecast]} | {r.year} | {_fmt_ci(r.mae, r.mae_lo, r.mae_hi, 2)} | {_fmt_ci(r.rmae_vs_d7, r.rmae_lo, r.rmae_hi, 3)} | {r.rmse:.2f} |")
    names = dict(STRATEGIES)
    L += ["", "## Battery (1 MW / 2 MWh, 5-95 % state of charge, 88 % round trip, one cycle a day)", "",
          "Revenue in GBP thousand per MW-year (mean daily revenue x 365.25):", "",
          "| strategy | " + " | ".join(str(y) for y in summ.year) + " |", "|---" * (len(summ) + 1) + "|"]
    for c, label in STRATEGIES:
        if c in summ.columns:
            L.append(f"| {label} | " + " | ".join(_fmt_ci(r[c], r[c + '_lo'], r[c + '_hi']) for _, r in summ.iterrows()) + " |")
    L += ["", "Revenue captured (ratio of totals over all days, %):", "", "| strategy | relative to | % |", "|---|---|---|"]
    for r in caps.itertuples():
        L.append(f"| {names[r.strategy]} | {names[r.relative_to]} | {_fmt_ci(r.pct, r.lo, r.hi, 1)} |")
    L += ["", "Two cycles a day (GBP thousand per MW-year):", "", "| strategy | " + " | ".join(str(y) for y in two_s.year) + " |", "|---" * (len(two_s) + 1) + "|"]
    for c in ("da_perfect", "da_naive_d2", "imb_perfect"):
        L.append(f"| {names[c]} | " + " | ".join(_fmt_ci(r[c], r[c + '_lo'], r[c + '_hi']) for _, r in two_s.iterrows()) + " |")
    cyc = days[["da_perfect_cycles", "imb_perfect_cycles"]].mean()
    L += ["", f"Mean cycles a day under perfect foresight: day-ahead {cyc.da_perfect_cycles:.2f}, imbalance {cyc.imb_perfect_cycles:.2f}.", ""]
    (res / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
