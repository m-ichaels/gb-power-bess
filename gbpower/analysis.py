"""The three studies: market structure, imbalance-price predictability, and battery revenue."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as M
from .battery import Battery, dispatch, settle
from .stats import auc, auc_on_rows, bootstrap_daily, bootstrap_grouped, brier

EVAL_START = "2024-01-01"
N_BOOT = 500


def eval_rows(p: pd.DataFrame) -> pd.Series:
    return p.settlement_date >= EVAL_START


# --------------------------------------------------------------------------- structure
def structure(p: pd.DataFrame) -> dict[str, pd.DataFrame]:
    q = p[eval_rows(p)].copy()
    q["day_id"] = (q.settlement_date - q.settlement_date.min()).dt.days
    out = {}
    rows = []
    for year, g in q.groupby("year"):
        day = g.day_id.to_numpy()
        r = {"year": year, "half_hours": len(g)}
        for col in ("mid", "sip"):
            neg = (g[col] < 0).to_numpy(dtype=float)
            valid = g[col].notna().to_numpy()
            est, lo, hi = bootstrap_grouped(day[valid], lambda ix, v=neg[valid]: 100 * v[ix].mean(), n_boot=N_BOOT)
            r[f"{col}_negative_pct"] = est
            r[f"{col}_negative_lo"] = lo
            r[f"{col}_negative_hi"] = hi
            r[f"{col}_negative_n"] = int(neg[valid].sum())
        rows.append(r)
    out["negative"] = pd.DataFrame(rows)

    # daily two-hour spread (mean of the four dearest minus four cheapest half-hours)
    def top_bottom(x):
        v = np.sort(x.dropna().to_numpy())
        return v[-4:].mean() - v[:4].mean() if len(v) >= 40 else np.nan

    daily = q.groupby("settlement_date").agg(
        spread2h=("mid", top_bottom),
        sip_spread2h=("sip", top_bottom),
        mean=("mid", "mean"),
    )
    eve = q[(q.hour >= 16) & (q.hour < 19)].groupby("settlement_date").mid.mean()
    daily["evening_premium"] = eve - daily["mean"]
    daily["year"] = daily.index.year
    daily["month"] = daily.index.to_period("M").to_timestamp()
    rows = []
    for year, g in daily.groupby("year"):
        r = {"year": year, "days": len(g)}
        for col in ("spread2h", "sip_spread2h", "evening_premium", "mean"):
            v = g[col].dropna().to_numpy()
            est, lo, hi = bootstrap_daily(v, n_boot=N_BOOT)
            r[col], r[col + "_lo"], r[col + "_hi"] = est, lo, hi
        rows.append(r)
    out["daily_by_year"] = pd.DataFrame(rows)
    out["daily_by_month"] = daily.groupby("month")[["spread2h", "sip_spread2h", "evening_premium", "mean"]].mean().reset_index()

    # volatility of half-hour-to-half-hour changes by local hour and in the ramps
    for col in ("mid", "sip"):
        q[f"d_{col}"] = q[col].diff()
    gap = q.start_utc.diff() != pd.Timedelta(minutes=30)
    q.loc[gap, ["d_mid", "d_sip"]] = np.nan
    out["vol_by_hour"] = q.groupby("hour")[["d_mid", "d_sip"]].std().reset_index()
    q["half_hour"] = q.local_start.dt.strftime("%H:%M")
    out["vol_by_half_hour"] = q.groupby("half_hour")[["d_mid", "d_sip"]].std().reset_index()
    rows = []
    for col in ("d_mid", "d_sip"):
        typical = float(out["vol_by_half_hour"][col].median())
        for t in ("07:00", "15:00", "19:00"):
            m = (q.half_hour == t).to_numpy()
            v = q[col].to_numpy()[m]
            est, lo, hi = bootstrap_grouped(q.day_id.to_numpy()[m], lambda ix, v=v: float(np.nanstd(v[ix], ddof=1)), n_boot=N_BOOT)
            rows.append({"series": col[2:], "half_hour": t, "sd": est, "sd_lo": lo, "sd_hi": hi, "median_half_hour_sd": typical})
    out["vol_peaks"] = pd.DataFrame(rows)
    window = np.select([q.hour.between(6, 8), q.hour.between(15, 19)], ["morning ramp 06-09", "evening ramp 15-20"], "rest of day")
    q["window"] = window
    rows = []
    for year, col in [(y, c) for y in sorted(q.year.unique()) for c in ("d_mid", "d_sip")]:
        g = q[q.year == year]
        day = g.day_id.to_numpy()
        v = g[col].to_numpy()
        w = g.window.to_numpy()
        r = {"year": year, "series": col[2:]}
        for name in ("morning ramp 06-09", "evening ramp 15-20", "rest of day"):
            r[name] = float(np.nanstd(v[w == name]))
        est, lo, hi = bootstrap_grouped(
            day, lambda ix: np.nanstd(v[ix][w[ix] == "evening ramp 15-20"]) / np.nanstd(v[ix][w[ix] == "rest of day"]), n_boot=N_BOOT)
        r["evening_to_rest"], r["evening_to_rest_lo"], r["evening_to_rest_hi"] = est, lo, hi
        est, lo, hi = bootstrap_grouped(
            day, lambda ix: np.nanstd(v[ix][w[ix] == "morning ramp 06-09"]) / np.nanstd(v[ix][w[ix] == "rest of day"]), n_boot=N_BOOT)
        r["morning_to_rest"], r["morning_to_rest_lo"], r["morning_to_rest_hi"] = est, lo, hi
        rows.append(r)
    out["ramps"] = pd.DataFrame(rows)
    return out


# --------------------------------------------------------------------------- imbalance
def ex_post(p: pd.DataFrame) -> pd.DataFrame:
    """How much of the net imbalance volume the realised forecast errors explain (OLS, in sample)."""
    q = p[eval_rows(p)].copy()
    q["day_id"] = (q.settlement_date - q.settlement_date.min()).dt.days
    rows = []
    for label, wcol in (("day-ahead wind forecast (17:00 the day before)", "wind_err_pm"),
                        ("latest wind forecast before gate closure", "wind_err_gc")):
        cols = [wcol, "solar_err", "demand_err"]
        d = q[cols + ["niv", "day_id"]].dropna()
        Xm = np.column_stack([np.ones(len(d)), d[cols].to_numpy()])
        yv = d.niv.to_numpy()

        def fit(ix):
            beta, *_ = np.linalg.lstsq(Xm[ix], yv[ix], rcond=None)
            resid = yv[ix] - Xm[ix] @ beta
            return beta, 1 - resid.var() / yv[ix].var()

        beta, r2 = fit(np.arange(len(d)))
        r = {"wind forecast": label, "n": len(d), "r2": r2}
        keys = ["const", "wind_err", "solar_err", "demand_err"]
        for j, c in enumerate(keys):
            r[c] = beta[j]
        est, lo, hi = bootstrap_grouped(d.day_id.to_numpy(), lambda ix: fit(ix)[1], n_boot=200)
        r["r2_lo"], r["r2_hi"] = lo, hi
        for j, c in enumerate(keys[1:], start=1):
            est, lo, hi = bootstrap_grouped(d.day_id.to_numpy(), lambda ix, j=j: fit(ix)[0][j], n_boot=200)
            r[c + "_lo"], r[c + "_hi"] = lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def spread_vs_niv(p: pd.DataFrame) -> pd.DataFrame:
    q = p[eval_rows(p)].dropna(subset=["niv", "spread"])
    edges = np.arange(-1500, 1501, 100)
    q = q.assign(bin=pd.cut(q.niv.clip(-1499, 1499), edges))
    g = q.groupby("bin", observed=True).agg(niv=("niv", "median"), spread_median=("spread", "median"),
                                             spread_q25=("spread", lambda s: s.quantile(0.25)),
                                             spread_q75=("spread", lambda s: s.quantile(0.75)), n=("spread", "size"))
    return g.reset_index(drop=True)


def imbalance_predictions(p: pd.DataFrame, X_pm: pd.DataFrame, X_gc: pd.DataFrame) -> pd.DataFrame:
    """Walk-forward predictions of the system's direction and the imbalance spread."""
    preds = pd.DataFrame(index=p.index)
    d = p.settlement_date
    preds["sign_climatology"], _ = M.walk_forward(d, X_pm, p.short, lambda: M.SlotMean(proba=True))
    preds["spread_climatology"], _ = M.walk_forward(d, X_pm, p.spread, lambda: M.SlotMean(stat="median"), kind="value")
    for info, X, pers_s, pers_v in (("pm", X_pm, "niv_slot_7d", "spread_slot_7d"), ("gc", X_gc, "niv_l4", "spread_l4")):
        preds[f"sign_persistence_{info}"], _ = M.walk_forward(d, X, p.short, lambda c=pers_s: M.Columns([c], M.logit()))
        preds[f"sign_logit_{info}"], _ = M.walk_forward(d, X, p.short, M.logit)
        preds[f"sign_gbm_{info}"], _ = M.walk_forward(d, X, p.short, M.gbm_classifier)
        preds[f"spread_persistence_{info}"] = X[pers_v].to_numpy()
        preds[f"spread_ridge_{info}"], _ = M.walk_forward(d, X, p.spread, M.ridge, kind="value")
        preds[f"spread_gbm_{info}"], _ = M.walk_forward(d, X, p.spread, M.gbm_regressor, kind="value")
        # conditional mean (squared loss): the right input for a revenue-maximising schedule
        preds[f"spread_gbmmean_{info}"], _ = M.walk_forward(d, X, p.spread, lambda: M.gbm_regressor("squared_error"), kind="value")
    preds.loc[~eval_rows(p), :] = np.nan
    return preds


SIGN_MODELS = [("climatology", "sign_climatology", "slot frequency in the training window"),
               ("persistence, day ahead", "sign_persistence_pm", "sign of the slot's 7-day mean NIV"),
               ("logistic, day ahead", "sign_logit_pm", ""), ("boosted trees, day ahead", "sign_gbm_pm", ""),
               ("persistence, gate closure", "sign_persistence_gc", "NIV four periods back"),
               ("logistic, gate closure", "sign_logit_gc", ""), ("boosted trees, gate closure", "sign_gbm_gc", "")]
SPREAD_MODELS = [("zero", None), ("climatology", "spread_climatology"),
                 ("persistence, day ahead", "spread_persistence_pm"), ("ridge, day ahead", "spread_ridge_pm"),
                 ("boosted trees (median), day ahead", "spread_gbm_pm"),
                 ("boosted trees (mean), day ahead", "spread_gbmmean_pm"),
                 ("persistence, gate closure", "spread_persistence_gc"), ("ridge, gate closure", "spread_ridge_gc"),
                 ("boosted trees (median), gate closure", "spread_gbm_gc"),
                 ("boosted trees (mean), gate closure", "spread_gbmmean_gc")]


def score_imbalance(p: pd.DataFrame, preds: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ok = eval_rows(p) & p.short.notna() & p.spread.notna()
    for _, col, *_ in SIGN_MODELS:
        ok &= preds[col].notna()
    q = p[ok]
    pr = preds[ok]
    day = (q.settlement_date - q.settlement_date.min()).dt.days.to_numpy()
    y = q.short.to_numpy().astype(bool)
    spread = q.spread.to_numpy()
    base = auc_on_rows(y, pr["sign_climatology"].to_numpy())
    rows = []
    for name, col, note in SIGN_MODELS:
        s = pr[col].to_numpy()
        fa = auc_on_rows(y, s)
        sgn = np.where(s > 0.5, 1.0, -1.0)
        a = bootstrap_grouped(day, fa, n_boot=N_BOOT)
        da = bootstrap_grouped(day, lambda ix: fa(ix) - base(ix), n_boot=N_BOOT)
        acc = bootstrap_grouped(day, lambda ix: 100 * np.mean((s[ix] > 0.5) == y[ix]), n_boot=N_BOOT)
        pnl = bootstrap_grouped(day, lambda ix: np.mean(sgn[ix] * spread[ix]), n_boot=N_BOOT)
        rows.append({"model": name, "note": note, "auc": a[0], "auc_lo": a[1], "auc_hi": a[2],
                     "auc_minus_climatology": da[0], "d_lo": da[1], "d_hi": da[2],
                     "brier": brier(y, s), "accuracy_pct": acc[0], "acc_lo": acc[1], "acc_hi": acc[2],
                     "pnl_per_mwh": pnl[0], "pnl_lo": pnl[1], "pnl_hi": pnl[2]})
    sign = pd.DataFrame(rows)
    rows = []
    clim = pr["spread_climatology"].to_numpy()
    for name, col in SPREAD_MODELS:
        f = np.zeros(len(q)) if col is None else pr[col].to_numpy()
        f = np.where(np.isnan(f), clim, f)  # persistence is missing for a few rows
        mae = bootstrap_grouped(day, lambda ix: np.mean(np.abs(spread[ix] - f[ix])), n_boot=N_BOOT)
        dm = bootstrap_grouped(day, lambda ix: np.mean(np.abs(spread[ix] - f[ix])) - np.mean(np.abs(spread[ix] - clim[ix])), n_boot=N_BOOT)
        rmse = float(np.sqrt(np.mean((spread - f) ** 2)))
        r2 = 1 - np.mean((spread - f) ** 2) / np.mean((spread - clim) ** 2)
        rows.append({"model": name, "mae": mae[0], "mae_lo": mae[1], "mae_hi": mae[2],
                     "mae_minus_climatology": dm[0], "d_lo": dm[1], "d_hi": dm[2], "rmse": rmse,
                     "r2_vs_climatology": r2})
    size = pd.DataFrame(rows)
    by_year = []
    for year in sorted(q.year.unique()):
        m = (q.year == year).to_numpy()
        r = {"year": int(year), "share_short_pct": 100 * y[m].mean()}
        for name, col, _ in SIGN_MODELS:
            r[name] = auc(y[m], pr[col].to_numpy()[m])
        by_year.append(r)
    return {"sign": sign, "size": size, "sign_by_year": pd.DataFrame(by_year),
            "n_eval": pd.DataFrame([{"half_hours": int(ok.sum()), "days": int(len(np.unique(day))),
                                     "share_short_pct": 100 * y.mean()}])}


# --------------------------------------------------------------------------- price forecast
def price_forecasts(p: pd.DataFrame, X_am: pd.DataFrame) -> pd.DataFrame:
    d = p.settlement_date
    f = pd.DataFrame(index=p.index)
    f["naive_d2"] = X_am.mid_d2.to_numpy()
    f["naive_d7"] = X_am.mid_d7.to_numpy()
    lin_cols = [c for c in X_am.columns if not c.startswith("tod_")]
    f["ridge"], _ = M.walk_forward(d, X_am[lin_cols], p.mid, lambda: M.PerSlot(lambda: M.ridge(alpha=10.0)), kind="value")
    f["gbm"], _ = M.walk_forward(d, X_am, p.mid, M.gbm_regressor, kind="value")
    f.loc[~eval_rows(p), :] = np.nan
    return f


def score_price_forecasts(p: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    ok = eval_rows(p) & p.mid.notna() & f.notna().all(axis=1)
    q, g = p[ok], f[ok]
    day = (q.settlement_date - q.settlement_date.min()).dt.days.to_numpy()
    y = q.mid.to_numpy()
    rows = []
    ref = g["naive_d7"].to_numpy()
    for col in f.columns:
        v = g[col].to_numpy()
        for year in [None] + sorted(q.year.unique()):
            m = np.ones(len(q), bool) if year is None else (q.year == year).to_numpy()
            mae = bootstrap_grouped(day[m], lambda ix, v=v[m], yy=y[m]: np.mean(np.abs(yy[ix] - v[ix])), n_boot=N_BOOT)
            rel = bootstrap_grouped(day[m], lambda ix, v=v[m], yy=y[m], r=ref[m]: np.mean(np.abs(yy[ix] - v[ix])) / np.mean(np.abs(yy[ix] - r[ix])), n_boot=N_BOOT)
            rows.append({"forecast": col, "year": "all" if year is None else int(year), "mae": mae[0], "mae_lo": mae[1],
                         "mae_hi": mae[2], "rmae_vs_d7": rel[0], "rmae_lo": rel[1], "rmae_hi": rel[2],
                         "rmse": float(np.sqrt(np.mean((y[m] - v[m]) ** 2)))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- battery
def battery_days(p: pd.DataFrame, price_fc: pd.DataFrame, spread_pm: np.ndarray, b: Battery = Battery()) -> pd.DataFrame:
    """Daily revenue of each strategy (GBP for a 1 MW battery)."""
    q = p.assign(**{f"fc_{c}": price_fc[c] for c in price_fc.columns}, spread_pm_hat=spread_pm)
    q = q[eval_rows(q)]
    rows = []
    methods = []
    for day, g in q.groupby("settlement_date"):
        mid, sip = g.mid.to_numpy(), g.sip.to_numpy()
        if np.isnan(mid).any() or np.isnan(sip).any():
            continue
        r = {"settlement_date": day}
        best = dispatch(mid, b)
        r["da_perfect"] = best["revenue"]
        methods.append(best["method"])
        for c in price_fc.columns:
            fc = g[f"fc_{c}"].to_numpy()
            if np.isnan(fc).any():
                fc = np.where(np.isnan(fc), np.nanmean(fc), fc)
            r[f"da_{c}"] = settle(dispatch(fc, b), mid)
        imb = dispatch(sip, b)
        methods.append(imb["method"])
        r["imb_perfect"] = imb["revenue"]
        spread_hat = np.where(np.isnan(g.spread_pm_hat.to_numpy()), 0.0, g.spread_pm_hat.to_numpy())
        # the day-ahead schedule left to the imbalance price instead of traded at the index
        r["imb_da_schedule"] = settle(best, sip)
        # market index known after the auctions, plus the day-ahead spread forecast
        r["imb_dayahead"] = settle(dispatch(mid + spread_hat, b), sip)
        # fully ex ante: the 09:00 ridge price forecast plus the day-ahead spread forecast
        if "fc_ridge" in g:
            fc = g["fc_ridge"].to_numpy()
            fc = np.where(np.isnan(fc), np.nanmean(fc), fc)
            r["imb_ridge"] = settle(dispatch(fc + spread_hat, b), sip)
        r["da_perfect_cycles"] = best["cycles"]
        r["imb_perfect_cycles"] = imb["cycles"]
        rows.append(r)
    out = pd.DataFrame(rows)
    out.attrs["methods"] = pd.Series(methods).value_counts().to_dict()
    return out


def rolling_gate_closure(p: pd.DataFrame, spread_pm: np.ndarray, spread_gc: np.ndarray, b: Battery = Battery()) -> pd.DataFrame:
    """Imbalance-only battery re-planned at every gate closure.

    At the gate closure of each period the remaining day is re-optimised on
    expected imbalance prices: the market index plus the gate-closure spread
    forecast for the period being fixed, plus the day-ahead spread forecast for
    later periods. Only the first period's action is kept; it is settled at the
    realised imbalance price. The day starts and ends at the same state of charge.
    """
    from .battery import roll_day

    q = p.assign(s_pm=spread_pm, s_gc=spread_gc)
    q = q[eval_rows(q)]
    rows = []
    for day, g in q.groupby("settlement_date"):
        mid, sip = g.mid.to_numpy(), g.sip.to_numpy()
        if np.isnan(mid).any() or np.isnan(sip).any():
            continue
        s_pm = np.nan_to_num(g.s_pm.to_numpy())
        s_gc = np.nan_to_num(g.s_gc.to_numpy())
        rows.append({"settlement_date": day, "imb_gate_closure": roll_day(mid + s_gc, mid + s_pm, sip, b)})
    return pd.DataFrame(rows)


def battery_summary(days: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    days = days.copy()
    days["year"] = pd.to_datetime(days.settlement_date).dt.year
    rows = []
    for year in [None] + sorted(days.year.unique()):
        g = days if year is None else days[days.year == year]
        r = {"year": "all" if year is None else int(year), "days": len(g)}
        for c in cols:
            est, lo, hi = bootstrap_daily(g[c].to_numpy() * 365.25 / 1000, n_boot=N_BOOT)
            r[c], r[c + "_lo"], r[c + "_hi"] = est, lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def capture(days: pd.DataFrame, num: str, den: str) -> tuple[float, float, float]:
    a, b_ = days[num].to_numpy(), days[den].to_numpy()
    idx = np.arange(len(a))
    return bootstrap_grouped(idx, lambda ix: 100 * a[ix].sum() / b_[ix].sum(), n_boot=N_BOOT)
