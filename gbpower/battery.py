"""Battery dispatch as a linear programme solved by HiGHS (scipy).

Per half-hour t the battery charges c_t and discharges d_t (MW at the grid side)
and ends the period with stored energy s_t (MWh):

    maximise    sum_t  dt * p_t * (d_t - c_t)
    subject to  s_t = s_{t-1} + dt * (eta * c_t - d_t / eta),   s_{-1} = s_start
                0 <= c_t, d_t <= P,     E * soc_min <= s_t <= E * soc_max
                sum_t dt * d_t / eta <= cycles * E * (soc_max - soc_min)
                s_{T-1} = s_start

with eta = sqrt(round-trip efficiency). When prices are negative the LP can gain
by charging and discharging at once (burning energy in the losses), which a real
battery cannot do; on such days the problem is re-solved as a mixed-integer
programme with one binary per period that forbids it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

DT_H = 0.5


@dataclass(frozen=True)
class Battery:
    power_mw: float = 1.0
    energy_mwh: float = 2.0
    soc_min: float = 0.05
    soc_max: float = 0.95
    eta_rt: float = 0.88
    cycles_per_day: float = 1.0
    soc_start: float = 0.5

    @property
    def eta(self) -> float:
        return float(np.sqrt(self.eta_rt))

    @property
    def usable_mwh(self) -> float:
        return self.energy_mwh * (self.soc_max - self.soc_min)


@lru_cache(maxsize=64)
def _structure(n: int, b: Battery):
    """Constraint matrices for n periods (cached: only the prices change day to day)."""
    eta = b.eta
    i = np.arange(n)
    # equality: s_t - s_{t-1} - dt*eta*c_t + dt*d_t/eta = 0 (t>0); = s_start (t=0)
    rows = np.concatenate([i, i, i, i[1:]])
    cols = np.concatenate([i, n + i, 2 * n + i, 2 * n + i[1:] - 1])
    vals = np.concatenate([np.full(n, -DT_H * eta), np.full(n, DT_H / eta), np.ones(n), -np.ones(n - 1)])
    a_eq = sp.csr_array((vals, (rows, cols)), shape=(n + 1, 3 * n)).tolil()
    a_eq[n, 3 * n - 1] = 1.0  # terminal state of charge
    a_eq = sp.csr_array(a_eq)
    s0 = b.soc_start * b.energy_mwh
    b_eq = np.zeros(n + 1)
    b_eq[0] = s0
    b_eq[n] = s0
    # cycle limit on energy drawn from storage
    a_ub = sp.csr_array((np.full(n, DT_H / eta), (np.zeros(n, int), n + i)), shape=(1, 3 * n))
    b_ub = np.array([b.cycles_per_day * b.usable_mwh])
    lo = np.concatenate([np.zeros(2 * n), np.full(n, b.soc_min * b.energy_mwh)])
    hi = np.concatenate([np.full(2 * n, b.power_mw), np.full(n, b.soc_max * b.energy_mwh)])
    return a_eq, b_eq, a_ub, b_ub, lo, hi


def _milp(prices: np.ndarray, b: Battery, b_eq=None, b_ub=None):
    n = len(prices)
    a_eq, b_eq0, a_ub, b_ub0, lo, hi = _structure(n, b)
    b_eq = b_eq0 if b_eq is None else b_eq
    b_ub = b_ub0 if b_ub is None else b_ub
    # extra binaries u_t: c_t <= P u_t and d_t <= P (1 - u_t)
    z = sp.csr_array((a_eq.shape[0], n))
    a_eq2 = sp.hstack([a_eq, z]).tocsr()
    a_ub2 = sp.hstack([a_ub, sp.csr_array((1, n))]).tocsr()
    i = np.arange(n)
    excl = sp.csr_array(
        (
            np.concatenate([np.ones(n), -b.power_mw * np.ones(n), np.ones(n), b.power_mw * np.ones(n)]),
            (np.concatenate([i, i, n + i, n + i]), np.concatenate([i, 3 * n + i, n + i, 3 * n + i])),
        ),
        shape=(2 * n, 4 * n),
    )
    excl_hi = np.concatenate([np.zeros(n), np.full(n, b.power_mw)])
    cost = np.concatenate([DT_H * prices, -DT_H * prices, np.zeros(n), np.zeros(n)])
    res = milp(
        cost,
        constraints=[
            LinearConstraint(a_eq2, b_eq, b_eq),
            LinearConstraint(a_ub2, -np.inf, b_ub),
            LinearConstraint(excl, -np.inf, excl_hi),
        ],
        bounds=Bounds(np.concatenate([lo, np.zeros(n)]), np.concatenate([hi, np.ones(n)])),
        integrality=np.concatenate([np.zeros(3 * n), np.ones(n)]),
        options={"mip_rel_gap": 1e-6, "time_limit": MILP_TIME_LIMIT_S},
    )
    if res.x is None:
        return None, "milp_failed"
    return res.x[: 3 * n], ("milp" if res.status == 0 else "milp_time_limit")


MILP_TIME_LIMIT_S = 20.0


def _net(x: np.ndarray, n: int, b: Battery) -> np.ndarray:
    """Turn simultaneous charge and discharge into one of the two, keeping every
    state of charge unchanged: feasible for the exclusive problem, not always optimal."""
    c, d, s = x[:n].copy(), x[n : 2 * n].copy(), x[2 * n :]
    ds = DT_H * (b.eta * c - d / b.eta)
    both = (c > 1e-7) & (d > 1e-7)
    up = both & (ds >= 0)
    dn = both & (ds < 0)
    c[up], d[up] = ds[up] / (DT_H * b.eta), 0.0
    d[dn], c[dn] = -ds[dn] * b.eta / DT_H, 0.0
    return np.concatenate([c, d, s])


def dispatch(prices, b: Battery = Battery(), exclusive: str = "auto") -> dict:
    """Optimal schedule for one day of half-hourly prices (GBP/MWh).

    exclusive: "auto" (LP, re-solved as a MILP if it charges and discharges at
    once), "always" (MILP) or "never" (the LP relaxation). The result's "method"
    says which solution was used: "lp", "milp", "milp_time_limit" (best found
    within the time limit) or "netted" (the LP solution made exclusive by netting).
    """
    return _solve(prices, b, None, None, exclusive)


def dispatch_from(prices, b: Battery, soc0_mwh: float, budget_mwh: float, exclusive: str = "auto") -> dict:
    """As ``dispatch`` for the rest of a day: start from ``soc0_mwh`` with ``budget_mwh``
    of the day's discharge allowance (energy drawn from storage) left; the day still
    ends at the starting state of charge."""
    n = len(prices)
    b_eq = np.zeros(n + 1)
    b_eq[0] = soc0_mwh
    b_eq[n] = b.soc_start * b.energy_mwh
    return _solve(prices, b, b_eq, np.array([max(budget_mwh, 0.0)]), exclusive)


def _solve(prices, b: Battery, b_eq_override, b_ub_override, exclusive: str) -> dict:
    p = np.asarray(prices, dtype=float)
    if np.isnan(p).any():
        raise ValueError("prices contain NaN")
    n = len(p)
    a_eq, b_eq, a_ub, b_ub, lo, hi = _structure(n, b)
    if b_eq_override is not None:
        b_eq = b_eq_override
    if b_ub_override is not None:
        b_ub = b_ub_override
    cost = np.concatenate([DT_H * p, -DT_H * p, np.zeros(n)])
    res = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=np.column_stack([lo, hi]), method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    x, method = res.x, "lp"
    lp_bound = float(-res.fun)
    both = (x[:n] > 1e-7) & (x[n : 2 * n] > 1e-7)
    if exclusive == "always" or (exclusive == "auto" and both.any()):
        xm, method = _milp(p, b, b_eq, b_ub)
        x = xm if xm is not None else _net(x, n, b)
        if xm is None:
            method = "netted"
        elif method == "milp_time_limit":
            xn = _net(res.x, n, b)
            if DT_H * np.dot(p, xn[n : 2 * n] - xn[:n]) > DT_H * np.dot(p, x[n : 2 * n] - x[:n]):
                x, method = xn, "netted"
    c, d, s = x[:n], x[n : 2 * n], x[2 * n :]
    c = np.where(c < 1e-9, 0.0, c)
    d = np.where(d < 1e-9, 0.0, d)
    return {
        "charge": c,
        "discharge": d,
        "soc": s,
        "revenue": float(DT_H * np.dot(p, d - c)),
        "lp_bound": lp_bound,
        "discharged_mwh": float(DT_H * d.sum()),
        "cycles": float(DT_H * d.sum() / b.eta / b.usable_mwh),
        "milp": method != "lp",
        "method": method,
    }


def roll_day(now_price, later_price, realised, b: Battery = Battery()) -> float:
    """Re-plan at every period: at step k the remaining day is optimised on
    ``later_price[k:]`` with the first entry replaced by ``now_price[k]``; only
    period k's action is kept and settled at ``realised[k]``. Returns the revenue."""
    now_price, later_price, realised = (np.asarray(a, dtype=float) for a in (now_price, later_price, realised))
    n = len(realised)
    soc = b.soc_start * b.energy_mwh
    used = 0.0
    revenue = 0.0
    total = b.cycles_per_day * b.usable_mwh
    for k in range(n):
        hat = later_price[k:].copy()
        hat[0] = now_price[k]
        plan = dispatch_from(hat, b, soc, total - used)
        c, d = plan["charge"][0], plan["discharge"][0]
        soc = soc + DT_H * (b.eta * c - d / b.eta)
        used += DT_H * d / b.eta
        revenue += DT_H * realised[k] * (d - c)
    return float(revenue)


def settle(schedule: dict, prices) -> float:
    """Revenue of a fixed schedule at other (realised) prices."""
    p = np.asarray(prices, dtype=float)
    return float(DT_H * np.dot(p, schedule["discharge"] - schedule["charge"]))
