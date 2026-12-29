import numpy as np
import pytest

from gbpower.battery import DT_H, Battery, dispatch, settle


def check_feasible(res, prices, b: Battery, tol=1e-6):
    c, d, s = res["charge"], res["discharge"], res["soc"]
    assert (c >= -tol).all() and (c <= b.power_mw + tol).all()
    assert (d >= -tol).all() and (d <= b.power_mw + tol).all()
    assert (s >= b.soc_min * b.energy_mwh - tol).all() and (s <= b.soc_max * b.energy_mwh + tol).all()
    prev = np.concatenate([[b.soc_start * b.energy_mwh], s[:-1]])
    np.testing.assert_allclose(s, prev + DT_H * (b.eta * c - d / b.eta), atol=1e-6)
    assert abs(s[-1] - b.soc_start * b.energy_mwh) < 1e-6
    assert DT_H * d.sum() / b.eta <= b.cycles_per_day * b.usable_mwh + 1e-6
    assert res["revenue"] == pytest.approx(DT_H * np.dot(prices, d - c), abs=1e-9)


def test_two_price_day_matches_hand_calculation():
    # 2 h at 10 then 2 h at 50; empty at both ends; 90 % each way (81 % round trip).
    # Charge 2 MWh from the grid (1.8 MWh stored), discharge 1.8 x 0.9 = 1.62 MWh:
    # revenue = 1.62 x 50 - 2 x 10 = 61.
    b = Battery(power_mw=1, energy_mwh=2, soc_min=0, soc_max=1, eta_rt=0.81, cycles_per_day=10, soc_start=0)
    prices = np.array([10.0] * 4 + [50.0] * 4)
    res = dispatch(prices, b)
    assert res["revenue"] == pytest.approx(61.0, abs=1e-6)
    check_feasible(res, prices, b)


def test_flat_prices_earn_nothing():
    b = Battery()
    prices = np.full(48, 73.0)
    res = dispatch(prices, b)
    assert res["revenue"] == pytest.approx(0.0, abs=1e-6)
    assert res["discharged_mwh"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("cycles,expected", [(1.0, 200.0), (1.5, 300.0), (2.0, 400.0)])
def test_cycle_limit(cycles, expected):
    # two identical spreads of 100 GBP/MWh, lossless, 2 MWh usable: each full cycle earns 200
    b = Battery(power_mw=1, energy_mwh=2, soc_min=0, soc_max=1, eta_rt=1.0, cycles_per_day=cycles, soc_start=0)
    prices = np.array(([0.0] * 4 + [100.0] * 4) * 2)
    res = dispatch(prices, b)
    assert res["revenue"] == pytest.approx(expected, abs=1e-6)
    check_feasible(res, prices, b)


def test_soc_limits_bind():
    # with 10-90 % limits only 1.6 MWh of a 2 MWh battery can be cycled
    b = Battery(power_mw=2, energy_mwh=2, soc_min=0.1, soc_max=0.9, eta_rt=1.0, cycles_per_day=5, soc_start=0.1)
    prices = np.array([0.0] * 4 + [100.0] * 4)
    res = dispatch(prices, b)
    assert res["revenue"] == pytest.approx(160.0, abs=1e-6)
    check_feasible(res, prices, b)


@pytest.mark.parametrize("seed", range(5))
def test_random_days_respect_every_constraint(seed):
    rng = np.random.default_rng(seed)
    b = Battery()
    n = [46, 48, 50, 48, 48][seed]
    prices = 60 + 40 * np.sin(np.linspace(0, 4 * np.pi, n)) + rng.normal(0, 25, n)
    res = dispatch(prices, b)
    check_feasible(res, prices, b)
    assert res["revenue"] >= 0  # doing nothing is feasible
    # a fixed schedule settled at its own prices reproduces the optimiser's revenue
    assert settle(res, prices) == pytest.approx(res["revenue"])


def test_negative_prices_never_charge_and_discharge_at_once():
    b = Battery()
    prices = np.array([-40.0] * 12 + [30.0] * 24 + [-80.0] * 12)
    exact = dispatch(prices, b, exclusive="auto")
    assert not ((exact["charge"] > 1e-7) & (exact["discharge"] > 1e-7)).any()
    check_feasible(exact, prices, b)
    # a run of negative prices and a loose cycle limit: the LP relaxation is paid
    # to burn energy by charging and discharging at once
    b2 = Battery(cycles_per_day=10)
    neg = np.concatenate([np.full(16, 40.0), -50.0 - 20.0 * np.sin(np.arange(8)), np.full(24, 45.0)])
    relaxed = dispatch(neg, b2, exclusive="never")
    assert ((relaxed["charge"] > 1e-7) & (relaxed["discharge"] > 1e-7)).any()
    exact2 = dispatch(neg, b2, exclusive="auto")
    assert exact2["method"] == "milp"
    assert not ((exact2["charge"] > 1e-7) & (exact2["discharge"] > 1e-7)).any()
    assert relaxed["revenue"] >= exact2["revenue"] - 1e-6
    check_feasible(exact2, neg, b2)
    always = dispatch(neg, b2, exclusive="always")
    assert always["revenue"] == pytest.approx(exact2["revenue"], abs=1e-6)


def test_netting_keeps_the_state_of_charge_path():
    from gbpower.battery import _net

    b = Battery()
    n = 4
    c = np.array([1.0, 0.5, 0.0, 0.2])
    d = np.array([0.5, 1.0, 0.3, 0.0])
    s = np.array([1.0, 1.0, 1.0, 1.0])
    x = _net(np.concatenate([c, d, s]), n, b)
    c2, d2 = x[:n], x[n : 2 * n]
    assert not ((c2 > 0) & (d2 > 0)).any()
    np.testing.assert_allclose(b.eta * c2 - d2 / b.eta, b.eta * c - d / b.eta)
    assert (c2 <= c + 1e-12).all() and (d2 <= d + 1e-12).all()


def test_rest_of_day_from_the_start_equals_the_whole_day():
    from gbpower.battery import dispatch_from

    rng = np.random.default_rng(3)
    b = Battery()
    prices = 60 + rng.normal(0, 30, 48)
    whole = dispatch(prices, b)
    rest = dispatch_from(prices, b, b.soc_start * b.energy_mwh, b.cycles_per_day * b.usable_mwh)
    assert rest["revenue"] == pytest.approx(whole["revenue"], abs=1e-6)


def test_re_planning_on_true_prices_earns_the_perfect_foresight_revenue():
    # Bellman consistency: re-optimising every half-hour on the true prices
    # must earn exactly what the day's single optimal schedule earns
    from gbpower.battery import roll_day

    rng = np.random.default_rng(11)
    b = Battery()
    for n in (46, 48, 50):
        prices = 70 + 35 * np.sin(np.linspace(0, 3 * np.pi, n)) + rng.normal(0, 15, n)
        assert roll_day(prices, prices, prices, b) == pytest.approx(dispatch(prices, b)["revenue"], abs=1e-5)


def test_better_information_never_hurts():
    rng = np.random.default_rng(7)
    b = Battery()
    actual = 70 + 30 * np.sin(np.linspace(0, 2 * np.pi, 48)) + rng.normal(0, 20, 48)
    forecast = actual + rng.normal(0, 30, 48)
    perfect = dispatch(actual, b)["revenue"]
    from_forecast = settle(dispatch(forecast, b), actual)
    assert perfect >= from_forecast - 1e-9
