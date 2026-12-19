import pytest
import numpy as np
from hedging import delta_hedge_pnl

def test_delta_hedge_pnl_shape_mismatch():
    paths = np.ones((3, 10))
    all_deltas = np.ones((3, 9))
    with pytest.raises(ValueError):
        delta_hedge_pnl(paths, all_deltas, premium=5, r=0.0, T=1, t=np.linspace(0, 1, 10), fee_rate=0.001, K=100)

def test_delta_hedge_pnl_negative_fee():
    paths = np.ones((3, 10))
    all_deltas = np.ones((3, 10))
    with pytest.raises(ValueError):
        delta_hedge_pnl(paths, all_deltas, premium=5, r=0.0, T=1, t=np.linspace(0, 1, 10), fee_rate=-0.001, K=100)

def test_delta_hedge_pnl_invalid_option_type():
    paths = np.ones((3, 10))
    all_deltas = np.ones((3, 10))
    with pytest.raises(ValueError):
        delta_hedge_pnl(paths, all_deltas, premium=5, r=0.0, T=1, t=np.linspace(0, 1, 10), fee_rate=0.001, K=100, option_type="future")


def _old_pnl_fee_free(paths, all_deltas, premium, r, T, t, K):
    """Original formula (rebalance to the expiry delta, then liquidate), with fee = 0."""
    delta_diff = np.hstack([all_deltas[:, 0:1], all_deltas[:, 1:] - all_deltas[:, :-1]])
    total_cash = premium * np.exp(r * T) + (-delta_diff * paths * np.exp(r * (T - t))).sum(axis=1)
    payoff = np.maximum(paths[:, -1] - K, 0)
    return total_cash + all_deltas[:, -1] * paths[:, -1] - payoff


def test_fee_free_pnl_unchanged_by_expiry_fix():
    # Rebalancing at expiry and selling at the same price earns nothing,
    # so with fee = 0 the cash-settled P&L must equal the original formula.
    from hedging import PriceSimulator, GreeksEngine
    T, n, K, r, sigma = 1.0, 53, 105, 0.03, 0.2
    paths = PriceSimulator(100, 0.05, sigma, T, n, 500, "GBM").simulate(seed=1)
    t = np.linspace(0, T, n)
    greek = GreeksEngine("call", K, r)
    deltas = greek.compute_all_deltas(paths, sigma, T, t)
    premium = greek.price(100, sigma, T, 0)
    new = delta_hedge_pnl(paths, deltas, premium, r, T, t, 0.0, K)
    old = _old_pnl_fee_free(paths, deltas, premium, r, T, t, K)
    np.testing.assert_allclose(new, old, atol=1e-10)


def test_expiry_fee_charged_once_on_shares_held():
    # One path, three grid points: trade at t0 and t1, liquidate at T.
    paths = np.array([[100.0, 110.0, 120.0]])
    deltas = np.array([[0.5, 0.4395, 1.0]])
    t = np.array([0.0, 0.5, 1.0])
    fee = 0.001
    with_fee = delta_hedge_pnl(paths, deltas, 5.0, 0.0, 1.0, t, fee, K=110)
    no_fee = delta_hedge_pnl(paths, deltas, 5.0, 0.0, 1.0, t, 0.0, K=110)
    expected_fees = fee * (0.5 * 100 + abs(0.4395 - 0.5) * 110 + 0.4395 * 120)
    assert np.isclose(no_fee - with_fee, expected_fees).all()


def test_expiry_fee_and_interest_with_positive_rate():
    # Same hand-built path, r > 0: each trade's cash is carried to T at exp(r (T - t_i)).
    paths = np.array([[100.0, 110.0, 120.0]])
    deltas = np.array([[0.5, 0.4395, 1.0]])
    t = np.array([0.0, 0.5, 1.0])
    r, fee, premium, K = 0.04, 0.001, 5.0, 110
    trades = [(0.5, 100.0, 0.0), (0.4395 - 0.5, 110.0, 0.5)]
    cash = premium * np.exp(r)
    for dq, price, ti in trades:
        cash += (-dq * price - fee * abs(dq) * price) * np.exp(r * (1.0 - ti))
    expected = cash + 0.4395 * 120 * (1 - fee) - max(120 - K, 0)
    got = delta_hedge_pnl(paths, deltas, premium, r, 1.0, t, fee, K)
    assert np.isclose(got[0], expected)


def test_call_and_put_hedges_satisfy_parity():
    # Fee-free short call minus short put = short forward, which a static hedge replicates exactly.
    from hedging import PriceSimulator, GreeksEngine
    T, n, K, r, sigma = 1.0, 30, 100, 0.04, 0.25
    paths = PriceSimulator(100, 0.07, sigma, T, n, 300, "GBM").simulate(seed=5)
    t = np.linspace(0, T, n)
    call, put = GreeksEngine("call", K, r), GreeksEngine("put", K, r)
    pnl_c = delta_hedge_pnl(paths, call.compute_all_deltas(paths, sigma, T, t), call.price(100, sigma, T, 0), r, T, t, 0.0, K, "call")
    pnl_p = delta_hedge_pnl(paths, put.compute_all_deltas(paths, sigma, T, t), put.price(100, sigma, T, 0), r, T, t, 0.0, K, "put")
    np.testing.assert_allclose(pnl_c, pnl_p, atol=1e-10)
