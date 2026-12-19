import pytest
import numpy as np
from hedging import delta_hedge_pnl, HedgingBot

def test_hedgingbot_basic():
    bot = HedgingBot(cash=1000)
    bot.hedge(delta_t=0.5, S=100)
    assert bot.position == 0.5
    assert bot.cash == 1000 - 0.5 * 100

def test_hedgingbot_portfolio_value():
    bot = HedgingBot(cash=500)
    bot.hedge(delta_t=1.0, S=100)
    assert bot.portfolio_values(S=110) == 1.0 * 110 + 400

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
