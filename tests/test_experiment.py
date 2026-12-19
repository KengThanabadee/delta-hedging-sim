import numpy as np
import pytest
from hedging import PriceSimulator, GreeksEngine
from hedging.experiment import subsample, hedge_pnl, gamma_term, merton_call_price


def test_black_scholes_benchmark_and_parity():
    # Textbook value: S = K = 100, r = 5%, sigma = 20%, T = 1 -> call 10.4506
    call, put = GreeksEngine("call", 100, 0.05), GreeksEngine("put", 100, 0.05)
    c, p = call.price(100, 0.2, 1, 0), put.price(100, 0.2, 1, 0)
    assert abs(c - 10.4506) < 1e-4
    assert np.isclose(c - p, 100 - 100 * np.exp(-0.05))


def test_subsample_takes_every_kth_point():
    fine = np.arange(2 * 13).reshape(2, 13)
    coarse = subsample(fine, 4)
    assert np.array_equal(coarse, fine[:, ::3])
    with pytest.raises(ValueError):
        subsample(fine, 5)
    with pytest.raises(ValueError):
        subsample(fine, 0)


def test_hedge_pnl_does_not_depend_on_chunk_size():
    paths = PriceSimulator(100, 0.05, 0.2, 1, 41, 1_000, "GBM").simulate(seed=2)
    a = hedge_pnl(paths, 1, 110, 0.03, 0.2, 0.001, chunk=1_000)
    b = hedge_pnl(paths, 1, 110, 0.03, 0.2, 0.001, chunk=137)
    np.testing.assert_allclose(a, b)


def test_gamma_term_explains_fee_free_error():
    paths = PriceSimulator(100, 0.05, 0.2, 1, 253, 4_000, "GBM").simulate(seed=4)
    pnl = hedge_pnl(paths, 1, 110, 0.03, 0.2, 0.0)
    gt = gamma_term(paths, 1, 110, 0.03, 0.2)
    slope = np.polyfit(gt, pnl, 1)[0]
    assert np.corrcoef(pnl, gt)[0, 1] > 0.97 and abs(slope - 1) < 0.05


def test_merton_price_reduces_to_black_scholes_without_jumps():
    bs = GreeksEngine("call", 110, 0.03).price(100, 0.2, 1, 0)
    assert np.isclose(merton_call_price(100, 110, 0.03, 1, 0.2, 0.0, -0.1, 0.1), bs)


def test_merton_price_matches_monte_carlo():
    lam, mJ, sJ, sd, r = 1.0, -0.1, 0.1, np.sqrt(0.02), 0.03
    S_T = PriceSimulator(100, r, sd, 1, 2, 400_000, "Merton", lam, mJ, sJ).simulate(seed=9)[:, -1]
    disc = np.exp(-r) * np.maximum(S_T - 110, 0)
    se = disc.std() / np.sqrt(disc.size)
    assert abs(disc.mean() - merton_call_price(100, 110, r, 1, sd, lam, mJ, sJ)) < 4 * se
