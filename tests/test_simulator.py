import pytest
import numpy as np
from hedging import PriceSimulator

def test_simulate_shape():
    sim = PriceSimulator(S0=100, mu=0.1, sigma=0.2, T=1, n=10, m=3, model="GBM")
    S = sim.simulate(seed=42)
    assert S.shape == (3, 10)

def test_seed_reproducibility():
    sim1 = PriceSimulator(S0=100, mu=0.1, sigma=0.2, T=1, n=10, m=3, model="GBM")
    S1 = sim1.simulate(seed=42)
    sim2 = PriceSimulator(S0=100, mu=0.1, sigma=0.2, T=1, n=10, m=3, model="GBM")
    S2 = sim2.simulate(seed=42)
    assert np.array_equal(S1, S2)

def test_zero_jump_intensity_reproduces_gbm():
    gbm = PriceSimulator(100, 0.05, 0.2, 1, 50, 100, "GBM").simulate(seed=7)
    merton = PriceSimulator(100, 0.05, 0.2, 1, 50, 100, "Merton", jump_intensity=0.0,
                            jump_mean=-0.1, jump_std=0.1).simulate(seed=7)
    assert np.array_equal(gbm, merton)


def test_jump_drift_is_compensated():
    # E[S_T] = S0 * exp(mu * T) with or without jumps
    sim = PriceSimulator(100, 0.05, 0.15, 1, 13, 400_000, "Merton",
                         jump_intensity=2.0, jump_mean=-0.08, jump_std=0.1)
    S_T = sim.simulate(seed=3)[:, -1]
    se = S_T.std() / np.sqrt(S_T.size)
    assert abs(S_T.mean() - 100 * np.exp(0.05)) < 4 * se


def test_jumps_fatten_left_tail():
    n, m = 13, 200_000
    total_sigma = 0.2
    lam, mJ, sJ = 1.0, -0.1, 0.1
    diff_sigma = np.sqrt(total_sigma**2 - lam * (mJ**2 + sJ**2))
    gbm = PriceSimulator(100, 0.05, total_sigma, 1, n, m, "GBM").simulate(seed=0)
    jmp = PriceSimulator(100, 0.05, diff_sigma, 1, n, m, "Merton", lam, mJ, sJ).simulate(seed=0)
    r_gbm = np.diff(np.log(gbm), axis=1).ravel()
    r_jmp = np.diff(np.log(jmp), axis=1).ravel()
    kurt = lambda x: ((x - x.mean())**4).mean() / x.var()**2
    assert kurt(r_jmp) > kurt(r_gbm) + 1


def test_rejects_unknown_model_and_jumps_under_gbm():
    with pytest.raises(ValueError):
        PriceSimulator(100, 0.05, 0.2, 1, 10, 3, "Heston")
    with pytest.raises(ValueError):
        PriceSimulator(100, 0.05, 0.2, 1, 10, 3, "GBM", jump_intensity=1.0)
