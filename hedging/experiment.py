import numpy as np
from math import factorial

from hedging.hedger import delta_hedge_pnl
from hedging.pricing import GreeksEngine


def subsample(fine_paths, steps):
    """Coarser grid from the same paths (common random numbers).

    fine_paths has N + 1 columns (N steps). Taking every (N / steps)-th column
    gives exact GBM / Merton paths with `steps` rebalancing intervals, driven by
    the same random draws as every other grid.
    """
    N = fine_paths.shape[1] - 1
    if steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps}")
    if N % steps:
        raise ValueError(f"steps={steps} must divide the fine grid's {N} steps")
    return fine_paths[:, :: N // steps]


def hedge_pnl(paths, T, K, r, sigma_model, fee_rate, option_type="call", chunk=2_000):
    """Terminal P&L of a short option delta-hedged on the grid of `paths`.

    The hedger prices and hedges with Black-Scholes at volatility sigma_model.
    Paths are processed in chunks to keep memory bounded on fine grids.
    """
    n = paths.shape[1]
    t = np.linspace(0, T, n)
    greek = GreeksEngine(option_type, K, r)
    premium = greek.price(paths[0, 0], sigma_model, T, 0)
    out = []
    for i in range(0, paths.shape[0], chunk):
        p = paths[i:i + chunk]
        deltas = greek.compute_all_deltas(p, sigma_model, T, t)
        out.append(delta_hedge_pnl(p, deltas, premium, r, T, t, fee_rate, K, option_type))
    return np.concatenate(out)


def gamma_term(paths, T, K, r, sigma_model, option_type="call"):
    """Second-order (gamma) approximation of the fee-free hedging error.

    For each interval, 0.5 * Gamma * S^2 * (sigma^2 dt - (dS/S)^2), carried to T.
    Positive when the realised move is smaller than the model expects.
    """
    n = paths.shape[1]
    t = np.linspace(0, T, n)
    dt = T / (n - 1)
    greek = GreeksEngine(option_type, K, r)
    gam = greek.compute_all_gammas(paths, sigma_model, T, t)[:, :-1]
    S = paths[:, :-1]
    ret = np.diff(paths, axis=1) / S
    growth = np.exp(r * (T - t[1:]))
    return (0.5 * gam * S**2 * (sigma_model**2 * dt - ret**2) * growth).sum(axis=1)


def bootstrap_cvar(pnl, confidence=0.95, n_boot=1_000, seed=0):
    """Point CVaR and a 95% percentile bootstrap interval."""
    from hedging.risk import var_cvar
    rng = np.random.default_rng(seed)
    point = var_cvar(pnl, confidence)[1]
    boots = np.empty(n_boot)
    for b in range(n_boot):
        boots[b] = var_cvar(pnl[rng.integers(0, pnl.size, pnl.size)], confidence)[1]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi


def paired_bootstrap_cvar_diff(pnl_a, pnl_b, confidence=0.95, n_boot=2_000, seed=0):
    """CVaR(b) - CVaR(a) with a 95% interval, resampling path indices jointly.

    Use this when a and b come from the same paths (common random numbers):
    resampling the pairs keeps their correlation, which separate intervals ignore.
    """
    from hedging.risk import var_cvar
    rng = np.random.default_rng(seed)
    point = var_cvar(pnl_b, confidence)[1] - var_cvar(pnl_a, confidence)[1]
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, pnl_a.size, pnl_a.size)
        diffs[b] = var_cvar(pnl_b[idx], confidence)[1] - var_cvar(pnl_a[idx], confidence)[1]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, lo, hi


def merton_call_price(S0, K, r, T, sigma_diffusion, jump_intensity, jump_mean, jump_std, n_terms=60):
    """Merton (1976) price of a European call under lognormal jumps.

    A Poisson-weighted sum of Black-Scholes prices: given n jumps by T, the log
    price is normal with variance sigma^2 T + n jump_std^2 and an adjusted rate.
    """
    from hedging.pricing import GreeksEngine
    k = np.exp(jump_mean + 0.5 * jump_std**2) - 1
    lam_q = jump_intensity * (1 + k)
    price = 0.0
    for n in range(n_terms):
        weight = np.exp(-lam_q * T) * (lam_q * T) ** n / factorial(n)
        sigma_n = np.sqrt(sigma_diffusion**2 + n * jump_std**2 / T)
        r_n = r - jump_intensity * k + n * np.log(1 + k) / T
        price += weight * GreeksEngine("call", K, r_n).price(S0, sigma_n, T, 0)
    return price
