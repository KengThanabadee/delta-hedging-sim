import numpy as np

from hedging.hedger import delta_hedge_pnl
from hedging.pricing import GreeksEngine


def subsample(fine_paths, steps):
    """Coarser grid from the same paths (common random numbers).

    fine_paths has N + 1 columns (N steps). Taking every (N / steps)-th column
    gives exact GBM / Merton paths with `steps` rebalancing intervals, driven by
    the same random draws as every other grid.
    """
    N = fine_paths.shape[1] - 1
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


def bootstrap_cvar(pnl, confidence=0.95, n_boot=300, seed=0):
    """Point CVaR and a 95% percentile bootstrap interval."""
    from hedging.risk import var_cvar
    rng = np.random.default_rng(seed)
    point = var_cvar(pnl, confidence)[1]
    boots = np.empty(n_boot)
    for b in range(n_boot):
        boots[b] = var_cvar(pnl[rng.integers(0, pnl.size, pnl.size)], confidence)[1]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi
