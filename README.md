# delta-hedging-sim

Small Monte Carlo simulation code for trying out discrete delta hedging on a European option. It runs offline only. It does not connect to any exchange, trade, or place orders, and it is not an automated trading bot.

> **Current stage:** Monte Carlo simulation under GBM.

## What is in the repo

| Path | Purpose |
| --- | --- |
| `hedging/pricing.py` | `GreeksEngine`: Black-Scholes price, delta, gamma, vega for a European call or put |
| `hedging/simulator.py` | `PriceSimulator`: GBM path generator |
| `hedging/hedger.py` | `delta_hedge_pnl` (vectorised hedging P&L with fees) and `HedgingBot` (a small cash/position ledger; not used by the notebooks or `delta_hedge_pnl`) |
| `hedging/risk.py` | `var_cvar`: VaR and CVaR of a P&L array |
| `simulation.ipynb` | Monte Carlo delta-hedging experiments, plus an earlier gamma-hedging experiment |
| `tests/` | Unit tests for the `hedging` package |

## Method and assumptions

- The hedged position is a short European call or put, valued with Black-Scholes.
- The hedge is rebalanced at every time step of the supplied grid, not continuously.
- Transaction costs are a proportional fee on the traded notional of each hedge trade, including the final liquidation.
- Cash accrues at the constant risk-free rate `r`.
- Prices follow GBM with a real-world drift `mu`. GBM has no jumps and no volatility clustering, so tail results here are optimistic compared with real markets.
- The hedger uses the true, constant simulation volatility `sigma` to compute deltas and the premium. Volatility misspecification is not modelled.
- VaR and CVaR are computed on the distribution of terminal hedging P&L across paths. The "CVaR-adjusted premium" is the Black-Scholes premium plus CVaR.
- The rebalancing-frequency study varies the number of hedge points over a fixed one-year horizon (189 to 441 points) and plots CVaR 95%.
- The gamma-hedging section is an older experiment. Its own notes list its limitations, including a look-ahead gamma threshold. Treat it as exploratory.

## Run the project

Install the dependencies:

```bash
python -m pip install numpy scipy pandas matplotlib jupyter pytest
```

Run the test suite:

```bash
python -m pytest
```

Start Jupyter:

```bash
jupyter notebook
```

From Jupyter, open `simulation.ipynb`.

## Limitations

- Offline only: no live data feed, order execution, position management, or risk limits.
- Single underlying, constant risk-free rate, no dividends or funding rates, and no bid/ask spread or market impact beyond the proportional fee.
- Black-Scholes assumptions (constant volatility, lognormal prices) hold by construction in the simulation, so results say nothing about model misspecification.
