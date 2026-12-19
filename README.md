# delta-hedging-sim

A Monte Carlo study of discrete delta hedging. It sells a European call, delta-hedges it with Black-Scholes deltas on a discrete grid, and measures the terminal hedging P&L. Because the true price process is known, each result can be checked against theory. It then breaks the model's assumptions one at a time: transaction costs, a wrong volatility, and price jumps.

It runs offline only. It does not connect to any exchange, trade, or place orders.

## Results

![Hedging error and tail loss vs rebalancing frequency](figures/hedging_vs_rebalancing.png)

Short 1-year call, $S_0 = 100$, $K = 110$, $r = 3\%$, $\sigma = 20\%$, 10,000 paths, the same random paths on every grid (common random numbers). Numbers are from `simulation.ipynb`.

| Rebalancing steps per year | 12 | 252 | 2520 |
| --- | --- | --- | --- |
| SD of P&L, correct model, no fees | 2.038 | 0.462 | 0.148 |
| SD of P&L, hedger σ = 0.18, no fees | 2.080 | 0.593 | 0.401 |
| SD of P&L, jumps, no fees | 3.305 | 3.010 | 3.006 |
| CVaR 95%, correct model, no fees | 4.996 | 1.083 | 0.345 |
| CVaR 95%, correct model, 10 bp fees | 5.278 | 1.982 | 3.187 |

What the numbers show:

1. **Correct model, no fees: the error shrinks like $1/\sqrt{\text{steps}}$.** The fitted log-log slope is −0.491 (theory: −0.5). The second-order gamma term, $\tfrac12 \Gamma S^2(\sigma^2\Delta t - (\Delta S/S)^2)$ summed over steps and carried to expiry at the risk-free rate, has a correlation with the P&L that rises from 0.952 at 12 steps to 0.997 at 2,520, so the remaining error is almost entirely gamma (curvature) error.
2. **Fees create an optimal rebalancing frequency.** With a 10 bp fee, CVaR 95% is lowest at 252 steps a year (1.98, bootstrap 95% CI 1.94 to 2.03). At 504 steps it is 0.042 higher; a paired bootstrap on the same paths puts that difference at +0.002 to +0.081, so the minimum is statistically at 252 but economically flat (about 2%). With more trading it rises to 3.19 at 2,520 steps. Without fees it keeps falling, to 0.35.
3. **A wrong volatility puts a floor under the error.** When the hedger uses σ = 0.18 or 0.22 on the same paths, the SD stops following $1/\sqrt{\text{steps}}$. Between 1,260 and 2,520 steps it falls only from 0.43 to 0.40 (σ = 0.18) and from 0.39 to 0.36 (σ = 0.22), against 0.205 to 0.148 with the correct σ. More frequent hedging cannot remove an error that comes from the model rather than from the grid.

   Panel B mixes two effects for these curves. First, the premium: σ = 0.22 charges 0.805 more (at expiry) and σ = 0.18 charges 0.797 less. Second, fees: after removing the premium difference, the σ = 0.22 hedger with 10 bp fees still has a lower CVaR 95% than the correct-σ hedger (1.59 vs 1.98 at 252 steps) and a lower SD at 2,520 steps (0.365 vs 0.741). This is consistent with a known effect: a higher hedging volatility gives a smoother delta, so the hedge trades less and pays less in fees.
4. **Jumps dominate the tail.** With Merton jumps, the SD stays near 3.0 from 126 to 2,520 steps, and CVaR 95% stays between about 8.4 and 8.9 without fees. A delta hedge cannot react to a jump, so rebalancing more often does not help. The jumps are skewed downward, so the fair Merton price of this out-of-the-money call is 4.79, below the Black-Scholes premium of 5.29; that overcharge (+0.52 at expiry) is why the raw mean P&L is +0.51. Priced at the Merton value, the P&L at 252 steps without fees has mean −0.004 and median +0.95, but a 5th percentile of −6.09, a 1st percentile of −10.46 and CVaR 95% of 8.94: small steady gains with occasional large losses, the profile of a short-gamma position.

## Method and assumptions

- The position is a short European call, priced and hedged with Black-Scholes. The premium is received at $t = 0$.
- The hedge is rebalanced at every grid point except expiry. The option is cash-settled: at expiry the shares held since the last rebalance are sold once, and the payoff is paid in cash.
- Transaction costs are a proportional fee on the traded notional of every hedge trade and of the final sale.
- Cash accrues at the constant risk-free rate `r`. P&L is measured at expiry.
- Prices follow GBM with a real-world drift `mu = 5%`, or Merton jump-diffusion in the jump scenario.
- **Common random numbers:** paths are simulated once on 2,520 steps (10 per trading day) and each coarser grid takes every $k$-th point. Each grid is still an exact sample of the process, and differences between grids are not caused by fresh random draws.
- **Wrong volatility:** the hedger uses σ = 0.18 or 0.22 for both the premium and the deltas, while paths have σ = 0.20.
- **Jumps:** on average 1 jump a year, log-jump size $N(-0.10, 0.10^2)$, diffusion volatility $\sqrt{0.04 - 0.02} \approx 0.141$. The annual log-return variance matches σ = 0.20, and the hedger uses Black-Scholes with σ = 0.20 for both premium and deltas. The notebook also computes the fair Merton (1976) price, to separate the pricing gap from the hedging error. The jump parameters are illustrative, not calibrated to any market.
- VaR and CVaR are computed on the terminal P&L across paths and reported as positive losses. CVaR intervals are 95% percentile bootstrap intervals (1,000 resamples). Differences between grids use a paired bootstrap that resamples the same paths for both grids, which keeps the correlation from common random numbers. The "CVaR-adjusted premium" in the notebook is the Black-Scholes premium plus CVaR discounted to $t = 0$.
- Seeds are fixed so the figure is reproducible.
- The gamma-hedging section of the notebook is an older experiment. Its own notes list its limitations, including a look-ahead gamma threshold. Treat it as exploratory.

## What is in the repo

| Path | Purpose |
| --- | --- |
| `hedging/pricing.py` | `GreeksEngine`: Black-Scholes price, delta, gamma, vega for a European call or put |
| `hedging/simulator.py` | `PriceSimulator`: GBM path generator, with optional Merton jumps |
| `hedging/hedger.py` | `delta_hedge_pnl`: vectorised terminal P&L of a delta-hedged short option, with fees |
| `hedging/risk.py` | `var_cvar`: VaR and CVaR of a P&L array |
| `hedging/experiment.py` | Helpers for the study: grid subsampling, chunked P&L, gamma-term approximation, bootstrap and paired-bootstrap CVaR, Merton call price |
| `simulation.ipynb` | All experiments and the figure |
| `figures/` | Saved figure used in this README |
| `tests/` | Unit tests for the `hedging` package |

## Run the project

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the test suite:

```bash
python -m pytest
```

Re-run the notebook from a fresh kernel (about 30 seconds) and regenerate the figure:

```bash
jupyter nbconvert --to notebook --execute --inplace simulation.ipynb
```

## Limitations

- Simulation only: no market data, no implied volatility surface, no live trading.
- Single underlying, constant risk-free rate, no dividends or funding rates, and no bid/ask spread or market impact beyond the proportional fee.
- Volatility is constant within each scenario. Stochastic volatility and volatility clustering are not modelled.
- The jump scenario uses one illustrative parameter set. Its tail numbers depend on that choice.
