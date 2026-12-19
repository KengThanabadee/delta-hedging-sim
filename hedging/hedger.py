import numpy as np

class HedgingBot:
    def __init__(self, cash):
        self.cash = cash
        self.position = 0

    def hedge(self, delta_t, S):
        delta_need_to_adjust = delta_t - self.position
        self.cash += -delta_need_to_adjust * S
        self.position = delta_t

    def portfolio_values(self, S):
        return self.position * S + self.cash
    
def delta_hedge_pnl(paths, all_deltas, premium, r, T, t, fee_rate, K, option_type="call"):
    if paths.shape != all_deltas.shape:
        raise ValueError(f"paths and all_deltas must have the same shape, got {paths.shape} and {all_deltas.shape}")
    if fee_rate < 0:
        raise ValueError(f"fee_rate must be >= 0, got {fee_rate}")
    if option_type.lower() not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got '{option_type}'")

    # Cash-settled: the hedge is rebalanced at t_0, ..., t_{n-2} only.
    # At expiry (last column) there is nothing left to hedge, so the shares held
    # since t_{n-2} are sold once and the option payoff is paid in cash.
    holdings = all_deltas[:, :-1]                                  # shape (m, n-1)
    trade_prices = paths[:, :-1]
    delta_diff = np.diff(holdings, axis=1, prepend=0.0)            # first trade goes from 0 to delta_0
    cash_changes = -delta_diff * trade_prices
    cash_changes -= fee_rate * np.abs(delta_diff) * trade_prices
    growth = np.exp(r * (T - np.asarray(t)[:-1]))                  # carry each cash flow to T
    total_cash = premium * np.exp(r * T) + (cash_changes * growth).sum(axis=1)

    S_T = paths[:, -1]
    if option_type.lower() == "call":
        payoff = np.maximum(S_T - K, 0)
    else:
        payoff = np.maximum(K - S_T, 0)

    final_holding = holdings[:, -1]
    liquidation = final_holding * S_T - fee_rate * np.abs(final_holding) * S_T
    final_PnL = total_cash + liquidation - payoff
    return final_PnL
