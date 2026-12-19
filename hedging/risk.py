import numpy as np

def var_cvar(pnl, confidence=0.95):
    """VaR and CVaR of a P&L sample, both reported as positive losses.

    VaR is the loss at the (1 - confidence) quantile of P&L; CVaR is the
    average loss over the outcomes at or beyond that quantile.
    """
    pnl = np.asarray(pnl, dtype=float)
    if pnl.size == 0:
        raise ValueError("pnl array is empty")
    if not (0 < confidence < 1):                         
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    VaR = -np.percentile(pnl, 100 * (1 - confidence))
    CVaR = -pnl[pnl <= -VaR].mean()
    return VaR, CVaR