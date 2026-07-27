"""
Metrics per paper Sec. V-B: Annualized Return, Sharpe Ratio (risk-free=6% p.a.),
Maximum Drawdown, Win Rate (fraction of profitable closed trades).
"""
import numpy as np

TRADING_DAYS_PER_YEAR = 252
RISK_FREE_RATE = 0.06


def annualized_return(equity_curve):
    n_days = len(equity_curve) - 1
    total_return = equity_curve[-1] / equity_curve[0]
    years = n_days / TRADING_DAYS_PER_YEAR
    if years <= 0:
        return 0.0
    return total_return ** (1 / years) - 1


def sharpe_ratio(equity_curve, risk_free=RISK_FREE_RATE):
    equity_curve = np.asarray(equity_curve)
    daily_returns = np.diff(equity_curve) / equity_curve[:-1]
    daily_rf = (1 + risk_free) ** (1 / TRADING_DAYS_PER_YEAR) - 1
    excess = daily_returns - daily_rf
    if excess.std() == 0:
        return 0.0
    return (excess.mean() / excess.std()) * np.sqrt(TRADING_DAYS_PER_YEAR)


def max_drawdown(equity_curve):
    equity_curve = np.asarray(equity_curve)
    running_peak = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - running_peak) / running_peak
    return drawdowns.min()


def win_rate(trade_log, prices):
    """trade_log: list of (t, action, price) tuples logged whenever position changes."""
    if len(trade_log) < 2:
        return float("nan")
    wins, total = 0, 0
    for i in range(1, len(trade_log)):
        prev_t, prev_action, prev_price = trade_log[i - 1]
        t, action, price = trade_log[i]
        pnl_direction = 1 if prev_action == 2 else (-1 if prev_action == 0 else 0)
        if pnl_direction == 0:
            continue
        pnl = pnl_direction * (price - prev_price)
        total += 1
        if pnl > 0:
            wins += 1
    return wins / total if total > 0 else float("nan")


def summarize(equity_curve, trade_log=None, prices=None, label="strategy"):
    result = {
        "label": label,
        "annualized_return": annualized_return(equity_curve),
        "sharpe_ratio": sharpe_ratio(equity_curve),
        "max_drawdown": max_drawdown(equity_curve),
    }
    if trade_log is not None and prices is not None:
        result["win_rate"] = win_rate(trade_log, prices)
    return result


def print_summary(result):
    wr = f"{result['win_rate']*100:.1f}%" if "win_rate" in result and not np.isnan(result.get("win_rate", np.nan)) else "N/A"
    print(
        f"{result['label']:<20s}  "
        f"AR={result['annualized_return']*100:6.2f}%  "
        f"Sharpe={result['sharpe_ratio']:6.2f}  "
        f"MDD={result['max_drawdown']*100:6.2f}%  "
        f"WinRate={wr}"
    )
