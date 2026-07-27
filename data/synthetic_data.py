"""
Synthetic OHLCV generator — stands in for real NSE data during local/sandbox demos.

For the real pipeline, replace this module's output with actual NSE data, e.g.:

    import yfinance as yf
    df = yf.download("RELIANCE.NS", start="2015-01-01", end="2023-12-31")

The rest of the pipeline (features, env, models, training) is agnostic to the
data source — it only needs a DataFrame with columns [Open, High, Low, Close, Volume]
indexed by date.

We simulate multi-regime price paths (trending bull, choppy/mean-reverting,
and bear/crash regimes stitched together) via a jump-diffusion process, so the
resulting series has the kind of regime shifts real equity data exhibits —
useful for sanity-checking that the agent isn't just learning "always buy".
"""
import hashlib
import numpy as np
import pandas as pd


def _deterministic_ticker_seed(ticker: str) -> int:
    """Python's built-in hash() is randomized per-process for strings -- use a
    stable hash so the same ticker always maps to the same seed offset."""
    return int(hashlib.md5(ticker.encode()).hexdigest(), 16) % (2 ** 31)


def _regime_path(n_days: int, mu: float, sigma: float, jump_prob: float, jump_scale: float, seed: int) -> np.ndarray:
    """mu, sigma are ANNUALIZED drift/vol; converted to daily below (252 trading days/yr)."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0
    daily_mu = mu * dt
    daily_sigma = sigma * np.sqrt(dt)
    drift = daily_mu - 0.5 * daily_sigma ** 2
    diffusion = daily_sigma * rng.standard_normal(n_days)
    jumps = np.where(
        rng.random(n_days) < jump_prob,
        rng.normal(0, jump_scale, n_days),
        0.0,
    )
    log_returns = drift + diffusion + jumps
    return log_returns


def generate_ohlcv(
    ticker: str,
    n_days: int = 2250,
    start_price: float = 500.0,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Generates ~n_days of daily OHLCV data spanning three stitched regimes:
    bull (trending up, low vol), choppy (mean-reverting, medium vol),
    bear (trending down, high vol, fatter jump tails) — then a recovery leg —
    loosely mirroring the 2015-2020 / 2021 / 2022 bear / 2023 recovery
    structure of the real dataset in the paper.
    """
    rng_seed = _deterministic_ticker_seed(ticker) + seed
    segment_lengths = [int(n_days * 0.55), int(n_days * 0.15), int(n_days * 0.15)]
    segment_lengths.append(n_days - sum(segment_lengths))  # recovery leg absorbs remainder

    segments = [
        _regime_path(segment_lengths[0], mu=0.14, sigma=0.16, jump_prob=0.01, jump_scale=0.02, seed=rng_seed + 1),
        _regime_path(segment_lengths[1], mu=0.0, sigma=0.20, jump_prob=0.02, jump_scale=0.03, seed=rng_seed + 2),
        _regime_path(segment_lengths[2], mu=-0.25, sigma=0.30, jump_prob=0.04, jump_scale=0.05, seed=rng_seed + 3),
        _regime_path(segment_lengths[3], mu=0.20, sigma=0.18, jump_prob=0.015, jump_scale=0.02, seed=rng_seed + 4),
    ]
    log_returns = np.concatenate(segments)
    log_prices = np.log(start_price) + np.cumsum(log_returns)
    close = np.exp(log_prices)

    rng = np.random.default_rng(rng_seed + 99)
    intraday_range = close * rng.uniform(0.005, 0.025, size=n_days)
    high = close + intraday_range * rng.uniform(0.3, 1.0, size=n_days)
    low = close - intraday_range * rng.uniform(0.3, 1.0, size=n_days)
    open_ = low + (high - low) * rng.uniform(0.0, 1.0, size=n_days)
    volume = rng.lognormal(mean=14.0, sigma=0.4, size=n_days)

    dates = pd.bdate_range(start="2015-01-01", periods=n_days)
    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )
    df.index.name = "Date"
    return df


def generate_universe(tickers, n_days: int = 2250, seed: int = 0) -> dict:
    return {t: generate_ohlcv(t, n_days=n_days, seed=seed + i) for i, t in enumerate(tickers)}


if __name__ == "__main__":
    data = generate_universe(["DEMO_A", "DEMO_B"], n_days=2250)
    for ticker, df in data.items():
        print(ticker, df.shape, f"start={df['Close'].iloc[0]:.1f}", f"end={df['Close'].iloc[-1]:.1f}")
        df.to_csv(f"/tmp/{ticker}.csv")
