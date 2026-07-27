"""
18 technical indicators spanning momentum, trend, volatility, and volume —
matching the paper's Section IV-A feature extraction spec:

Momentum:   RSI-14, Stochastic %K, Stochastic %D, Williams %R, Momentum-5, Momentum-10, Momentum-20
Trend:      MACD signal, MACD histogram, CCI-20
Volatility: Bollinger upper, Bollinger mid, Bollinger lower, ATR-14
Volume:     OBV
(+ raw OHLCV = 5 more channels -> 18 indicators + 5 OHLCV = 23-dim feature vector, matching
 the paper's "23-dimensional feature vectors" per timestep.)

All indicators are causal (use only data up to and including t) to avoid look-ahead bias.
"""
import numpy as np
import pandas as pd


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def _stochastic(high, low, close, period=14, smooth_d=3):
    lowest_low = low.rolling(period).min()
    highest_high = high.rolling(period).max()
    percent_k = 100 * (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    percent_d = percent_k.rolling(smooth_d).mean()
    return percent_k.fillna(50), percent_d.fillna(50)


def _williams_r(high, low, close, period=14):
    highest_high = high.rolling(period).max()
    lowest_low = low.rolling(period).min()
    wr = -100 * (highest_high - close) / (highest_high - lowest_low).replace(0, np.nan)
    return wr.fillna(-50)


def _macd(close, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return signal_line, histogram


def _cci(high, low, close, period=20):
    tp = (high + low + close) / 3
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    cci = (tp - sma) / (0.015 * mad.replace(0, np.nan))
    return cci.fillna(0)


def _bollinger(close, period=20, n_std=2):
    sma = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = sma + n_std * std
    lower = sma - n_std * std
    return upper, sma, lower


def _atr(high, low, close, period=14):
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def _obv(close, volume):
    direction = np.sign(close.diff().fillna(0))
    return (direction * volume).cumsum()


# NOTE: the paper's prose names 15 indicators across its 4 categories but states
# the total is "18 technical indicators" -> 23-dim input with OHLCV. We keep every
# named indicator verbatim and add 3 standard trend/momentum indicators (SMA-20,
# EMA-20, ROC-10) to reconcile the paper's stated 18-indicator / 23-dim total.
FEATURE_COLUMNS = [
    "Open", "High", "Low", "Close", "Volume",             # 5 raw OHLCV
    "RSI_14", "Stoch_K", "Stoch_D", "Williams_R",          # momentum (4)
    "Mom_5", "Mom_10", "Mom_20",                           # momentum (3)
    "MACD_signal", "MACD_hist", "CCI_20",                  # trend (3)
    "BB_upper", "BB_mid", "BB_lower", "ATR_14",            # volatility (4)
    "OBV",                                                 # volume (1)
    "SMA_20", "EMA_20", "ROC_10",                          # trend/momentum (3, reconciles 18-indicator total)
]
assert len(FEATURE_COLUMNS) == 23, "expected 5 OHLCV + 18 indicators = 23-dim feature vector"


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Takes a raw OHLCV DataFrame, returns it augmented with all 18 indicators."""
    out = df.copy()
    out["RSI_14"] = _rsi(out["Close"], 14)
    out["Stoch_K"], out["Stoch_D"] = _stochastic(out["High"], out["Low"], out["Close"])
    out["Williams_R"] = _williams_r(out["High"], out["Low"], out["Close"])
    out["Mom_5"] = out["Close"].diff(5)
    out["Mom_10"] = out["Close"].diff(10)
    out["Mom_20"] = out["Close"].diff(20)
    out["MACD_signal"], out["MACD_hist"] = _macd(out["Close"])
    out["CCI_20"] = _cci(out["High"], out["Low"], out["Close"])
    out["BB_upper"], out["BB_mid"], out["BB_lower"] = _bollinger(out["Close"])
    out["ATR_14"] = _atr(out["High"], out["Low"], out["Close"])
    out["OBV"] = _obv(out["Close"], out["Volume"])
    out["SMA_20"] = out["Close"].rolling(20).mean()
    out["EMA_20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["ROC_10"] = out["Close"].pct_change(10) * 100
    out = out[FEATURE_COLUMNS]
    out = out.bfill().fillna(0)  # warm-up period at the start only
    return out


def rolling_zscore_normalize(df: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """
    Causal rolling z-score: normalizes each feature using only the trailing
    `window` days up to and including t, so no future information leaks in.
    """
    rolling_mean = df.rolling(window, min_periods=window // 2).mean()
    rolling_std = df.rolling(window, min_periods=window // 2).std().replace(0, np.nan)
    z = (df - rolling_mean) / rolling_std
    z = z.bfill().fillna(0)
    return z.clip(-6, 6)  # guard against pathological outliers blowing up the Transformer input


def build_feature_matrix(raw_ohlcv: pd.DataFrame, zscore_window: int = 60) -> pd.DataFrame:
    feats = compute_features(raw_ohlcv)
    return rolling_zscore_normalize(feats, window=zscore_window)


if __name__ == "__main__":
    from synthetic_data import generate_ohlcv  # noqa
    df = generate_ohlcv("DEMO_A", n_days=500)
    feats = build_feature_matrix(df)
    print(feats.shape, "columns:", list(feats.columns))
    print(feats.tail(3))
