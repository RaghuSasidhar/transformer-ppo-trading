# Transformer-PPO Algorithmic Trading

Implementation of the hybrid Transformer encoder + PPO deep RL trading system
from *"AI-Driven Algorithmic Trading: A Hybrid Transformer–PPO Deep Reinforcement
Learning Framework for Financial Markets."*

This is a **working demo/prototype**: same architecture, reward function, and
two-phase training curriculum as the paper, but run on synthetic multi-regime
OHLCV data with a reduced training budget, so it runs in minutes instead of
hours. It's meant to prove the pipeline works end-to-end, not to reproduce the
paper's reported Sharpe 1.87 / 34.2% annualized return — that needs real 9-year
NSE data across all 10 equities and the full 500-epoch PPO run.

## Project structure

```
data/synthetic_data.py       Synthetic OHLCV generator (swap for real NSE data)
features/technical_indicators.py   23-dim feature engineering + rolling z-score norm
env/trading_env.py           Trading MDP + exact reward function from the paper
models/transformer_encoder.py    4-block Transformer encoder (8 heads, d_model=128)
models/ppo_agent.py          PPO actor-critic network + hyperparameters
training/pretrain.py         Phase 1: supervised pretraining (next-step direction)
training/train_ppo.py        Phase 2: PPO fine-tuning (GAE, clipped surrogate)
backtest/metrics.py          AR, Sharpe, Max Drawdown, Win Rate
baselines/buy_hold.py        Buy-and-Hold baseline
run_demo.py                  Runs the full pipeline end-to-end
plot_results.py              Runs the pipeline + saves an equity curve plot
```

## Quickstart

```bash
pip install -r requirements.txt
python run_demo.py        # text output only
python plot_results.py    # also saves equity_curve_demo.png
```

Runtime on CPU: ~5-8 minutes for the default demo budget (20 pretrain epochs,
20 PPO updates × 384 steps). On a Colab GPU this is much faster.

## Architecture (exactly as specified in the paper)

- **Input**: 30-day lookback window, 23-dim feature vector per timestep
  (5 raw OHLCV + 18 technical indicators: RSI-14, Stochastic %K/%D, Williams %R,
  momentum 5/10/20d, MACD signal/histogram, CCI-20, Bollinger bands, ATR-14, OBV,
  + SMA-20/EMA-20/ROC-10 to reconcile the paper's stated indicator count).
  Rolling 60-day z-score normalization, causal (no look-ahead).
- **Transformer encoder**: 4 blocks, 8-head self-attention (d_k=16, d_model=128),
  position-wise FFN (d_ff=256, GELU), Post-LN residuals, dropout 0.1, fixed
  sinusoidal positional encoding. Outputs a 128-dim context vector from the
  final timestep.
- **PPO actor-critic**: 2 FC layers × 256 units (ReLU) for both actor (softmax
  over Sell/Hold/Buy) and critic (scalar value), identical topology.
- **Reward**: `r(t) = log(P_t/P_{t-1})·a_{t-1} − λ_c·1[a_t≠a_{t-1}] − λ_d·max(0, DD_t−0.10)`
  with λ_c=0.001, λ_d=0.5.
- **Training**: PPO clip ε=0.2, entropy bonus 0.01, GAE λ=0.95, Adam lr=3e-4
  (encoder lr reduced to 1e-4 during Phase 2), batch size 64, 10 PPO epochs/rollout.
- **Two-phase curriculum**: Phase 1 supervised pretraining (BCE on next-step
  direction) grounds the encoder; Phase 2 end-to-end PPO fine-tuning aligns
  representations with the trading reward.

## Switching to real NSE data

Replace the data-loading call in `run_demo.py`:

```python
# instead of:
raw = generate_ohlcv(TICKER, n_days=N_DAYS, seed=SEED)

# use:
import yfinance as yf
raw = yf.download("RELIANCE.NS", start="2015-01-01", end="2023-12-31")
raw = raw.rename(columns={"Adj Close": "Close"})[["Open", "High", "Low", "Close", "Volume"]]
```

Everything downstream (`features/`, `env/`, `models/`, `training/`, `backtest/`)
is data-source agnostic and needs no changes. To reproduce the paper's full
setup: fetch all 10 NSE tickers (RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK,
WIPRO, HCLTECH, SBIN, BHARTIARTL, MARUTI), 2015-2023, and bump
`PRETRAIN_EPOCHS=50`, `PPO_UPDATES≈500` with `PPO_ROLLOUT_STEPS=2048` in
`run_demo.py`. You'll also want to loop training/backtesting per-stock and
average metrics, and implement the four baselines (ARIMA+RSI, Bi-LSTM
classifier, DQN) from `baselines/` — only Buy-and-Hold is included here.

## Known gaps vs. full reproduction

- Only Buy-and-Hold baseline is implemented; ARIMA+RSI, Bi-LSTM, and DQN
  baselines from Table I are stubs to be added.
- Single-asset training/backtest; the paper averages over 10 equities.
- No ablation harness yet (Table II: encoder pretraining on/off, MLP vs
  Transformer encoder, PPO vs REINFORCE, drawdown penalty on/off, lookback
  T=10 vs T=30) — the components are all swappable in this codebase, ablations
  just need to be scripted.
- Rollout collection steps the env one timestep at a time (not vectorized),
  which is the main runtime bottleneck at scale — consider vectorized envs
  (`SubprocVecEnv`-style) for the full 10-stock, 500-epoch run.
