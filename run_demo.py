"""
End-to-end demo of the Transformer-PPO trading system from the paper
"AI-Driven Algorithmic Trading: A Hybrid Transformer-PPO Deep RL Framework".

Pipeline: synthetic OHLCV -> 23-dim feature engineering -> rolling z-score norm
-> Phase 1 supervised pretraining -> Phase 2 PPO fine-tuning -> backtest vs
Buy-and-Hold, with Sharpe / AR / MDD / Win Rate reported.

To run against real NSE data instead of synthetic data: replace the
`generate_ohlcv(...)` call below with a `yfinance` fetch, e.g.
    import yfinance as yf
    df = yf.download("RELIANCE.NS", start="2015-01-01", end="2023-12-31")
Everything downstream (features/, env/, models/, training/, backtest/) is
unchanged — the pipeline is data-source agnostic.
"""
import sys
import os
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "data"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "features"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "models"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "env"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "training"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backtest"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "baselines"))

from synthetic_data import generate_ohlcv
from technical_indicators import build_feature_matrix, FEATURE_COLUMNS
from transformer_encoder import TransformerEncoder, ForecastHead
from ppo_agent import ActorCritic
from trading_env import TradingEnv
from pretrain import build_supervised_windows, pretrain_encoder
from train_ppo import train_ppo
from metrics import summarize, print_summary
from buy_hold import buy_and_hold_equity_curve

SEED = 42
LOOKBACK = 30
TICKER = "DEMO_RELIANCE"
N_DAYS = 2250  # ~9 years of trading days, matching the paper's dataset span

# Demo-scale training budget (paper: 50 pretrain epochs, 500 PPO epochs x 2048-step rollouts)
PRETRAIN_EPOCHS = 20
PPO_UPDATES = 20
PPO_ROLLOUT_STEPS = 384


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}\n")

    # ---- 1. Data ----
    print("=" * 70)
    print("STEP 1: Generating synthetic OHLCV data (stand-in for NSE data)")
    print("=" * 70)
    raw = generate_ohlcv(TICKER, n_days=N_DAYS, seed=SEED)
    print(f"{TICKER}: {len(raw)} trading days, "
          f"price range [{raw['Close'].min():.1f}, {raw['Close'].max():.1f}]\n")

    # ---- 2. Features ----
    print("=" * 70)
    print("STEP 2: Feature engineering (23-dim: OHLCV + 18 indicators, rolling z-score)")
    print("=" * 70)
    feat_df = build_feature_matrix(raw)
    assert feat_df.shape[1] == 23
    print(f"feature matrix: {feat_df.shape}, columns: {FEATURE_COLUMNS}\n")

    features = feat_df.values
    prices = raw["Close"].values

    # Chronological split: 70% train / 15% val / 15% test (paper Sec. V-A)
    n = len(features)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    feat_train, price_train = features[:train_end], prices[:train_end]
    feat_val, price_val = features[train_end:val_end], prices[train_end:val_end]
    feat_test, price_test = features[val_end:], prices[val_end:]
    print(f"train: {len(feat_train)} days | val: {len(feat_val)} days | test: {len(feat_test)} days\n")

    # ---- 3. Build models ----
    encoder = TransformerEncoder(input_dim=23, d_model=128, n_heads=8, d_ff=256, n_blocks=4)
    forecast_head = ForecastHead(d_model=128)
    agent = ActorCritic(d_model=128, hidden=256)

    # ---- 4. Phase 1: Supervised pretraining ----
    print("=" * 70)
    print(f"STEP 3: Phase 1 -- Supervised pretraining ({PRETRAIN_EPOCHS} epochs)")
    print("=" * 70)
    X_train, y_train = build_supervised_windows(feat_train, price_train, lookback=LOOKBACK)
    X_val, y_val = build_supervised_windows(feat_val, price_val, lookback=LOOKBACK)
    pretrain_encoder(
        encoder, forecast_head, X_train, y_train, X_val, y_val,
        epochs=PRETRAIN_EPOCHS, batch_size=64, lr=3e-4, device=device,
    )
    print()

    # ---- 5. Phase 2: PPO fine-tuning ----
    print("=" * 70)
    print(f"STEP 4: Phase 2 -- PPO fine-tuning ({PPO_UPDATES} updates x {PPO_ROLLOUT_STEPS} steps)")
    print("=" * 70)
    train_env = TradingEnv(feat_train, price_train, lookback=LOOKBACK)
    train_ppo(
        train_env, encoder, agent,
        n_updates=PPO_UPDATES, rollout_steps=PPO_ROLLOUT_STEPS, device=device,
    )
    print()

    # ---- 6. Backtest on held-out test set ----
    print("=" * 70)
    print("STEP 5: Backtest on held-out test set")
    print("=" * 70)
    test_env = TradingEnv(feat_test, price_test, lookback=LOOKBACK)
    obs = test_env.reset()
    encoder.eval()
    agent.eval()
    with torch.no_grad():
        done = False
        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            context = encoder(obs_t)
            action, _, _, _ = agent.act(context, deterministic=True)
            obs, reward, done, info = test_env.step(action.item())

    model_result = summarize(
        test_env.equity_curve, trade_log=test_env.trade_log, prices=price_test,
        label="Transformer-PPO",
    )
    bh_curve = buy_and_hold_equity_curve(price_test, lookback=LOOKBACK)
    bh_result = summarize(bh_curve, label="Buy-and-Hold")

    print()
    print_summary(model_result)
    print_summary(bh_result)
    print()
    print(f"Trades executed by model: {len(test_env.trade_log)}")
    print("\nNote: this is a short demo run (synthetic data, reduced epochs) meant to")
    print("prove the pipeline works end-to-end -- not to reproduce the paper's reported")
    print("Sharpe 1.87 / AR 34.2%, which require real 9-year NSE data + full training budget.")

    return model_result, bh_result, test_env, bh_curve


if __name__ == "__main__":
    main()
