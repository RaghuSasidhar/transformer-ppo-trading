import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_demo import main

if __name__ == "__main__":
    model_result, bh_result, test_env, bh_curve = main()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(test_env.equity_curve, label="Transformer-PPO", linewidth=1.8, color="#2563eb")
    ax.plot(bh_curve, label="Buy-and-Hold", linewidth=1.8, color="#9ca3af", linestyle="--")
    ax.set_title("Test-set equity curve: Transformer-PPO vs Buy-and-Hold (demo run)")
    ax.set_xlabel("Trading day (test period)")
    ax.set_ylabel("Equity (normalized, start=1.0)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("/mnt/user-data/outputs/equity_curve_demo.png", dpi=150)
    print("\nSaved plot to /mnt/user-data/outputs/equity_curve_demo.png")
