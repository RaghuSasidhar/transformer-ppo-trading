"""Buy-and-Hold baseline: buy at the first available price, hold until the end."""
import numpy as np


def buy_and_hold_equity_curve(prices, lookback=30):
    prices = np.asarray(prices)[lookback:]  # align with the RL episode's start index
    return prices / prices[0]
