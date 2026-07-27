"""
Phase 2 -- RL Fine-Tuning (paper Sec. IV-D):
Full Transformer-PPO system trained end-to-end via PPO on the trading environment,
with a reduced learning rate on encoder params (1e-4) vs actor-critic (3e-4) to
preserve pretrained representations while still allowing adaptation.

Implements: rollout collection -> GAE(lambda=0.95) advantage estimation ->
clipped surrogate PPO objective (eps=0.2) + value loss + entropy bonus (coef=0.01),
10 epochs of minibatch SGD per rollout, batch size 64.
"""
import numpy as np
import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "models"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "env"))
from ppo_agent import PPO_HPARAMS  # noqa
from trading_env import TradingEnv  # noqa


def collect_rollout(env: TradingEnv, encoder, agent, rollout_steps: int, device="cpu"):
    obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []
    obs = env.reset()

    for _ in range(rollout_steps):
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)  # (1, T, 23)
        with torch.no_grad():
            context = encoder(obs_t)
            action, log_prob, _, value = agent.act(context)

        next_obs, reward, done, info = env.step(action.item())

        obs_buf.append(obs)
        act_buf.append(action.item())
        logp_buf.append(log_prob.item())
        val_buf.append(value.item())
        rew_buf.append(reward)
        done_buf.append(done)

        if done:
            obs = env.reset()
        else:
            obs = next_obs

    # bootstrap value for the final state
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        last_value = agent.forward(encoder(obs_t))[1].item()

    return dict(
        obs=np.array(obs_buf, dtype=np.float32),
        actions=np.array(act_buf, dtype=np.int64),
        log_probs=np.array(logp_buf, dtype=np.float32),
        values=np.array(val_buf, dtype=np.float32),
        rewards=np.array(rew_buf, dtype=np.float32),
        dones=np.array(done_buf, dtype=np.float32),
        last_value=last_value,
    )


def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    next_value = last_value
    for t in reversed(range(T)):
        next_non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        last_gae = delta + gamma * lam * next_non_terminal * last_gae
        advantages[t] = last_gae
        next_value = values[t]
    returns = advantages + values
    return advantages, returns


def ppo_update(encoder, agent, rollout, advantages, returns, optimizer,
                clip_eps=0.2, entropy_coef=0.01, value_coef=0.5,
                ppo_epochs=10, batch_size=64, device="cpu"):
    obs = torch.tensor(rollout["obs"], device=device)
    actions = torch.tensor(rollout["actions"], device=device)
    old_log_probs = torch.tensor(rollout["log_probs"], device=device)
    advantages_t = torch.tensor(advantages, device=device)
    returns_t = torch.tensor(returns, device=device)
    advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

    n = len(obs)
    stats = {"policy_loss": [], "value_loss": [], "entropy": []}

    for _ in range(ppo_epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i: i + batch_size]
            batch_obs = obs[idx]
            batch_actions = actions[idx]
            batch_old_logp = old_log_probs[idx]
            batch_adv = advantages_t[idx]
            batch_ret = returns_t[idx]

            context = encoder(batch_obs)
            new_log_probs, entropy, values = agent.evaluate_actions(context, batch_actions)

            ratio = torch.exp(new_log_probs - batch_old_logp)
            surr1 = ratio * batch_adv
            surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * batch_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = nn.functional.mse_loss(values, batch_ret)
            entropy_bonus = entropy.mean()

            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_bonus

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(agent.parameters()), max_norm=0.5
            )
            optimizer.step()

            stats["policy_loss"].append(policy_loss.item())
            stats["value_loss"].append(value_loss.item())
            stats["entropy"].append(entropy_bonus.item())

    return {k: float(np.mean(v)) for k, v in stats.items()}


def train_ppo(env, encoder, agent, n_updates=20, rollout_steps=512, device="cpu", verbose=True):
    """
    n_updates * rollout_steps ~= total env steps trained on. Paper trains 500
    "epochs" over 2048-step rollouts on ~9 years of daily data per stock; this
    demo uses shorter rollouts / fewer updates to fit sandbox compute budgets.
    """
    optimizer = torch.optim.Adam(
        [
            {"params": encoder.parameters(), "lr": PPO_HPARAMS["encoder_lr_finetune"]},
            {"params": agent.parameters(), "lr": PPO_HPARAMS["lr"]},
        ]
    )

    history = {"reward_mean": [], "policy_loss": [], "value_loss": [], "entropy": [], "final_equity": []}

    for update in range(n_updates):
        rollout = collect_rollout(env, encoder, agent, rollout_steps, device=device)
        advantages, returns = compute_gae(
            rollout["rewards"], rollout["values"], rollout["dones"], rollout["last_value"],
            gamma=PPO_HPARAMS["gamma"], lam=PPO_HPARAMS["gae_lambda"],
        )
        stats = ppo_update(
            encoder, agent, rollout, advantages, returns, optimizer,
            clip_eps=PPO_HPARAMS["clip_eps"], entropy_coef=PPO_HPARAMS["entropy_coef"],
            ppo_epochs=PPO_HPARAMS["ppo_epochs"], batch_size=PPO_HPARAMS["batch_size"],
            device=device,
        )

        history["reward_mean"].append(float(rollout["rewards"].mean()))
        history["policy_loss"].append(stats["policy_loss"])
        history["value_loss"].append(stats["value_loss"])
        history["entropy"].append(stats["entropy"])
        history["final_equity"].append(env.equity)

        if verbose:
            print(f"[ppo update {update+1:3d}/{n_updates}] mean_reward={rollout['rewards'].mean():.5f}  "
                  f"policy_loss={stats['policy_loss']:.4f}  value_loss={stats['value_loss']:.4f}  "
                  f"entropy={stats['entropy']:.3f}  equity={env.equity:.3f}")

    return history
