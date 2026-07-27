"""
PPO actor-critic — paper Sec. IV-C:
  - Actor: 2 FC layers (256 units, ReLU), Softmax over {Sell, Hold, Buy} -> pi_theta(a|c_t)
  - Critic: identical topology, scalar output -> V_phi(c_t)
  - Hyperparams: eps=0.2 (PPO clip), entropy bonus=0.01, GAE lambda=0.95,
    lr=3e-4 (Adam), batch size=64, 10 PPO epochs per 2048-step rollout.

The Transformer encoder (models/transformer_encoder.py) sits upstream and produces
the 128-dim context vector c_t that both heads consume — encoder + actor + critic
are trained jointly (same gradient flow), per the paper's end-to-end design.
"""
import torch
import torch.nn as nn

N_ACTIONS = 3  # Sell, Hold, Buy


class ActorCritic(nn.Module):
    def __init__(self, d_model=128, hidden=256, n_actions=N_ACTIONS):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(d_model, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(d_model, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, context_vec):
        logits = self.actor(context_vec)
        value = self.critic(context_vec).squeeze(-1)
        return logits, value

    def act(self, context_vec, deterministic=False):
        logits, value = self.forward(context_vec)
        dist = torch.distributions.Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value

    def evaluate_actions(self, context_vec, actions):
        logits, value = self.forward(context_vec)
        dist = torch.distributions.Categorical(logits=logits)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value


# PPO hyperparameters, exactly as specified in the paper
PPO_HPARAMS = dict(
    clip_eps=0.2,
    entropy_coef=0.01,
    gae_lambda=0.95,
    gamma=0.99,          # not stated explicitly in the excerpt; standard PPO default
    lr=3e-4,
    batch_size=64,
    ppo_epochs=10,
    rollout_steps=2048,
    encoder_lr_finetune=1e-4,  # reduced encoder LR during Phase 2 RL fine-tuning
)

if __name__ == "__main__":
    net = ActorCritic()
    c = torch.randn(4, 128)
    action, log_prob, entropy, value = net.act(c)
    print("action:", action, "value:", value)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"actor-critic params: {n_params:,}")
