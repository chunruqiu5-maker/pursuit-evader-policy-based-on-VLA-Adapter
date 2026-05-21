#!/usr/bin/env python3
"""
Training launcher for VLA Adapter teacher policy on Isaac Gym pursuit-evasion env.
Cleans sys.argv to avoid argparse conflict with legged_gym's built-in argument parser.

CRITICAL: isaacgym must be imported before any module that imports torch.
"""
import sys
import os

# ── Clean sys.argv BEFORE any imports ───────────────────────────────
# legged_gym's task_registry has its own argparse that conflicts.
_argv_passthrough = list(sys.argv[1:])  # save
sys.argv = [sys.argv[0]]

# ── Parse OUR arguments ─────────────────────────────────────────────
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--env', type=str, default='pursuit_evasion_game')
parser.add_argument('--steps', type=int, default=200000)
parser.add_argument('--rollout-length', type=int, default=200)
parser.add_argument('--save-dir', type=str, default='/root/autodl-tmp/checkpoints_teacher')
parser.add_argument('--check-interval', type=int, default=200)
parser.add_argument('--patience', type=int, default=10)
parser.add_argument('--num-envs', type=int, default=256)
parser.add_argument('--headless', action='store_true', default=True)
parser.add_argument('--no-headless', action='store_true', default=False)
parser.add_argument('--lr', type=float, default=0.0003)
parser.add_argument('--gamma', type=float, default=0.99)
parser.add_argument('--lam', type=float, default=0.95)
parser.add_argument('--clip-eps', type=float, default=0.2)
parser.add_argument('--k-epochs', type=int, default=5)
parser.add_argument('--update-batch-size', type=int, default=128)

args = parser.parse_args(_argv_passthrough)

# ── Import isaacgym FIRST, before torch ─────────────────────────────
from isaacgym import gymapi, gymutil, gymtorch  # noqa: E402

# ── Now we can import torch and everything else ─────────────────────
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from train.pursuit_evasion_env import PursuitEvasionGymWrapper
from train.train_teacher import PPOAgent, rollout, compute_returns_and_advantages

# ── Config ───────────────────────────────────────────────────────────
class Cfg:
    pass

cfg = Cfg()
cfg.env = args.env
cfg.total_steps = args.steps
cfg.rollout_length = args.rollout_length
cfg.lr = args.lr
cfg.clip_eps = args.clip_eps
cfg.k_epochs = args.k_epochs
cfg.action_dim = 7  # overridden below
cfg.policy_dim = 512
cfg.img_dim = 512
cfg.txt_dim = 512
cfg.future_state_dim = 6  # overridden below
cfg.future_steps = 8  # overridden below
cfg.value_coef = 1.0
cfg.ent_coef = 0.01
cfg.update_batch_size = args.update_batch_size
cfg.gamma = args.gamma
cfg.lam = args.lam
cfg.max_grad_norm = 1.0
cfg.check_interval = args.check_interval
cfg.patience = args.patience

# Blackwell GPU compat: use CPU for all teacher policy models
device = torch.device('cpu')

os.makedirs(args.save_dir, exist_ok=True)

# ── Create env ──────────────────────────────────────────────────────
print(f"Creating pursuit-evasion env ({args.num_envs} envs)...")
env = PursuitEvasionGymWrapper(
    num_envs=args.num_envs,
    headless=args.headless,
    device='cuda:0' if torch.cuda.is_available() else 'cpu',
)

# Override config for pursuit-evasion env
cfg.action_dim = env.num_actions  # 3
cfg.future_state_dim = env.future_state_dim  # 4
cfg.future_steps = env.num_pred_steps  # 8

print(f"Config: action_dim={cfg.action_dim}, future_state_dim={cfg.future_state_dim}, "
      f"future_steps={cfg.future_steps}")

# ── Create PPO agent ────────────────────────────────────────────────
print("Creating PPO agent...")
agent = PPOAgent(cfg, device)

# ── Training loop ────────────────────────────────────────────────────
step = 0
best_reward = float('-inf')
checks_since_improve = 0
iteration = 0

print("Starting training...")
while step < cfg.total_steps:
    batch = rollout(env, agent, cfg, device)
    avg_reward = batch.get('_avg_reward', 0.0)
    capture_times = batch.get('_capture_times', [])
    avg_capture = float(np.mean(capture_times)) if capture_times else float('nan')

    batch = compute_returns_and_advantages(batch, agent, cfg, device)

    # Perform PPO update
    agent.update(batch)
    step += cfg.rollout_length
    iteration += 1

    # Save checkpoint
    ckpt_path = os.path.join(args.save_dir, f'actor_{step}.pt')
    torch.save(agent.actor.state_dict(), ckpt_path)
    torch.save(agent.critic.state_dict(), os.path.join(args.save_dir, f'critic_{step}.pt'))

    # Logging
    if step % cfg.check_interval == 0 or iteration <= 2:
        print(f"[Step {step:6d}] avg_reward={avg_reward:.4f}  "
              f"avg_capture_time={avg_capture:.2f}  "
              f"best={best_reward:.4f}")

        # Early stopping check
        if avg_reward > best_reward + 1e-6:
            best_reward = avg_reward
            checks_since_improve = 0
        else:
            checks_since_improve += 1

        if checks_since_improve >= cfg.patience:
            print(f"No improvement for {cfg.patience} checks — stopping training.")
            print(f"Final best avg_reward: {best_reward:.4f}")
            break

print("Training complete!")
