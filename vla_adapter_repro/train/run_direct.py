#!/usr/bin/env python3
"""
Direct training launcher - no argparse, no sys.argv manipulation.
Everything is hardcoded for stability.
"""
import sys
import os
import warnings
warnings.filterwarnings('ignore')

os.environ['OMP_NUM_THREADS'] = '4'

# Must import isaacgym before torch
from isaacgym import gymapi, gymutil, gymtorch

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train.pursuit_evasion_env import PursuitEvasionGymWrapper
from train.train_teacher import PPOAgent, rollout, compute_returns_and_advantages

# ══════════════ CONFIG ═══════════════════════════════════════
NUM_ENVS = 256
TOTAL_STEPS = 500000
ROLLOUT_LENGTH = 200
LR = 0.0003
GAMMA = 0.99
LAM = 0.95
CLIP_EPS = 0.2
K_EPOCHS = 5
UPDATE_BATCH_SIZE = 128
CHECK_INTERVAL = 500
PATIENCE = 30
SAVE_DIR = '/root/autodl-tmp/checkpoints_teacher'
# ═════════════════════════════════════════════════════════════

device = torch.device('cpu')
os.makedirs(SAVE_DIR, exist_ok=True)

print(f"Creating pursuit-evasion env ({NUM_ENVS} envs)...")
env = PursuitEvasionGymWrapper(
    num_envs=NUM_ENVS,
    headless=True,
    device='cuda:0',
)

class Cfg:
    pass
cfg = Cfg()
cfg.total_steps = TOTAL_STEPS
cfg.rollout_length = ROLLOUT_LENGTH
cfg.lr = LR
cfg.clip_eps = CLIP_EPS
cfg.k_epochs = K_EPOCHS
cfg.action_dim = env.num_actions
cfg.policy_dim = 512
cfg.img_dim = 512
cfg.txt_dim = 512
cfg.future_state_dim = env.future_state_dim
cfg.future_steps = env.num_pred_steps
cfg.value_coef = 1.0
cfg.ent_coef = 0.01
cfg.update_batch_size = UPDATE_BATCH_SIZE
cfg.gamma = GAMMA
cfg.lam = LAM
cfg.max_grad_norm = 1.0
cfg.check_interval = CHECK_INTERVAL
cfg.patience = PATIENCE

print(f"Config: action_dim={cfg.action_dim}, future_state_dim={cfg.future_state_dim}, "
      f"future_steps={cfg.future_steps}")

print("Creating PPO agent...")
agent = PPOAgent(cfg, device)
print("Starting training...")

step = 0
iteration = 0
best_reward = float('-inf')
checks_since_improve = 0

while step < cfg.total_steps:
    batch = rollout(env, agent, cfg, device)
    avg_reward = batch.get('_avg_reward', 0.0)
    capture_times = batch.get('_capture_times', [])
    avg_capture = float(np.mean(capture_times)) if capture_times else float('nan')

    batch = compute_returns_and_advantages(batch, agent, cfg, device)
    agent.update(batch)
    step += cfg.rollout_length
    iteration += 1

    # Save checkpoint
    torch.save(agent.actor.state_dict(), os.path.join(SAVE_DIR, f'actor_{step}.pt'))
    torch.save(agent.critic.state_dict(), os.path.join(SAVE_DIR, f'critic_{step}.pt'))

    if step % cfg.check_interval == 0 or iteration <= 2:
        print(f"[Step {step:6d}] avg_reward={avg_reward:.4f}  "
              f"avg_capture_time={avg_capture:.2f}  "
              f"best={best_reward:.4f}")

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
