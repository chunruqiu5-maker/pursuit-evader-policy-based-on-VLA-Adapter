"""
train_teacher.py

Minimal PPO training script skeleton for the privileged (teacher) policy.

Assumptions:
- The simulation environment follows the Gym API and returns observations as dicts with keys:
  - 'image': RGB image tensor or np.array (H,W,3)
  - 'tokens': integer tokens or other task info
  - 'future_states': privileged future-state array (N, state_dim)
- This script uses the `PrivilegedVLAAdapter` as the actor (mean of Gaussian),
  with a separate value head for critic.

This is a starting point — adapt the env wrapper, preprocessing, and hyperparams.
"""

import os
import sys
import time
import argparse
from collections import deque

# CRITICAL: Isaac Gym must be imported BEFORE PyTorch when using Isaac Gym envs.
# We try to import it here; if unavailable, Isaac Gym environments won't work.
try:
    import isaacgym  # noqa: F401
    _HAS_ISAACGYM = True
except ImportError:
    _HAS_ISAACGYM = False

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

try:
    import gym
except Exception:
    try:
        import gymnasium as gym
    except Exception:
        gym = None

from torch.utils.data import TensorDataset, DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vla_adapter.model import PrivilegedVLAAdapter, SimpleImageEncoder, SimpleTextEncoder
from vla_adapter.l1 import L1Policy
from vla_adapter.privileged_encoder import FutureStateEncoder
from vla_adapter.prismatic_vlm import RealPrismaticVLM


def load_shape_compatible(module, state_dict):
    current = module.state_dict()
    compatible = {
        key: value
        for key, value in state_dict.items()
        if key in current and current[key].shape == value.shape
    }
    module.load_state_dict(compatible, strict=False)
    return compatible


class ValueNetwork(nn.Module):
    def __init__(
        self,
        img_dim=512,
        txt_dim=512,
        policy_dim=512,
        future_state_dim=4,
        future_steps=8,
        use_image_text=False,
    ):
        super().__init__()
        self.use_image_text = use_image_text
        self.future_enc = FutureStateEncoder(
            state_dim=future_state_dim,
            n_steps=future_steps,
            policy_dim=policy_dim,
        )
        if use_image_text:
            self.img_enc = SimpleImageEncoder(out_dim=img_dim)
            self.txt_enc = SimpleTextEncoder(emb_dim=128, hidden_dim=txt_dim)
            self.proj = nn.Linear(img_dim + txt_dim + policy_dim, policy_dim)
        else:
            self.proj = nn.Linear(policy_dim, policy_dim)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(policy_dim, 1))

    def forward(self, image, tokens, future_states):
        f = self.future_enc(future_states).mean(dim=1)
        if self.use_image_text:
            i = self.img_enc(image)
            t = self.txt_enc(tokens)
            x = torch.cat([i, t, f], dim=1)
        else:
            x = f
        x = self.proj(x)
        return self.head(x).squeeze(-1)


class PPOAgent:
    def __init__(self, cfg, device):
        self.device = device
        self.use_vlm = bool(getattr(cfg, 'use_vlm', os.getenv('VLA_USE_VLM', '0') == '1'))
        # Use L1Policy + FutureStateEncoder as the privileged teacher policy
        self.encoder = FutureStateEncoder(state_dim=cfg.future_state_dim, n_steps=cfg.future_steps, policy_dim=cfg.policy_dim).to(device)
        self.vlm = None
        if self.use_vlm:
            self.vlm = RealPrismaticVLM(policy_dim=cfg.policy_dim, img_dim=cfg.img_dim, txt_dim=cfg.txt_dim, device=device, qwen_model_name=getattr(cfg, 'qwen_model_name', None)).to(device)
        self.actor = L1Policy(dim=cfg.policy_dim, n_heads=8, seq_len=cfg.future_steps, action_dim=cfg.action_dim).to(device)
        # learnable log std per action dim
        self.log_std = nn.Parameter(torch.zeros(cfg.action_dim, device=device))
        self.critic = ValueNetwork(
            img_dim=cfg.img_dim,
            txt_dim=cfg.txt_dim,
            policy_dim=cfg.policy_dim,
            future_state_dim=cfg.future_state_dim,
            future_steps=cfg.future_steps,
            use_image_text=bool(getattr(cfg, 'critic_use_image_text', False)),
        ).to(device)

        # optimizer over encoder, actor, critic and log_std
        params = list(self.encoder.parameters()) + list(self.actor.parameters()) + [self.log_std] + list(self.critic.parameters())
        if self.vlm is not None:
            params += list(self.vlm.parameters())
        self.optimizer = optim.Adam(
            params,
            lr=cfg.lr,
        )
        self.clip_eps = cfg.clip_eps
        self.k_epochs = cfg.k_epochs
        self.cfg = cfg

    def actor_mean(self, image, tokens, future_states):
        context = self.encoder(future_states)
        if self.vlm is not None:
            c_r, c_aq = self.vlm(image, tokens, action_query=None)
            context_full = torch.cat([context, c_r, c_aq], dim=1)
        else:
            context_full = context
        return self.actor(context_full)

    def select_action(self, image, tokens, future_states):
        mean = self.actor_mean(image, tokens, future_states)
        std = torch.exp(self.log_std)
        eps = torch.randn_like(mean)
        action = mean + eps * std
        var = std**2
        logprob = -0.5 * (((action - mean)**2) / (var + 1e-8) + 2*self.log_std + np.log(2*np.pi))
        logprob = logprob.sum(dim=-1)
        return action.detach(), logprob.detach(), mean.detach()

    def training_state_dict(self):
        return {
            'encoder': self.encoder.state_dict(),
            'vlm': self.vlm.state_dict() if self.vlm is not None else {},
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'log_std': self.log_std.detach().cpu(),
            'optimizer': self.optimizer.state_dict(),
        }

    def load_training_state_dict(self, state, load_optimizer=True):
        if 'encoder' in state:
            load_shape_compatible(self.encoder, state['encoder'])
        if 'vlm' in state and self.vlm is not None:
            self.vlm.load_state_dict(state['vlm'], strict=False)
        if 'actor' in state:
            load_shape_compatible(self.actor, state['actor'])
        if 'critic' in state:
            loaded = load_shape_compatible(self.critic, state['critic'])
            missing_count = len(self.critic.state_dict()) - len(loaded)
            if missing_count:
                print(f'[PPOAgent] Loaded critic partially; {missing_count} tensors are new or shape-changed.')
        if 'log_std' in state:
            self.log_std.data.copy_(state['log_std'].to(self.device))
        if load_optimizer and 'optimizer' in state:
            try:
                self.optimizer.load_state_dict(state['optimizer'])
            except ValueError as e:
                print(f'[PPOAgent] Optimizer state is incompatible with current model; continuing with a fresh optimizer: {e}')

    def compute_logprob(self, actions, mean):
        std = torch.exp(self.log_std)
        var = std**2
        logprob = -0.5 * (((actions - mean)**2) / (var + 1e-8) + 2*self.log_std + np.log(2*np.pi))
        return logprob.sum(dim=-1)

    def update(self, batch):
        obs_images = batch['images'].to(self.device)
        obs_tokens = batch['tokens'].to(self.device)
        future = batch['future'].to(self.device)
        actions = batch['actions'].to(self.device)
        old_logprobs = batch['logprobs'].to(self.device)
        returns = batch['returns'].to(self.device)
        advantages = batch['advantages'].to(self.device)

        dataset = TensorDataset(obs_images, obs_tokens, future, actions, old_logprobs, returns, advantages)
        loader = DataLoader(dataset, batch_size=self.cfg.update_batch_size, shuffle=True)

        for _ in range(self.k_epochs):
            for (b_img, b_tok, b_fut, b_act, b_oldlog, b_ret, b_adv) in loader:
                mean = self.actor_mean(
                    b_img.to(self.device),
                    b_tok.to(self.device),
                    b_fut.to(self.device),
                )
                logprobs = self.compute_logprob(b_act.to(self.device), mean)
                ratio = torch.exp(logprobs - b_oldlog.to(self.device))
                surr1 = ratio * b_adv.to(self.device)
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * b_adv.to(self.device)
                actor_loss = -torch.min(surr1, surr2).mean()

                values = self.critic(b_img.to(self.device), b_tok.to(self.device), b_fut.to(self.device))
                critic_loss = nn.MSELoss()(values, b_ret.to(self.device))

                loss = actor_loss + self.cfg.value_coef * critic_loss - self.cfg.ent_coef * logprobs.mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.encoder.parameters())
                    + ([] if self.vlm is None else list(self.vlm.parameters()))
                    + list(self.actor.parameters())
                    + list(self.critic.parameters())
                    + [self.log_std],
                    self.cfg.max_grad_norm,
                )
                self.optimizer.step()


def preprocess_obs(obs, device, need_image=True, need_tokens=True):
    # expects obs dict from env; adapt as needed
    # Convert to tensors and move to device
    # support multiple key names (image/camera, tokens/language)
    future = obs.get('future_states', None)
    if future is None:
        raise KeyError('obs must contain future_states')
    future_t = torch.as_tensor(future, dtype=torch.float32, device=device)
    if future_t.ndim == 2:
        future_t = future_t.unsqueeze(0)
    batch_size = future_t.shape[0]

    if need_image:
        if 'image' in obs:
            img = obs['image']
        elif 'camera' in obs:
            img = obs['camera']
        else:
            raise KeyError('obs must contain image or camera')

        img_t = torch.as_tensor(img, dtype=torch.float32, device=device)
        # ensure batch dim
        if img_t.ndim == 3:
            img_t = img_t.unsqueeze(0)
        img_t = img_t.permute(0, 3, 1, 2)
    else:
        img_t = torch.empty((batch_size, 0), dtype=torch.float32, device=device)

    if not need_tokens:
        tokens_t = torch.empty((batch_size, 0), dtype=torch.long, device=device)
    elif 'tokens' in obs:
        tokens = obs['tokens']
    elif 'language' in obs:
        # simple fallback: map language to zero token
        lang = obs['language']
        if isinstance(lang, str):
            tokens = np.zeros((1,), dtype=np.int64)
        else:
            tokens = np.array(lang)
    else:
        tokens = np.zeros((batch_size, 1), dtype=np.int64)

    if need_tokens:
        tokens_t = torch.as_tensor(tokens, dtype=torch.long, device=device)
        if tokens_t.ndim == 1:
            tokens_t = tokens_t.unsqueeze(0)

    return img_t, tokens_t, future_t


def rollout(env, agent, cfg, device):
    images = []
    tokens = []
    futures = []
    actions = []
    logprobs = []
    rewards = []
    dones = []
    capture_times = []
    action_values = []
    distance_min_values = []
    distance_mean_values = []
    command_values = []

    obs = env.reset()
    need_image = agent.use_vlm or getattr(agent.critic, 'use_image_text', False)
    need_tokens = need_image
    for step in range(cfg.rollout_length):
        img, tok, fut = preprocess_obs(obs, device, need_image=need_image, need_tokens=need_tokens)
        a, logp, mean = agent.select_action(img, tok, fut)
        a_np = a.cpu().numpy()
        # handle env.step for single vs batch
        if a_np.shape[0] == 1:
            step_out = env.step(a_np[0])
        else:
            step_out = env.step(a_np)
        if len(step_out) == 5:
            next_obs, r, done, truncated, info = step_out
        else:
            next_obs, r, done, info = step_out
            truncated = False
        done = np.logical_or(done, truncated)

        images.append(img.cpu())
        tokens.append(tok.cpu())
        futures.append(fut.cpu())
        actions.append(a.cpu())
        action_values.append(a.detach().cpu())
        logprobs.append(logp.cpu())
        rewards.append(torch.as_tensor(r).float())
        dones.append(done)

        # record capture time if env provides it
        if isinstance(info, dict):
            ct = info.get('capture_time')
            capture_count_all = int(info.get('capture_count_all', 0) or 0)
            if ct is not None and capture_count_all > 0:
                capture_times.extend([float(ct)] * capture_count_all)
            dmin = info.get('distance_min_all')
            dmean = info.get('distance_mean_all')
            if dmin is not None:
                distance_min_values.append(float(dmin))
            if dmean is not None:
                distance_mean_values.append(float(dmean))
            cmd_mean = info.get('command_mean')
            if cmd_mean is not None:
                command_values.append(torch.tensor(cmd_mean).float().unsqueeze(0))

        obs = next_obs
        if np.asarray(done).all():
            obs = env.reset()

    # stack/concat
    images = torch.cat(images, dim=0)
    tokens = torch.cat(tokens, dim=0)
    futures = torch.cat(futures, dim=0)
    actions = torch.cat(actions, dim=0)
    logprobs = torch.cat(logprobs, dim=0)
    rewards = torch.stack(rewards)

    avg_reward = float(rewards.mean().item()) if len(rewards) > 0 else 0.0

    batch = {
        'images': images,
        'tokens': tokens,
        'future': futures,
        'actions': actions,
        'logprobs': logprobs,
        'rewards': rewards,
        'dones': np.asarray(dones)
    }
    batch['_avg_reward'] = avg_reward
    batch['_capture_times'] = capture_times
    if action_values:
        action_tensor = torch.cat(action_values, dim=0)
        batch['_action_mean'] = action_tensor.mean(dim=0).tolist()
        batch['_action_min'] = action_tensor.min(dim=0).values.tolist()
        batch['_action_max'] = action_tensor.max(dim=0).values.tolist()
    if distance_min_values:
        batch['_distance_min'] = float(np.min(distance_min_values))
    if distance_mean_values:
        batch['_distance_mean'] = float(np.mean(distance_mean_values))
    if command_values:
        command_tensor = torch.cat(command_values, dim=0)
        batch['_command_mean'] = command_tensor.mean(dim=0).tolist()
        batch['_command_min'] = command_tensor.min(dim=0).values.tolist()
        batch['_command_max'] = command_tensor.max(dim=0).values.tolist()
    return batch


def compute_returns_and_advantages(batch, agent, cfg, device, gamma=0.99, lam=0.95):
    rewards = batch['rewards'].cpu()
    # compute values for each timestep
    with torch.no_grad():
        flat_values = agent.critic(
            batch['images'].to(device),
            batch['tokens'].to(device),
            batch['future'].to(device),
        )
    values = flat_values.detach().cpu().view_as(batch['rewards'])
    dones = torch.as_tensor(batch['dones'], dtype=torch.float32)

    returns = torch.zeros_like(rewards)
    advantages = torch.zeros_like(rewards)

    last_gae_lam = torch.zeros_like(rewards[0])
    next_value = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        next_nonterminal = 1.0 - dones[t]
        delta = rewards[t].cpu() + cfg.gamma * next_value * next_nonterminal - values[t]
        last_gae_lam = delta + cfg.gamma * cfg.lam * next_nonterminal * last_gae_lam
        advantages[t] = last_gae_lam
        returns[t] = advantages[t] + values[t]
        next_value = values[t]

    batch['returns'] = returns.reshape(-1)
    batch['advantages'] = advantages.reshape(-1)
    return batch


def make_env(env_name, **kwargs):
    # placeholder: user should provide env that yields required keys
    # support the provided dummy env for smoke tests
    if env_name == 'dummy':
        from train.dummy_env import DummyVLAEnv
        return DummyVLAEnv(future_steps=cfg.future_steps, state_dim=cfg.future_state_dim)
    elif env_name == 'pursuit_evasion_game':
        if not _HAS_ISAACGYM:
            raise ImportError(
                "Isaac Gym is required for pursuit_evasion_game. "
                "Install it first or use --env dummy for smoke tests."
            )
        from train.pursuit_evasion_env import PursuitEvasionGymWrapper
        return PursuitEvasionGymWrapper(
            num_envs=kwargs.get('num_envs', 256),
            headless=kwargs.get('headless', True),
        )
    return gym.make(env_name)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default='dummy')
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--rollout-length', type=int, default=100)
    parser.add_argument('--save-dir', type=str, default='checkpoints')
    parser.add_argument('--check-interval', type=int, default=100)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--num-envs', type=int, default=256,
                        help='Number of parallel Isaac Gym environments')
    parser.add_argument('--headless', action='store_true', default=True,
                        help='Run Isaac Gym without rendering')
    parser.add_argument('--no-headless', action='store_true', default=False,
                        help='Run Isaac Gym with rendering')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    class C: pass
    cfg = C()
    cfg.env = args.env
    cfg.total_steps = args.steps
    cfg.rollout_length = args.rollout_length
    # PPO / rsl_rl defaults (and paper-specified values)
    cfg.lr = 0.001
    cfg.clip_eps = 0.2
    cfg.k_epochs = 5
    cfg.action_dim = 7  # will be overridden per env
    cfg.policy_dim = 512
    cfg.img_dim = 512
    cfg.txt_dim = 512
    cfg.future_state_dim = 6  # will be overridden per env
    cfg.future_steps = 8
    cfg.value_coef = 1.0
    cfg.ent_coef = 0.01
    cfg.update_batch_size = 64
    cfg.gamma = 0.99
    cfg.lam = 0.95
    cfg.max_grad_norm = 1.0
    cfg.check_interval = args.check_interval
    cfg.patience = args.patience
    cfg.use_vlm = os.getenv('VLA_USE_VLM', '0') == '1'
    cfg.critic_use_image_text = cfg.use_vlm

    headless = not args.no_headless if args.no_headless else args.headless

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.save_dir, exist_ok=True)

    env = make_env(cfg.env, num_envs=args.num_envs, headless=headless)

    # Override config based on environment
    if cfg.env == 'pursuit_evasion_game':
        cfg.action_dim = env.num_actions  # 3 for pursuit-evasion
        cfg.future_state_dim = env.future_state_dim  # 4
        cfg.future_steps = env.num_pred_steps  # 8

    agent = PPOAgent(cfg, device)

    step = 0
    best_reward = float('-inf')
    checks_since_improve = 0
    while step < cfg.total_steps:
        batch = rollout(env, agent, cfg, device)
        avg_reward = batch.get('_avg_reward', 0.0)
        batch = compute_returns_and_advantages(batch, agent, cfg, device)
        # perform update
        agent.update(batch)
        step += cfg.rollout_length
        # save checkpoint
        torch.save(agent.actor.state_dict(), os.path.join(args.save_dir, f'actor_{step}.pt'))
        torch.save(agent.critic.state_dict(), os.path.join(args.save_dir, f'critic_{step}.pt'))

        # periodic logging and early stopping based on avg reward
        if step % cfg.check_interval == 0:
            print(f"Step {step}: avg_reward={avg_reward:.4f}, best={best_reward:.4f}")
            if avg_reward > best_reward + 1e-6:
                best_reward = avg_reward
                checks_since_improve = 0
            else:
                checks_since_improve += 1

            if checks_since_improve >= cfg.patience:
                print(f"No improvement for {cfg.patience} checks — stopping training.")
                break

    print(f"Training finished at step {step}. Best avg reward: {best_reward:.4f}")
