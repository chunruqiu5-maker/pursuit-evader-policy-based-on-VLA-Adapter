#!/usr/bin/env python3
"""Resume or start teacher PPO training on the remote Isaac Gym machine."""
import os
import re
import sys
import time
import glob
import csv
from collections import deque
import warnings
warnings.filterwarnings('ignore')
os.environ.setdefault("VLA_CLEAN_LOGS", "1")

from isaacgym import gymapi, gymutil, gymtorch  # noqa: F401,E402

import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from train.pursuit_evasion_env import PursuitEvasionGymWrapper
from train.train_teacher import PPOAgent, rollout, compute_returns_and_advantages

SAVE_DIR = os.getenv('TEACHER_SAVE_DIR', '/root/autodl-tmp/checkpoints_teacher_cms_scratch')
NUM_ENVS = int(os.getenv('TEACHER_NUM_ENVS', '256'))
TOTAL_STEPS = int(os.getenv('TEACHER_TOTAL_STEPS', '500000'))
ROLLOUT_LENGTH = int(os.getenv('TEACHER_ROLLOUT_LENGTH', '200'))
LR = 3e-4
GAMMA = 0.99
LAM = 0.95
CLIP_EPS = 0.2
K_EPOCHS = int(os.getenv('TEACHER_K_EPOCHS', '5'))
UPDATE_BATCH_SIZE = int(os.getenv('TEACHER_UPDATE_BATCH_SIZE', '128'))
CHECK_INTERVAL = 500
PATIENCE = int(os.getenv('TEACHER_PATIENCE', '30'))
RESET_EARLY_STOP = os.getenv('TEACHER_RESET_EARLY_STOP', '0') == '1'
HEADLESS = True
RESUME_TRAINING = os.getenv('TEACHER_RESUME', '0') == '1'
RESUME_PATH = os.getenv('TEACHER_RESUME_PATH', '').strip()
CAPTURE_CONVERGENCE_WINDOW = int(os.getenv('CAPTURE_CONVERGENCE_WINDOW', '12'))
CAPTURE_CONVERGENCE_STD = float(os.getenv('CAPTURE_CONVERGENCE_STD', '2.0'))
CAPTURE_CONVERGENCE_MIN_EVENTS = int(os.getenv('CAPTURE_CONVERGENCE_MIN_EVENTS', '6'))
SAVE_EVERY_STEPS = int(os.getenv('TEACHER_SAVE_EVERY_STEPS', str(ROLLOUT_LENGTH * 5)))
KEEP_LAST_CHECKPOINTS = int(os.getenv('TEACHER_KEEP_LAST_CHECKPOINTS', '5'))
USE_VLM = os.getenv('VLA_USE_VLM', '0') == '1'
METRICS_CSV = os.path.join(SAVE_DIR, 'training_metrics.csv')

os.makedirs(SAVE_DIR, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[resume_teacher] model device: {device}')
print(f'[resume_teacher] save_dir: {SAVE_DIR}')
print(f'[resume_teacher] resume_training: {RESUME_TRAINING}')
if RESUME_PATH:
    print(f'[resume_teacher] resume_path: {RESUME_PATH}')
print(f'[resume_teacher] save_every_steps: {SAVE_EVERY_STEPS}')
print(f'[resume_teacher] keep_last_checkpoints: {KEEP_LAST_CHECKPOINTS}')
print(f'[resume_teacher] patience: {PATIENCE}')
print(f'[resume_teacher] reset_early_stop: {RESET_EARLY_STOP}')
print(f'[resume_teacher] num_envs: {NUM_ENVS}')
print(f'[resume_teacher] rollout_length: {ROLLOUT_LENGTH}')
print(f'[resume_teacher] use_vlm: {USE_VLM}')
print('[resume_teacher] CMS locomotion note: public CMS controller is RaiSim/ROS oriented and not directly loadable by this Isaac Gym LLPolicyRunner; using kinematic command tracking until a converted low-level checkpoint is available.')

env = PursuitEvasionGymWrapper(num_envs=NUM_ENVS, headless=HEADLESS, device='cuda:0')

class Cfg: pass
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
cfg.use_vlm = USE_VLM
cfg.critic_use_image_text = USE_VLM

agent = PPOAgent(cfg, device)


def extract_step(path):
    match = re.search(r'_(\d+)\.pt$', os.path.basename(path))
    return int(match.group(1)) if match else -1


def find_latest(pattern):
    matches = glob.glob(pattern)
    if not matches:
        return None
    return max(matches, key=extract_step)


def atomic_torch_save(obj, path):
    tmp_path = f'{path}.tmp'
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def prune_checkpoints(prefix):
    if KEEP_LAST_CHECKPOINTS <= 0:
        return
    matches = sorted(glob.glob(os.path.join(SAVE_DIR, f'{prefix}_*.pt')), key=extract_step)
    for stale_path in matches[:-KEEP_LAST_CHECKPOINTS]:
        try:
            os.remove(stale_path)
        except FileNotFoundError:
            pass


def init_identity_linear(layer):
    with torch.no_grad():
        if layer.weight.shape[0] == layer.weight.shape[1]:
            layer.weight.zero_()
            layer.weight += torch.eye(layer.weight.shape[0], device=layer.weight.device, dtype=layer.weight.dtype)
        if layer.bias is not None:
            layer.bias.zero_()


def load_matching_state(module, state_dict, prefix=''):
    current = module.state_dict()
    matched = {}
    for key, value in state_dict.items():
        target_key = key[len(prefix):] if prefix and key.startswith(prefix) else key
        if target_key not in current:
            continue
        if current[target_key].shape == value.shape:
            matched[target_key] = value
    module.load_state_dict(matched, strict=False)
    return matched


def load_partial_action_tokens(agent, actor_state):
    if 'action_tokens' not in actor_state:
        return
    src = actor_state['action_tokens']
    dst = agent.actor.action_tokens.data
    steps = min(src.shape[1], dst.shape[1])
    dims = min(src.shape[2], dst.shape[2])
    dst[:, :steps, :dims].copy_(src[:, :steps, :dims])


def load_partial_pos_emb(agent, encoder_state):
    if 'pos_emb' not in encoder_state or not hasattr(agent.encoder, 'pos_emb'):
        return
    src = encoder_state['pos_emb']
    dst = agent.encoder.pos_emb.data
    steps = min(src.shape[1], dst.shape[1])
    dims = min(src.shape[2], dst.shape[2])
    dst[:, :steps, :dims].copy_(src[:, :steps, :dims])


def load_legacy_actor_checkpoint(agent, actor_ckpt, device):
    state = torch.load(actor_ckpt, map_location=device)
    if not isinstance(state, dict):
        raise RuntimeError('Legacy actor checkpoint is not a state dict.')

    if 'action_tokens' in state:
        agent.actor.load_state_dict(state, strict=False)
        return 'actor_only'

    if not any(key.startswith('policy.') for key in state.keys()):
        raise RuntimeError('Unsupported actor checkpoint format.')

    actor_state = {key[len('policy.'):]: value for key, value in state.items() if key.startswith('policy.')}
    encoder_state = {key[len('future_encoder.'):]: value for key, value in state.items() if key.startswith('future_encoder.')}
    visual_state = {key[len('img_enc.'):]: value for key, value in state.items() if key.startswith('img_enc.')}
    text_state = {key[len('txt_enc.'):]: value for key, value in state.items() if key.startswith('txt_enc.')}

    load_matching_state(agent.actor, actor_state)
    load_partial_action_tokens(agent, actor_state)
    load_matching_state(agent.encoder, encoder_state)
    load_partial_pos_emb(agent, encoder_state)
    if agent.vlm is not None:
        load_matching_state(agent.vlm.visual_encoder, visual_state)
        load_matching_state(agent.vlm.text_encoder, text_state)
        init_identity_linear(agent.vlm.vis_proj)
        init_identity_linear(agent.vlm.txt_proj)
    return 'legacy_monolith_partial'

step = 0
best_reward = float('-inf')
checks_since_improve = 0
resume_mode = 'scratch'

if RESUME_TRAINING:
    full_ckpt = RESUME_PATH if RESUME_PATH else find_latest(os.path.join(SAVE_DIR, 'trainer_state_*.pt'))
    if full_ckpt is not None:
        try:
            state = torch.load(full_ckpt, map_location=device)
            agent.load_training_state_dict(state, load_optimizer=True)
            step = extract_step(full_ckpt)
            best_reward = state.get('best_reward', best_reward)
            checks_since_improve = state.get('checks_since_improve', checks_since_improve)
            resume_mode = 'full'
            print(f'[resume_teacher] Loaded full checkpoint: {full_ckpt}')
        except Exception as e:
            print(f'[resume_teacher] Full checkpoint load failed ({full_ckpt}): {e}')
            full_ckpt = None
    if full_ckpt is None:
        actor_ckpt = find_latest(os.path.join(SAVE_DIR, 'actor_*.pt'))
        critic_ckpt = find_latest(os.path.join(SAVE_DIR, 'critic_*.pt'))
        if actor_ckpt and critic_ckpt and extract_step(actor_ckpt) == extract_step(critic_ckpt):
            actor_mode = load_legacy_actor_checkpoint(agent, actor_ckpt, device)
            agent.critic.load_state_dict(torch.load(critic_ckpt, map_location=device), strict=False)
            step = extract_step(actor_ckpt)
            resume_mode = f'partial:{actor_mode}'
            print(f'[resume_teacher] Warm-started from step {step} using {actor_mode}.')
            print('[resume_teacher] Warning: optimizer/log_std and some VLM components were not saved in older checkpoints; this is still a partial resume.')
        else:
            print('[resume_teacher] No compatible checkpoint pair found. Starting from scratch.')
else:
    print('[resume_teacher] Starting from scratch by request; existing checkpoints are preserved but ignored.')

if RESET_EARLY_STOP:
    checks_since_improve = 0
    print('[resume_teacher] Reset early-stop counter for this run.')

print(f'[resume_teacher] Starting loop from step={step} mode={resume_mode}')
t_start = time.time()
capture_window = deque(maxlen=CAPTURE_CONVERGENCE_WINDOW)
batch_idx = 0
last_saved_step = step
if not os.path.exists(METRICS_CSV):
    with open(METRICS_CSV, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'batch', 'step', 'reward', 'capture_time', 'capture_count',
            'dist_min', 'dist_mean', 'capture_window_mean', 'capture_window_std',
            'best_reward', 'steps_per_second',
        ])

while step < cfg.total_steps:
    batch = rollout(env, agent, cfg, device)
    batch_idx += 1
    avg_reward = batch.get('_avg_reward', 0.0)
    capture_times = batch.get('_capture_times', [])
    action_mean = batch.get('_action_mean')
    action_min = batch.get('_action_min')
    action_max = batch.get('_action_max')
    distance_min = batch.get('_distance_min')
    distance_mean = batch.get('_distance_mean')
    command_mean = batch.get('_command_mean')
    command_min = batch.get('_command_min')
    command_max = batch.get('_command_max')
    avg_capture = float(np.mean(capture_times)) if capture_times else float('nan')
    capture_count = len(capture_times)
    if capture_times:
        capture_window.append(avg_capture)

    batch = compute_returns_and_advantages(batch, agent, cfg, device)
    agent.update(batch)
    step += cfg.rollout_length

    if avg_reward > best_reward + 1e-6:
        best_reward = avg_reward
        checks_since_improve = 0
    else:
        checks_since_improve += 1

    should_save = ((step - last_saved_step) >= SAVE_EVERY_STEPS) or (step >= cfg.total_steps)
    if should_save:
        last_saved_step = step
        actor_path = os.path.join(SAVE_DIR, f'actor_{step}.pt')
        critic_path = os.path.join(SAVE_DIR, f'critic_{step}.pt')
        trainer_path = os.path.join(SAVE_DIR, f'trainer_state_{step}.pt')
        atomic_torch_save(agent.actor.state_dict(), actor_path)
        atomic_torch_save(agent.critic.state_dict(), critic_path)
        atomic_torch_save({
            **agent.training_state_dict(),
            'step': step,
            'best_reward': best_reward,
            'checks_since_improve': checks_since_improve,
            'resume_mode': resume_mode,
            'capture_window': list(capture_window),
        }, trainer_path)
        prune_checkpoints('actor')
        prune_checkpoints('critic')
        prune_checkpoints('trainer_state')

    elapsed = time.time() - t_start
    sps = step / elapsed if elapsed > 0 else 0.0
    capture_std = float(np.std(capture_window)) if len(capture_window) >= 2 else float('nan')
    capture_mean_window = float(np.mean(capture_window)) if capture_window else float('nan')
    print(
        f'[Batch {batch_idx:05d} Step {step:07d}] '
        f'reward={avg_reward:.4f} '
        f'capture_time={avg_capture:.2f} '
        f'capture_count={capture_count} '
        f'dist_min={distance_min if distance_min is not None else float("nan"):.3f} '
        f'dist_mean={distance_mean if distance_mean is not None else float("nan"):.3f} '
        f'action_mean={action_mean} '
        f'action_min={action_min} '
        f'action_max={action_max} '
        f'command_mean={command_mean} '
        f'command_min={command_min} '
        f'command_max={command_max} '
        f'capture_window_mean={capture_mean_window:.2f} '
        f'capture_window_std={capture_std:.2f} '
        f'best_reward={best_reward:.4f} '
        f'{sps:.1f}steps/s',
        flush=True,
    )
    with open(METRICS_CSV, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            batch_idx,
            step,
            avg_reward,
            avg_capture,
            capture_count,
            distance_min if distance_min is not None else float('nan'),
            distance_mean if distance_mean is not None else float('nan'),
            capture_mean_window,
            capture_std,
            best_reward,
            sps,
        ])

    if len(capture_window) >= CAPTURE_CONVERGENCE_WINDOW and capture_count >= CAPTURE_CONVERGENCE_MIN_EVENTS and capture_std <= CAPTURE_CONVERGENCE_STD:
        print(
            f'[resume_teacher] Capture time converged: window={CAPTURE_CONVERGENCE_WINDOW} '
            f'mean={capture_mean_window:.2f} std={capture_std:.2f}',
            flush=True,
        )
        break

    if checks_since_improve >= cfg.patience:
        print('[resume_teacher] Reward early stop triggered.', flush=True)
        break

print('[resume_teacher] Training complete!', flush=True)
