"""
PursuitEvasionGymWrapper: Wraps the DecHighLevelGame (Isaac Gym multi-agent env)
as a single-agent Gym environment for training the teacher policy with train_teacher.py.

Uses prediction_phase1 mode: robot observes future privileged states and takes actions.
"""

# IMPORTANT: Isaac Gym must be imported BEFORE PyTorch
from isaacgym import gymapi, gymutil, gymtorch  # noqa: E402

import numpy as np
import torch
import os

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:
    import gym
    from gym import spaces

from legged_gym.envs.a1_game.dec_high_level_game import DecHighLevelGame
from legged_gym.envs.a1_game.pursuit_evasion_game_config import DecHighLevelGameCfg
from legged_gym.utils.helpers import class_to_dict
from legged_gym import LEGGED_GYM_ROOT_DIR


class PursuitEvasionGymWrapper(gym.Env):
    """
    Wraps DecHighLevelGame into a standard Gym interface focused on the robot (pursuer) agent.

    Observation dict keys:
        - 'image': (H, W, 3) uint8 placeholder image
        - 'tokens': (1,) int32 language token
        - 'future_states': (N, state_dim) float32 privileged future state predictions

    Action space: Box(-1, 1, shape=(3,)) — robot velocity commands (lin_vel_x, lin_vel_y, ang_vel_yaw)
    """

    def __init__(self,
                 num_envs=256,
                 headless=True,
                 img_size=(224, 224),
                 device='cuda:0' if torch.cuda.is_available() else 'cpu'):
        super().__init__()

        self.num_envs = num_envs
        self.headless = headless
        self.device = device
        self.img_size = img_size
        self.return_image = os.getenv('PE_RETURN_IMAGE', '0') == '1'

        # ---- Build config ----
        self.cfg = DecHighLevelGameCfg()
        self.cfg.env.num_envs = num_envs
        self.cfg.env.interaction_type = 'game'
        self.cfg.env.robot_policy_type = 'prediction_phase1'
        self.cfg.env.agent_policy_type = 'static'  # static evader for teacher training
        self.cfg.env.capture_dist = float(os.getenv('PE_CAPTURE_DIST', '0.8'))
        self.cfg.terrain.mesh_type = 'plane'
        self.cfg.terrain.num_rows = 1
        self.cfg.terrain.num_cols = 1

        # ---- Acquire gym ----
        self.gym = gymapi.acquire_gym()

        # ---- Simulation params ----
        sim_params = gymapi.SimParams()
        sim_params.dt = 0.005
        sim_params.substeps = 2
        sim_params.up_axis = gymapi.UP_AXIS_Z
        sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
        sim_params.physx.use_gpu = True
        sim_params.physx.num_threads = 4
        sim_params.physx.solver_type = 1
        sim_params.use_gpu_pipeline = True

        sim_device_type, sim_device_id = gymutil.parse_device_str(device)

        # ---- Create the DecHighLevelGame environment ----
        print(f"[PursuitEvasionGymWrapper] Creating DecHighLevelGame with {num_envs} envs...")
        self.game_env = DecHighLevelGame(
            cfg=self.cfg,
            sim_params=sim_params,
            physics_engine=gymapi.SIM_PHYSX,
            sim_device=device,
            headless=headless
        )

        # ---- Action/Observation spaces ----
        self.num_actions = self.game_env.num_actions_robot  # 3: lin_vel_x, lin_vel_y, ang_vel_yaw
        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.num_actions,),
            dtype=np.float32
        )

        # Privileged future states dimension
        self.num_pred_steps = self.cfg.env.num_pred_steps  # 8
        self.num_robot_states = 4  # px, py, pz, theta
        self.future_state_dim = self.num_robot_states

        self.observation_space = spaces.Dict({
            'image': spaces.Box(0, 255, shape=(img_size[0], img_size[1], 3), dtype=np.uint8),
            'tokens': spaces.Box(0, 1000, shape=(1,), dtype=np.int32),
            'future_states': spaces.Box(
                -np.inf, np.inf,
                shape=(self.num_pred_steps, self.future_state_dim),
                dtype=np.float32
            ),
        })

        # ---- Init environment ----
        print("[PursuitEvasionGymWrapper] Resetting environment...")
        obs_agent, obs_robot, priv_agent, priv_robot = self.game_env.reset()

        self._current_obs_robot = obs_robot
        self._current_priv_robot = priv_robot
        self._step_count = 0
        self._max_steps = 1000

        print("[PursuitEvasionGymWrapper] Environment ready.")

    def reset(self, seed=None, options=None):
        """Reset all environments and return batched observations."""
        if seed is not None:
            np.random.seed(seed)
        self._step_count = 0

        obs_agent, obs_robot, priv_agent, priv_robot = self.game_env.reset()
        self._current_obs_robot = obs_robot
        self._current_priv_robot = priv_robot

        return self._make_obs()

    def step(self, action):
        """
        Step all environments with a batched action when provided.
        Returns batched observation, reward, done, truncated, and aggregate info.
        """
        self._step_count += 1

        # Convert action to torch tensor
        a = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        if a.dim() == 1:
            a = a.unsqueeze(0)
        command_robot = self._project_robot_command(a)
        if command_robot.shape[0] == 1:
            command_robot = command_robot.repeat(self.num_envs, 1)
        elif command_robot.shape[0] != self.num_envs:
            raise ValueError(f"Expected 1 or {self.num_envs} actions, got {command_robot.shape[0]}")

        # Zero agent commands (static evader)
        command_agent = torch.zeros(self.num_envs, self.game_env.num_actions_agent,
                                    device=self.device, requires_grad=False)

        # Step
        obs_agent, obs_robot, priv_agent, priv_robot, rew_agent, rew_robot, reset_buf, extras = \
            self.game_env.step(command_agent, command_robot)

        self._current_obs_robot = obs_robot
        self._current_priv_robot = priv_robot

        reward = rew_robot.detach().cpu().numpy().astype(np.float32)
        env_reset = reset_buf.detach().cpu().numpy().astype(bool)
        timed_out = self._step_count >= self._max_steps
        done = env_reset | timed_out
        capture_buf = getattr(self.game_env, 'last_capture_buf', None)
        if capture_buf is None and hasattr(self.game_env, 'capture_buf'):
            capture_buf = self.game_env.capture_buf
        captured = capture_buf.detach().cpu().numpy().astype(bool) if capture_buf is not None else np.zeros(self.num_envs, dtype=bool)
        capture_count_all = 0
        distance_min_all = None
        distance_mean_all = None
        if capture_buf is not None:
            capture_count_all = int(capture_buf.sum().detach().cpu().item())
        if hasattr(self.game_env, 'robot_states') and hasattr(self.game_env, 'agent_pos'):
            distances = torch.norm(self.game_env.robot_states[:, :2] - self.game_env.agent_pos[:, :2], dim=-1)
            distance_min_all = float(distances.min().detach().cpu().item())
            distance_mean_all = float(distances.mean().detach().cpu().item())
        goal_reached = bool(self.game_env.goal_reach_buf.any().item()) if hasattr(self.game_env, 'goal_reach_buf') else False
        collision = bool(self.game_env.collision_buf.any().item()) if hasattr(self.game_env, 'collision_buf') else False

        info = {
            'capture_time': float(self._step_count) if capture_count_all > 0 else None,
            'capture_count_all': capture_count_all,
            'distance_min_all': distance_min_all,
            'distance_mean_all': distance_mean_all,
            'command_mean': [float(x) for x in command_robot.mean(dim=0).detach().cpu().tolist()],
            'command_min': [float(x) for x in command_robot.min(dim=0).values.detach().cpu().tolist()],
            'command_max': [float(x) for x in command_robot.max(dim=0).values.detach().cpu().tolist()],
            'captured': captured,
            'goal_reached': goal_reached,
            'collision': collision,
            'timed_out': timed_out,
            'env_reset': env_reset,
            'env_reward': reward,
        }

        return self._make_obs(), reward, done, False, info

    def _project_robot_command(self, action_t):
        if os.getenv('PE_NONHOLONOMIC_PROJECT', '0') != '1':
            return action_t
        forward = torch.sigmoid(action_t[:, 0]) * float(os.getenv('PE_PROJECT_MAX_FORWARD', '0.8'))
        yaw_raw = (
            action_t[:, 1] * float(os.getenv('PE_PROJECT_LAT_TO_YAW', '0.5'))
            + action_t[:, 2] * float(os.getenv('PE_PROJECT_YAW_GAIN', '0.75'))
        )
        yaw = torch.tanh(yaw_raw) * float(os.getenv('PE_PROJECT_MAX_YAW', '0.6'))
        lateral = torch.zeros_like(forward)
        return torch.stack((forward, lateral, yaw), dim=1)

    def _make_obs(self, env_idx=None):
        """
        Build a batched observation dict, or one environment if env_idx is provided.
        """
        # Image: placeholder (rendering from Isaac Gym is expensive; use zeros)
        batch = self.num_envs if env_idx is None else 1
        if self.return_image:
            image = np.zeros((batch, self.img_size[0], self.img_size[1], 3), dtype=np.uint8)
        else:
            image = np.zeros((batch, 1, 1, 3), dtype=np.uint8)

        # Tokens: simple hash of task description
        lang = 'pursue the evader'
        token = np.full((batch, 1), hash(lang) % 1000, dtype=np.int32)

        # Future states: extract privileged prediction from the environment
        if self._current_priv_robot is not None:
            if env_idx is None:
                future_states = self._current_priv_robot.detach().cpu().numpy().astype(np.float32)
            else:
                future_states = self._current_priv_robot[env_idx:env_idx + 1].detach().cpu().numpy().astype(np.float32)
        else:
            future_states = np.zeros((batch, self.num_pred_steps, self.future_state_dim), dtype=np.float32)

        # Reshape if needed
        if future_states.ndim == 2:
            future_states = future_states.reshape(batch, self.num_pred_steps, self.future_state_dim)

        return {
            'image': image,
            'tokens': token,
            'future_states': future_states,
        }

    def render(self):
        """Not supported in headless mode."""
        pass

    def close(self):
        """Clean up gym resources."""
        pass
