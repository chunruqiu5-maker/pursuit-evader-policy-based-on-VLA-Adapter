import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from isaacgym.torch_utils import get_euler_xyz


class _PropEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(42, 32),
            nn.LeakyReLU(),
        )
        self.conv_layers = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=8, padding=0),
            nn.LeakyReLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.LeakyReLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.LeakyReLU(),
            nn.Flatten(),
        )
        self.linear_output = nn.Sequential(
            nn.Linear(96, 10),
            nn.LeakyReLU(),
        )

    def forward(self, obs_hist):
        batch = obs_hist.shape[0]
        x = self.encoder(obs_hist.reshape(batch * 10, 42))
        x = x.reshape(batch, 10, 32).transpose(1, 2)
        x = self.conv_layers(x)
        return self.linear_output(x)


class CMSBlindAdapter:
    def __init__(
        self,
        ll_env,
        device,
        model_dir,
        min_forward_speed=None,
        max_forward_speed=None,
        turn_gain=None,
        yaw_command_gain=None,
        max_yaw_rate=None,
        lateral_speed_gain=None,
        reverse_turn_gain=None,
        action_gain=None,
        action_mode=None,
        flip_hips=None,
    ):
        self.ll_env = ll_env
        self.device = torch.device(device)
        self.model_dir = model_dir
        self.min_forward_speed = self._env_float('CMS_MIN_FORWARD_SPEED', min_forward_speed, 0.05)
        self.max_forward_speed = self._env_float('CMS_MAX_FORWARD_SPEED', max_forward_speed, 0.55)
        self.turn_gain = self._env_float('CMS_TURN_GAIN', turn_gain, 0.45)
        self.yaw_command_gain = self._env_float('CMS_YAW_COMMAND_GAIN', yaw_command_gain, 0.35)
        self.max_yaw_rate = self._env_float('CMS_MAX_YAW_RATE', max_yaw_rate, 0.4)
        self.lateral_speed_gain = self._env_float('CMS_LATERAL_SPEED_GAIN', lateral_speed_gain, 0.0)
        self.reverse_turn_gain = self._env_float('CMS_REVERSE_TURN_GAIN', reverse_turn_gain, 0.0)
        self.action_gain = self._env_float('CMS_ACTION_GAIN', action_gain, 1.6)
        self.action_mode = action_mode or os.getenv('CMS_ACTION_MODE', 'target_angle')
        self.flip_hips = self._env_bool('CMS_FLIP_HIPS', flip_hips, False)
        self.obs_dim = 42
        self.latent_dim = 10
        self.tsteps = 10
        print(
            "[CMSBlindAdapter] command mapping: "
            f"min_forward={self.min_forward_speed} max_forward={self.max_forward_speed} "
            f"turn_gain={self.turn_gain} yaw_command_gain={self.yaw_command_gain} "
            f"max_yaw_rate={self.max_yaw_rate} lateral_speed_gain={self.lateral_speed_gain} "
            f"reverse_turn_gain={self.reverse_turn_gain} action_gain={self.action_gain} "
            f"action_mode={self.action_mode} flip_hips={self.flip_hips}"
        )

        self.policy = torch.jit.load(os.path.join(model_dir, 'mlp_1200.pt'), map_location=self.device)
        self.policy.eval()

        mean = np.loadtxt(os.path.join(model_dir, 'mean1200.csv'))[0]
        var = np.loadtxt(os.path.join(model_dir, 'var1200.csv'))[0]
        self.base_mean = torch.tensor(mean[: self.obs_dim + self.latent_dim], dtype=torch.float32, device=self.device)
        self.base_var = torch.tensor(var[: self.obs_dim + self.latent_dim], dtype=torch.float32, device=self.device)
        self.base_mean[self.obs_dim :] = 0.0
        self.base_var[self.obs_dim :] = 1.0
        self.adapt_mean = torch.tensor(mean[: self.obs_dim * self.tsteps], dtype=torch.float32, device=self.device)
        self.adapt_var = torch.tensor(var[: self.obs_dim * self.tsteps], dtype=torch.float32, device=self.device)

        self.cms_action_mean = torch.tensor(
            [0.05, 0.8, -1.4, -0.05, 0.8, -1.4, 0.05, 0.8, -1.4, -0.05, 0.8, -1.4],
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        self.cms_action_std = torch.full((1, 12), 0.4, dtype=torch.float32, device=self.device)
        self.isaac_default_dof_pos = self.ll_env.default_dof_pos.to(self.device)
        self.isaac_action_scale = float(self.ll_env.cfg.control.action_scale)
        self.action_mean = torch.zeros((1, 12), dtype=torch.float32, device=self.device)
        self.action_std = torch.ones((1, 12), dtype=torch.float32, device=self.device)
        self.last_action = torch.zeros((self.ll_env.num_envs, 12), dtype=torch.float32, device=self.device)
        self.obs_history = None

        enc_ts = torch.jit.load(os.path.join(model_dir, 'prop_encoder_1200.pt'), map_location='cpu').eval()
        self.prop_encoder = _PropEncoder().to(self.device)
        with torch.no_grad():
            own = self.prop_encoder.state_dict()
            src = {k: v.detach().to(self.device) for k, v in enc_ts.named_parameters()}
            for key in own:
                own[key].copy_(src[key])
        self.prop_encoder.eval()

    def _env_float(self, name, value, default):
        if value is not None:
            return float(value)
        return float(os.getenv(name, default))

    def _env_bool(self, name, value, default):
        if value is not None:
            return bool(value)
        raw = os.getenv(name)
        if raw is None:
            return bool(default)
        return raw.lower() in ('1', 'true', 'yes', 'on')

    def _command_onehot(self):
        cmds = self.ll_env.commands[:, :3]
        forward_cmd = cmds[:, 0]
        lateral_cmd = cmds[:, 1]

        abs_forward = torch.abs(forward_cmd)
        lateral_abs = torch.abs(lateral_cmd)
        forward_speed = abs_forward + self.lateral_speed_gain * lateral_abs
        forward_speed = torch.clamp(forward_speed, min=self.min_forward_speed, max=self.max_forward_speed)

        forward_safe = torch.clamp(abs_forward, min=0.1)
        heading_error = torch.atan2(lateral_cmd, forward_safe)
        reverse_turn = torch.where(
            forward_cmd < -0.05,
            -self.reverse_turn_gain * torch.sign(lateral_cmd),
            torch.zeros_like(lateral_cmd),
        )
        turn_cmd = self.turn_gain * heading_error + self.yaw_command_gain * cmds[:, 2] + reverse_turn
        turn_cmd = torch.clamp(turn_cmd, -self.max_yaw_rate, self.max_yaw_rate)

        no_linear_command = torch.norm(cmds[:, :2], dim=1) < self.min_forward_speed
        forward_speed = torch.where(no_linear_command, torch.zeros_like(forward_speed), forward_speed)
        no_turn_command = no_linear_command & (torch.abs(cmds[:, 2]) < 0.05)
        turn_cmd = torch.where(no_turn_command, torch.zeros_like(turn_cmd), turn_cmd)

        return torch.stack((forward_speed - 0.5, turn_cmd, forward_speed - 0.5, turn_cmd), dim=1)

    def _build_obs42(self):
        roll, pitch, _ = get_euler_xyz(self.ll_env.base_quat)
        rpy = torch.stack((roll, pitch), dim=1)
        return torch.cat((
            rpy,
            self._to_cms_joint_pos(self.ll_env.dof_pos),
            self._to_cms_joint_pos(self.ll_env.dof_vel),
            self.last_action,
            self._command_onehot(),
        ), dim=1)

    def _reset_history_if_needed(self, obs42):
        reset_envs = (self.ll_env.episode_length_buf == 0).nonzero(as_tuple=False).flatten()
        if self.obs_history is None:
            self.obs_history = obs42.unsqueeze(1).repeat(1, self.tsteps, 1).clone()
            self.last_action = self.action_mean.repeat(self.ll_env.num_envs, 1).clone()
            return
        if len(reset_envs) > 0:
            self.obs_history[reset_envs] = obs42[reset_envs].unsqueeze(1).repeat(1, self.tsteps, 1)
            self.last_action[reset_envs] = self.action_mean.repeat(len(reset_envs), 1)

    def _normalize(self, x, mean, var):
        x = (x - mean) / torch.sqrt(var + 1e-8)
        return torch.clamp(x, -10.0, 10.0)

    def _to_cms_joint_pos(self, dof_pos):
        cms_pos = dof_pos.clone()
        if self.flip_hips:
            cms_pos[:, 0::3] *= -1.0
        return cms_pos

    def _cms_action_to_isaac_action(self, cms_action):
        if self.action_mode == 'gain':
            return torch.clamp(cms_action * self.action_gain, -4.0, 4.0)
        cms_target = cms_action * self.cms_action_std + self.cms_action_mean
        isaac_target = cms_target.clone()
        if self.flip_hips:
            isaac_target[:, 0::3] *= -1.0
        isaac_action = (isaac_target - self.isaac_default_dof_pos) / self.isaac_action_scale
        return torch.clamp(isaac_action, -4.0, 4.0)

    def __call__(self, _unused_obs=None):
        with torch.no_grad():
            obs42 = self._build_obs42()
            self._reset_history_if_needed(obs42)
            self.obs_history = torch.cat((self.obs_history[:, 1:, :], obs42.unsqueeze(1)), dim=1)

            adapt_in = self._normalize(
                self.obs_history.reshape(self.ll_env.num_envs, self.obs_dim * self.tsteps),
                self.adapt_mean.unsqueeze(0),
                self.adapt_var.unsqueeze(0),
            ).reshape(self.ll_env.num_envs, self.tsteps, self.obs_dim)
            latent = self.prop_encoder(adapt_in)

            policy_in = torch.cat((obs42, latent), dim=1)
            policy_in = self._normalize(policy_in, self.base_mean.unsqueeze(0), self.base_var.unsqueeze(0))
            cms_action = torch.clamp(self.policy(policy_in), -4.0, 4.0)
            isaac_action = self._cms_action_to_isaac_action(cms_action)
            self.last_action = cms_action.clone()
            return isaac_action
