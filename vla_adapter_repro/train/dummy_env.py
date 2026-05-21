import numpy as np
try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:
    import gym
    from gym import spaces


class DummyVLAEnv(gym.Env):
    """Simple dummy env that returns obs dict with camera, language, future_states.

    Action space: Box(-1,1,shape=(7,))
    """

    def __init__(self, img_size=(240, 320), future_steps=5, state_dim=6):
        super().__init__()
        self.img_size = img_size
        self.future_steps = future_steps
        self.state_dim = state_dim
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(7,), dtype=np.float32)
        # observation is arbitrary here
        self.observation_space = spaces.Dict({
            'camera': spaces.Box(0, 255, shape=(img_size[0], img_size[1], 3), dtype=np.uint8),
            'language': spaces.Box(0, 1, shape=(1,), dtype=np.int32),
            'future_states': spaces.Box(-np.inf, np.inf, shape=(future_steps, state_dim), dtype=np.float32),
        })

    def reset(self, **kwargs):
        # accept gym/gymnasium kwargs like seed/options
        obs = self._make_obs()
        return obs

    def step(self, action, **kwargs):
        # accept optional kwargs for compatibility
        obs = self._make_obs()
        reward = float(-np.linalg.norm(action))
        done = False
        info = {'dummy': True}
        return obs, reward, done, info

    def _make_obs(self):
        img = np.random.randint(0, 256, size=(self.img_size[0], self.img_size[1], 3), dtype=np.uint8)
        lang = 'pursue target'
        future = np.random.randn(self.future_steps, self.state_dim).astype(np.float32)
        return {'camera': img, 'language': lang, 'future_states': future}
