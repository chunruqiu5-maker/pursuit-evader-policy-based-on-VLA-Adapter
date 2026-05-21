import numpy as np
try:
    import gymnasium as gym
except Exception:
    import gym


class RewardWrapper(gym.Wrapper):
    """Compute pursuit-evasion style reward when env does not provide one.

    Reward = w_succ * success + w_dist * (-distance) + w_col * (-collision) + w_energy * (-||action||^2)
    success is detected via info.get('caught') or distance<thresh.
    """

    def __init__(self, env, w_succ=10.0, w_dist=-1.0, w_col=-5.0, w_energy=-0.1, catch_threshold=0.2):
        super().__init__(env)
        self.w_succ = w_succ
        self.w_dist = w_dist
        self.w_col = w_col
        self.w_energy = w_energy
        self.catch_threshold = catch_threshold

    def step(self, action):
        obs, _, done, info = self.env.step(action)

        # try to extract necessary signals
        # distance: either provided in info or computed from obs keys
        dist = None
        if isinstance(info, dict):
            dist = info.get('target_distance', None) or info.get('distance', None)
            collision = info.get('collision', False) or info.get('hit', False)
            success = info.get('caught', False) or info.get('success', False)
        else:
            dist = None
            collision = False
            success = False

        # fallback: try obs fields
        if dist is None and isinstance(obs, dict):
            # try to compute from positions if present
            tp = obs.get('target_pos') or obs.get('evader_pos')
            rp = obs.get('robot_pos') or obs.get('agent_pos')
            try:
                if tp is not None and rp is not None:
                    tp = np.array(tp)
                    rp = np.array(rp)
                    dist = float(np.linalg.norm(tp - rp))
            except Exception:
                dist = None

        if dist is None:
            # unknown distance -> small penalty to avoid zero reward
            dist = 1.0

        # success detection by threshold
        if not success and dist <= self.catch_threshold:
            success = True

        # energy cost
        try:
            a = np.array(action, dtype=np.float32)
            energy = float((a ** 2).sum())
        except Exception:
            energy = 0.0

        r = 0.0
        if success:
            r += self.w_succ
        r += self.w_dist * dist
        if collision:
            r += self.w_col
        r += self.w_energy * energy

        # attach diagnostic info
        if isinstance(info, dict):
            info['_reward_components'] = {'success': float(success), 'distance': float(dist), 'collision': bool(collision), 'energy': float(energy)}

        return obs, float(r), done, info
