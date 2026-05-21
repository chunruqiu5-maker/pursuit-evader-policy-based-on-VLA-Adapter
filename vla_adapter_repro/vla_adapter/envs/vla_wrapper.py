import numpy as np
try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:
    import gym
    from gym import spaces
from PIL import Image
import hashlib


def _to_np(x):
    import torch
    if isinstance(x, torch.Tensor):
        return x.cpu().numpy()
    return np.array(x)


class VLAAdapterWrapper(gym.Wrapper):
    """Wrap arbitrary env to provide obs dict with keys: image, tokens, future_states.

    All outputs include a leading batch dimension (B=1) to match training pipeline expectations.
    If privileged future info is missing, zeros are returned for `future_states`.
    """

    def __init__(self, env, img_size=(224, 224), future_steps=5, state_dim=6, token_len=10, vocab_size=1000):
        super().__init__(env)
        self.img_size = img_size
        self.future_steps = future_steps
        self.state_dim = state_dim
        self.token_len = token_len
        self.vocab_size = vocab_size

        self.observation_space = spaces.Dict({
            'image': spaces.Box(0, 255, shape=(1, img_size[0], img_size[1], 3), dtype=np.uint8),
            'tokens': spaces.Box(0, vocab_size - 1, shape=(1, token_len), dtype=np.int32),
            'future_states': spaces.Box(-np.inf, np.inf, shape=(1, future_steps, state_dim), dtype=np.float32),
        })

    def _extract_image(self, obs):
        # try common keys
        candidates = []
        if isinstance(obs, dict):
            for k in ['image', 'rgb', 'camera', 'rgb_obs', 'rgb_static', 'rgb_gripper']:
                v = obs.get(k, None)
                if v is not None:
                    candidates.append(v)
            # nested rgb_obs dict
            if 'rgb_obs' in obs and isinstance(obs['rgb_obs'], dict):
                for k in ['rgb_static', 'rgb_gripper']:
                    v = obs['rgb_obs'].get(k, None)
                    if v is not None:
                        candidates.append(v)
        else:
            candidates.append(obs)

        for v in candidates:
            arr = _to_np(v)
            if arr is None:
                continue
            # expect HWC
            if arr.ndim == 3 and arr.shape[2] in (3, 4):
                return self._resize_image(arr)
            # CHW
            if arr.ndim == 3 and arr.shape[0] in (3, 4):
                arr = np.transpose(arr, (1, 2, 0))
                return self._resize_image(arr)

        # fallback: white image
        return np.zeros((self.img_size[0], self.img_size[1], 3), dtype=np.uint8)

    def _resize_image(self, arr):
        img = arr.astype(np.uint8)
        im = Image.fromarray(img)
        im = im.resize((self.img_size[1], self.img_size[0]))
        return np.array(im)

    def _extract_tokens(self, obs):
        # if language string present, simple hash-tokenize
        if isinstance(obs, dict):
            lang = obs.get('language') or obs.get('text') or obs.get('tokens')
            if isinstance(lang, str):
                toks = []
                for w in lang.split()[: self.token_len]:
                    h = int(hashlib.md5(w.encode('utf-8')).hexdigest(), 16) % self.vocab_size
                    toks.append(h)
                # pad
                while len(toks) < self.token_len:
                    toks.append(0)
                return np.array(toks, dtype=np.int32)
            if isinstance(lang, (list, tuple, np.ndarray)):
                arr = np.array(lang, dtype=np.int32)
                if arr.ndim == 0:
                    arr = arr.reshape(1)
                # truncate/pad
                if arr.size >= self.token_len:
                    return arr[: self.token_len]
                pad = np.zeros(self.token_len - arr.size, dtype=np.int32)
                return np.concatenate([arr, pad], axis=0)

        # default zero tokens
        return np.zeros((self.token_len,), dtype=np.int32)

    def _extract_future(self, obs):
        if isinstance(obs, dict):
            for k in ['future_states', 'privileged', 'evader_future', 'future']:
                v = obs.get(k, None)
                if v is not None:
                    arr = _to_np(v).astype(np.float32)
                    # expected (N, state_dim)
                    if arr.ndim == 1:
                        arr = arr.reshape(1, -1)
                    N = arr.shape[0]
                    if N >= self.future_steps:
                        return arr[: self.future_steps, : self.state_dim]
                    # pad
                    pad = np.zeros((self.future_steps - N, self.state_dim), dtype=np.float32)
                    if arr.shape[1] < self.state_dim:
                        # pad state dim
                        extra = np.zeros((arr.shape[0], self.state_dim - arr.shape[1]), dtype=np.float32)
                        arr = np.concatenate([arr, extra], axis=1)
                    return np.concatenate([arr, pad], axis=0)

        # default zeros
        return np.zeros((self.future_steps, self.state_dim), dtype=np.float32)

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        return self.observation(obs)

    def step(self, action):
        # accept batch or single action
        import numpy as _np
        a = action
        if _np.asarray(a).ndim > 1 and a.shape[0] == 1:
            a = a[0]
        next_obs, reward, done, info = self.env.step(a)
        return self.observation(next_obs), reward, done, info

    def observation(self, obs):
        img = self._extract_image(obs)
        toks = self._extract_tokens(obs)
        fut = self._extract_future(obs)

        # add batch dim
        img = np.expand_dims(img, axis=0)
        toks = np.expand_dims(toks, axis=0)
        fut = np.expand_dims(fut, axis=0)

        return {'image': img, 'tokens': toks, 'future_states': fut}
