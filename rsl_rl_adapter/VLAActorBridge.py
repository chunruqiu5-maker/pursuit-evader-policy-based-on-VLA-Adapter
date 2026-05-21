import torch
import torch.nn as nn
from torch.distributions import Normal

import sys
sys.path.append('/root/vla_adapter_repro')
from vla_adapter.model import PrivilegedVLAAdapter


class VLAActorBridge(nn.Module):
    """Bridge to use PrivilegedVLAAdapter as an actor in rsl_rl framework.

    Exposes an interface similar to rsl_rl.modules.ActorCritic actor part:
    - update_distribution(observations)
    - act(observations)
    - act_inference(observations)
    - get_actions_log_prob(actions)
    - evaluate(critic_observations)

    observations: expected to be a dict with keys 'image'(B,3,H,W), 'tokens'(B,L), 'future_states'(B,N,D)
    """

    def __init__(self, num_actor_obs=None, num_critic_obs=None, num_actions=7, device='cpu', **kwargs):
        super().__init__()
        self.device = torch.device(device)
        # policy network
        self.policy = PrivilegedVLAAdapter(action_dim=num_actions).to(self.device)
        # small std parameter
        self.std = nn.Parameter(0.5 * torch.ones(num_actions, device=self.device))
        self.distribution = None

    def _unpack_obs(self, observations):
        # observations may be dict or tensor; support dict
        if isinstance(observations, dict):
            img = observations.get('image')
            toks = observations.get('tokens')
            fut = observations.get('future_states', None)
            # ensure tensors on device
            if isinstance(img, (list, tuple)):
                img = torch.tensor(img)
            if isinstance(toks, (list, tuple)):
                toks = torch.tensor(toks)
            if isinstance(fut, (list, tuple)):
                fut = torch.tensor(fut)

            if img is not None:
                img = img.to(self.device)
            if toks is not None:
                toks = toks.to(self.device)
            if fut is not None:
                fut = fut.to(self.device)
            return img, toks, fut
        else:
            raise ValueError('Unsupported observation format for VLAActorBridge')

    def update_distribution(self, observations):
        img, toks, fut = self._unpack_obs(observations)
        mean = self.policy(img, toks, future_states=fut)
        std = self.std
        self.distribution = Normal(mean, std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def act_inference(self, observations):
        img, toks, fut = self._unpack_obs(observations)
        mean = self.policy(img, toks, future_states=fut)
        return mean

    def get_actions_log_prob(self, actions):
        if self.distribution is None:
            raise RuntimeError('Call update_distribution before get_actions_log_prob')
        return self.distribution.log_prob(actions).sum(dim=-1)

    def evaluate(self, critic_observations):
        # Not implemented: user can supply external critic
        raise NotImplementedError('evaluate not implemented in VLAActorBridge')


if __name__ == '__main__':
    # simple smoke test
    import torch
    bridge = VLAActorBridge(num_actions=7, device='cpu')
    B = 2
    img = torch.randn(B, 3, 224, 224)
    toks = torch.randint(0, 1000, (B, 10))
    fut = torch.randn(B, 5, 6)
    obs = {'image': img, 'tokens': toks, 'future_states': fut}
    mean = bridge.act_inference(obs)
    print('mean shape', mean.shape)
    actions = bridge.act(obs)
    print('actions shape', actions.shape)
    # test logprob
    bridge.update_distribution(obs)
    lp = bridge.get_actions_log_prob(actions)
    print('logprob shape', lp.shape)
