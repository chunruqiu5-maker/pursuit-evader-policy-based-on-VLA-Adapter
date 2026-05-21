"""Smoke test: create DummyVLAEnv, wrap with VLAAdapterWrapper and print obs repr."""
from train.dummy_env import DummyVLAEnv
from vla_adapter.envs.vla_wrapper import VLAAdapterWrapper


def main():
    env = DummyVLAEnv()
    wrapped = VLAAdapterWrapper(env)
    obs = wrapped.reset()
    print('OBS_REPR_START')
    print(repr(obs))
    print('OBS_REPR_END')

    # step once
    action = wrapped.action_space.sample()
    next_obs, r, d, info = wrapped.step(action)
    print('STEP_OBS_REPR_START')
    print(repr(next_obs))
    print('STEP_OBS_REPR_END')


if __name__ == '__main__':
    main()
