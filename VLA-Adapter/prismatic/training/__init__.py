"""
Training subpackage init.

Keep imports lazy to avoid pulling in optional modeling dependencies when users only
need lightweight utilities (e.g. `prismatic.training.train_utils` from local HF checkpoints).
"""


def get_train_strategy(*args, **kwargs):  # pragma: no cover
    from .materialize import get_train_strategy as _f
    return _f(*args, **kwargs)


def Metrics(*args, **kwargs):  # pragma: no cover
    from .metrics import Metrics as _C
    return _C(*args, **kwargs)


def VLAMetrics(*args, **kwargs):  # pragma: no cover
    from .metrics import VLAMetrics as _C
    return _C(*args, **kwargs)
