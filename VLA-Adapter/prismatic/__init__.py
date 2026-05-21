"""
Prismatic package init.

Keep this module lightweight so that downstream code (e.g., local HF checkpoints that
`import prismatic.training...`) can be imported without pulling in the full modeling
stack (which may require optional deps).
"""


def available_model_names(*args, **kwargs):  # pragma: no cover
    from .models import available_model_names as _f
    return _f(*args, **kwargs)


def available_models(*args, **kwargs):  # pragma: no cover
    from .models import available_models as _f
    return _f(*args, **kwargs)


def get_model_description(*args, **kwargs):  # pragma: no cover
    from .models import get_model_description as _f
    return _f(*args, **kwargs)


def load(*args, **kwargs):  # pragma: no cover
    from .models import load as _f
    return _f(*args, **kwargs)
