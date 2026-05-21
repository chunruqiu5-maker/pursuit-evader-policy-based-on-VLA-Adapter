"""
VLA subpackage init.

Keep imports lazy so that lightweight constants/utils can be imported without requiring
the full modeling stack (useful for local HF checkpoint code paths).
"""


def get_vla_dataset_and_collator(*args, **kwargs):  # pragma: no cover
    from .materialize import get_vla_dataset_and_collator as _f
    return _f(*args, **kwargs)
