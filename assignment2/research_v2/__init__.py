"""Isolated, pre-registered research extension; frozen course APIs are unchanged.

The runner exports are lazy so importing role/feature helpers does not load the
experiment runner or touch local dataset files.
"""

__all__ = [
    "ManualRolling",
    "development",
    "final_evaluation",
    "fit_with_role_filter",
    "freeze_final",
    "initialize_b0_manifest",
    "load_locked_models",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from . import experiments

    return getattr(experiments, name)
