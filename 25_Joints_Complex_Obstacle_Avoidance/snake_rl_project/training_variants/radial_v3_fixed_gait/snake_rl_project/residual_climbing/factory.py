"""Build the right env type for a checkpoint's config profile."""
from .environment import ResidualClimbEnv


def make_environment(config, **kwargs):
    if config.get("profile") == "local_residual_v2":
        from .local_environment import LocalResidualClimbEnv
        return LocalResidualClimbEnv(config, **kwargs)
    return ResidualClimbEnv(config, **kwargs)
