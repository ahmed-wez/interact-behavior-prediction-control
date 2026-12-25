"""Prospective feature-generator acquisition contract, not a prevention guarantee."""

NAMES=tuple(f'model.layers.{layer}.mlp.gate_proj.weight' for layer in (7,19))
SHAPE=(4864,896)
PARAMETER_COUNT=2*4864*896


def parameter_names():
    return NAMES


def verify_parameters(model):
    named={name:model.get_parameter(name) for name in NAMES}
    if any(tuple(p.shape)!=SHAPE for p in named.values()):
        raise ValueError('Requires the same approved Qwen2.5-0.5B gate projections')
    return named
