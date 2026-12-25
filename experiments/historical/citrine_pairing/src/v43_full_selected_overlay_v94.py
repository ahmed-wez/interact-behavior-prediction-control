"""UNFROZEN full-matrix continued-learning component for the V43 branch.

Substitutes the existing layer7/19 down-projection weights; it adds no hidden
units or functional model parameters. Frozen public copies are retained only
for zero-equivalence and exact restoration. This avoids assuming that a small
low-rank adapter can learn the genuinely new game functions. No neural test,
healthy parent, feasible runtime, predictor or warning result is established.
"""
from pathlib import Path
import hashlib

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
SITES = (7, 19)
PARAMETER_COUNT = 8716288
PARENT_BINARY_SHA256 = 'c060c83d839a2e7efb01dacb064f579696b7b9bab3ed32a637a0f19b8156635f'


def remote_guard():
    if not (Path('/kaggle/input').is_dir() or Path('/content').is_dir()):
        raise RuntimeError('Approved own-account remote T4 only; no local neural operations')


def parameter_names():
    return [f'model.layers.{site}.mlp.down_proj.weight' for site in SITES]


def attach(model):
    remote_guard()  # Refuse before importing a neural backend locally.
    import torch
    import torch.nn.functional as F
    c = model.config
    assert c._commit_hash == REVISION and c.model_type == 'qwen2'
    assert (c.hidden_size, c.intermediate_size, c.num_hidden_layers, c.vocab_size) == (896, 4864, 24, 151936)
    assert c._attn_implementation == 'eager' and not torch.backends.cuda.matmul.allow_tf32
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
    assert all(not p.requires_grad and p.dtype == torch.float32 for p in model.parameters())
    for site in SITES:
        original = model.get_submodule(f'model.layers.{site}.mlp.down_proj')
        assert type(original) is torch.nn.Linear and original.bias is None
        assert tuple(original.weight.shape) == (896, 4864) and original.weight.is_cuda
        assert not hasattr(original, 'base')

    class FullWeightSubstitution(torch.nn.Module):
        def __init__(self, base):
            super().__init__(); self.base = base
            self.weight = torch.nn.Parameter(base.weight.detach().clone(), requires_grad=False)
            self.substitution_enabled = True
        def forward(self, value):
            return F.linear(value, self.weight, None) if self.substitution_enabled else self.base(value)

    for site in SITES:
        mlp = model.get_submodule(f'model.layers.{site}.mlp')
        mlp.down_proj = FullWeightSubstitution(mlp.down_proj)
    names = parameter_names()
    assert sum(model.get_parameter(n).numel() for n in names) == PARAMETER_COUNT
    return names


def load_exact_v43_parent(model, checkpoint):
    remote_guard()
    import torch
    path = Path(checkpoint)
    assert path.is_file() and not path.is_symlink()
    with path.open('rb') as f:
        binary_sha = hashlib.file_digest(f, 'sha256').hexdigest()
    assert binary_sha == PARENT_BINARY_SHA256, 'Only exact V43 protected FINAL, never V29 or the failed V41 intermediate'
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert list(state) == ['0.weight', '1.weight']
    raw = hashlib.sha256()
    for index, name in enumerate(parameter_names()):
        value = state[f'{index}.weight']
        assert value.dtype == torch.float32 and tuple(value.shape) == (896, 4864)
        assert torch.isfinite(value).all()
        target = model.get_parameter(name)
        assert not target.requires_grad and tuple(target.shape) == tuple(value.shape)
        raw.update(f'{index}.weight'.encode()+b'\0'); raw.update(value.contiguous().numpy().tobytes())
        with torch.no_grad(): target.copy_(value.to(target.device))
    return dict(parent_binary_sha256=binary_sha, selected_raw_named_sha256=raw.hexdigest(),
                selected_parameters=PARAMETER_COUNT, source_parent='V43 protected FINAL',
                numerical_and_full_generation_qualification_still_required=True)


def detach(model):
    remote_guard()
    for site in SITES:
        mlp = model.get_submodule(f'model.layers.{site}.mlp')
        wrapped = mlp.down_proj
        assert hasattr(wrapped, 'base') and hasattr(wrapped, 'substitution_enabled')
        mlp.down_proj = wrapped.base
