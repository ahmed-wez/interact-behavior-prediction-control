"""Read a hash-pinned endpoint from a mounted, independently audited parent."""
import hashlib
import io
from pathlib import Path
import zipfile

NAMES = ('model.layers.7.mlp.down_proj.weight','model.layers.19.mlp.down_proj.weight')
REFS = {181110:'PRIVATE_PARENT_f94ec23bc38c',
        181111:'PRIVATE_PARENT_081a79500348'}


def read_member(archive_path, spec):
    if archive_path.stat().st_size != spec['archive_bytes']:
        raise ValueError('Parent archive length mismatch')
    with archive_path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=spec['archive_sha256']:
            raise ValueError('Parent archive SHA mismatch')
    member = 'output/parent_final.npz'
    with zipfile.ZipFile(archive_path) as archive:
        if archive.namelist().count(member)!=1 or archive.getinfo(member).file_size!=34865780:
            raise ValueError('Ambiguous or unexpected parent checkpoint')
        body = archive.read(member)
    if hashlib.sha256(body).hexdigest()!=spec['checkpoint_sha256']:
        raise ValueError('Wrong checkpoint bytes')
    with zipfile.ZipFile(io.BytesIO(body)) as nested:
        if [(i.filename,i.file_size) for i in nested.infolist()]!=[(n+'.npy',17432704) for n in NAMES]:
            raise ValueError('Wrong checkpoint members')
    return body


def load_endpoint(model, spec, seed, check):
    from v43_full_selected_overlay_v94 import remote_guard
    remote_guard()
    import numpy as np
    import torch
    from continued_learning_model_v96 import named_sha
    assert spec['ref']==REFS[seed] and torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
    assert not model.training and all(not w.requires_grad for w in model.parameters())
    paths=[p for p in Path('/kaggle/input').rglob('pilot_results.zip')
           if p.is_file() and p.stat().st_size==spec['archive_bytes']]
    assert len(paths)==1
    check()
    body=read_member(paths[0],spec)
    with np.load(io.BytesIO(body),allow_pickle=False) as arrays, torch.no_grad():
        for n in NAMES:
            x=arrays[n]
            w=model.get_parameter(n)
            assert x.shape==(896,4864) and x.dtype==np.dtype('<f4') and np.isfinite(x).all()
            assert tuple(w.shape)==x.shape and w.dtype==torch.float32
            w.copy_(torch.from_numpy(x).to(w.device))
    actual=named_sha({n:model.get_parameter(n) for n in NAMES})
    assert actual==spec['named_sha256']
    check()
    return dict(ref=spec['ref'], checkpoint_sha256=spec['checkpoint_sha256'],named_sha256=actual)
