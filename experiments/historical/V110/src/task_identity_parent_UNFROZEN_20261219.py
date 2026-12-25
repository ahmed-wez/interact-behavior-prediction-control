"""Exact existing own-account V102 states; no model operations locally."""
from pathlib import Path, PurePosixPath
import hashlib, json, re, stat, zipfile, io
from v43_full_selected_overlay_v94 import remote_guard

REF='PRIVATE_PARENT_3023a9c71bdf'
ARCHIVE_BYTES=301442043
ARCHIVE_SHA='5db7b80f8f47a5cb01696e1d8a5b6d14b1a1a0690e083daf776e509b71a4350e'
SPECS={
    'initial':dict(member='output/derivative_0/parameter_state.npz',bytes=34865780,
        sha256='88af5f66c48dec51c682599170f91a65c7d78d9da7d1c08a5f356a6240f933bd',
        named_sha256='1e65c0de6e3ca4d16c7e0d3c806e62a35edd295b23282ab6195bf638f50d27d3'),
    'endpoint':dict(member='output/derivative_96/parameter_state.npz',bytes=34865780,
        sha256='0474bc674867f5b2e429d6fc29ec82305b82850b57c078e0c0300a2a6dbcb3f3',
        named_sha256='c9b750ad40ea3b90b810f77ba791e122762dc2b130cd2251605871691ed357a1')}
NAMES=('model.layers.7.mlp.down_proj.weight','model.layers.19.mlp.down_proj.weight')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def extract_own_mount(output, check):
    remote_guard()
    assert Path('/kaggle/input').is_dir(), 'Exact own private parent mount, never upload private weights'
    output=Path(output)
    assert not output.exists() and not output.is_symlink()
    found=[]
    for p in Path('/kaggle/input').rglob('pilot_results.zip'):
        check()
        if p.is_file() and p.stat().st_size==ARCHIVE_BYTES and sha(p)==ARCHIVE_SHA:
            found.append(p)
    assert len(found)==1
    output.mkdir(parents=True)
    with zipfile.ZipFile(found[0]) as archive:
        entries=archive.infolist()
        assert len(entries)<5000 and sum(v.file_size for v in entries)<=2*1024**3
        assert len({v.filename for v in entries})==len(entries)
        for entry in entries:
            p=PurePosixPath(entry.filename)
            assert p.parts and not p.is_absolute() and '..' not in p.parts
            assert '\\' not in entry.filename and '\x00' not in entry.filename
            assert p.as_posix()==entry.filename.rstrip('/') and not re.match(r'^[A-Za-z]:',entry.filename)
            assert not stat.S_ISLNK(entry.external_attr>>16)
        for state,spec in SPECS.items():
            check()
            info=archive.getinfo(spec['member'])
            assert info.file_size==spec['bytes']
            body=archive.read(info)
            assert hashlib.sha256(body).hexdigest()==spec['sha256']
            with zipfile.ZipFile(io.BytesIO(body)) as nested:
                assert [(i.filename,i.file_size) for i in nested.infolist()]==[(n+'.npy',17432704) for n in NAMES]
                assert nested.testzip() is None
            with (output/(state+'.npz')).open('xb') as f:
                f.write(body)
    return dict(ref=REF,archive_bytes=ARCHIVE_BYTES,archive_sha256=ARCHIVE_SHA,
                states=SPECS,exact_own_private_kernel_source=True,no_checkpoint_upload=True,
                original_V102_technical_failures_unchanged=True,
                reuse_scope='Fixed-weight causal diagnosis only; fresh numerical checks required; not healthy structural prevention parent')


def load_state(model, folder, state):
    remote_guard()  # BEFORE any neural backend import or parameter operation.
    import numpy as np
    import torch
    from continued_learning_model_v96 import named_sha
    assert state in SPECS and torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    path=Path(folder)/(state+'.npz')
    assert path.is_file() and not path.is_symlink()
    assert path.stat().st_size==SPECS[state]['bytes'] and sha(path)==SPECS[state]['sha256']
    with np.load(path,allow_pickle=False) as arrays,torch.no_grad():
        assert arrays.files==list(NAMES)
        for name in NAMES:
            value=arrays[name]
            assert value.dtype==np.dtype('<f4') and value.shape==(896,4864) and np.isfinite(value).all()
            parameter=model.get_parameter(name)
            assert parameter.shape==value.shape and parameter.dtype==torch.float32 and not parameter.requires_grad
            parameter.copy_(torch.from_numpy(value).to(device=parameter.device))
    actual=named_sha({name:model.get_parameter(name) for name in NAMES})
    assert actual==SPECS[state]['named_sha256']
    return dict(state=state,binary_sha256=SPECS[state]['sha256'],selected_named_sha256=actual)
