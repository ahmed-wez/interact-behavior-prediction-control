"""Unfrozen pinned own-Kaggle input loader; CPU NPZ algebra has no neural backend."""
from pathlib import Path, PurePosixPath
import hashlib, io, json, re, stat, zipfile
import numpy as np
from v43_full_selected_overlay_v94 import remote_guard
NAMES=[f'model.layers.{s}.mlp.down_proj.weight' for s in (7,19)]
REFERENCE_BINARY='88af5f66c48dec51c682599170f91a65c7d78d9da7d1c08a5f356a6240f933bd'
REFERENCE_NAMED='1e65c0de6e3ca4d16c7e0d3c806e62a35edd295b23282ab6195bf638f50d27d3'


def file_sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read_arrays(body,binary_sha,named_sha):
    assert len(body)==34865780 and hashlib.sha256(body).hexdigest()==binary_sha
    with np.load(io.BytesIO(body),allow_pickle=False) as z:
        assert z.files==NAMES
        result={n:z[n] for n in NAMES}
    h=hashlib.sha256()
    for name,value in result.items():
        assert value.shape==(896,4864) and value.dtype==np.float32 and np.isfinite(value).all()
        h.update(name.encode()+b'\0');h.update(value.tobytes())
    assert h.hexdigest()==named_sha
    return result


def bounded_members(z):
    entries=z.infolist()
    assert len(entries)<5000 and len({v.filename for v in entries})==len(entries)
    assert sum(v.file_size for v in entries)<=512*1024**2
    for v in entries:
        p=PurePosixPath(v.filename)
        assert p.parts and not p.is_absolute() and '..' not in p.parts
        assert '\\' not in v.filename and '\x00' not in v.filename and not re.match(r'^[A-Za-z]:',v.filename)
        assert p.as_posix()==v.filename.rstrip('/') and not stat.S_ISLNK(v.external_attr>>16)


def load_remote(check):
    remote_guard()  # BEFORE input discovery; never upload a private checkpoint substitute.
    assert Path('/kaggle/input').is_dir() and len(PARENTS)==7
    by_size={p['archive_bytes']:p for p in PARENTS};assert len(by_size)==7
    matches={p['protocol']:[] for p in PARENTS}
    for path in Path('/kaggle/input').rglob('pilot_results.zip'):
        check()
        if not path.is_file():continue
        spec=by_size.get(path.stat().st_size)
        if spec and file_sha(path)==spec['archive_sha256']:matches[spec['protocol']].append(path)
    assert all(len(v)==1 for v in matches.values()), 'All7 exact private source archives required'
    endpoints=[];reference=None;proof=[]
    for spec in PARENTS:
        check();archive=matches[spec['protocol']][0]
        with zipfile.ZipFile(archive) as z:
            bounded_members(z)
            integrity=json.loads(z.read('output/parameter_integrity.json'))
            assert integrity['initial_selected_named_sha256']==REFERENCE_NAMED
            assert integrity['final_selected_named_sha256']==spec['endpoint_named_sha256']
            assert integrity['final_checkpoint_sha256']==spec['endpoint_npz_sha256']
            assert integrity['final_unchanged_during_qualification'] and integrity['only_existing_selected_weights_trained']
            endpoint=read_arrays(z.read('output/derivative_96/parameter_state.npz'),
                spec['endpoint_npz_sha256'],spec['endpoint_named_sha256'])
            if spec['protocol']=='qwen_task_scope_training_v100_s202004_new_only_fixed':
                reference=read_arrays(z.read('output/derivative_0/parameter_state.npz'),REFERENCE_BINARY,REFERENCE_NAMED)
        endpoints.append(endpoint);proof.append(dict(**spec,exact_archive_found=True,
            binary_and_named_tensors_verified=True,common_initial_named_sha256=REFERENCE_NAMED))
    assert reference is not None
    return reference,endpoints,dict(parents=proof,reference_binary_sha256=REFERENCE_BINARY,
        reference_named_sha256=REFERENCE_NAMED,exact_own_private_kernel_sources=True,
        no_credentials_or_checkpoint_upload=True,no_healthy_parent_or_new_learning_qualification=True)
PARENTS=json.loads('[{"protocol":"qwen_task_scope_training_v100_s201004_new_only_varied","kernel":"PRIVATE_PARENT_e3bf31fb2925","exact_version":1,"archive_bytes":310297712,"archive_sha256":"d6506c05cae617f89b6db5766f35dccd7633cc164e5eea30732200c62523aa80","endpoint_npz_sha256":"7fbf23fce60be36b3975870298a29f82d9a0d33d967df4b6a8d2b990c70abad8","endpoint_named_sha256":"49e27e3cab183845f70b7fa82ead2e636cee5d9da5909e9d19845afdd0508763"},{"protocol":"qwen_task_scope_training_v100_s201004_rehearsal_fixed","kernel":"PRIVATE_PARENT_2d71389c9612","exact_version":1,"archive_bytes":310371165,"archive_sha256":"501b9e8ef7e65061d59330fd8ff3e59bf193b0fc63c5a80f6e6ad089a3dc65fd","endpoint_npz_sha256":"7903295fb380c98d6af3a5bf79e0186e6ab16df8f2aff960bf190ae6863598f3","endpoint_named_sha256":"f8bb58c7eafa789e583e3dcf9c58036feb2e496bf3d403a5493cffa75ba78b97"},{"protocol":"qwen_task_scope_training_v100_s201004_rehearsal_varied","kernel":"PRIVATE_PARENT_06155d17ba60","exact_version":1,"archive_bytes":310387556,"archive_sha256":"c860d59890b0fd05dc17efb50785992da34b7acdce508466defbbddd56135f72","endpoint_npz_sha256":"a440e74bde2d08b93a5e22a794d2cbe015e9c459062b9b79391f0226590411ab","endpoint_named_sha256":"9700e2576428b54b64c5de790e8ab9ff74f489e51f068ef6e33310660e2df0d8"},{"protocol":"qwen_task_scope_training_v100_s202004_new_only_fixed","kernel":"PRIVATE_PARENT_4499deb8ad3d","exact_version":1,"archive_bytes":310250161,"archive_sha256":"0f05b32e664d6adae1c3dc7fb1deac1590a2beb359e26f974f018d7411cc52a8","endpoint_npz_sha256":"e1bf9185473ab18a6105e210d2b90fa583c6dd27fc92a86027ad219951403195","endpoint_named_sha256":"c9deedb891cde14778b8857e99786eeeb8f97caa98fb8cf91de0c002700fc5c8"},{"protocol":"qwen_task_scope_training_v100_s202004_new_only_varied","kernel":"PRIVATE_PARENT_70b8cb48a76c","exact_version":1,"archive_bytes":310330667,"archive_sha256":"e5149cef6aab89e9fb00d81cfd956391b6d0931d240395838bcc3d2e3d1b1e6d","endpoint_npz_sha256":"75105d61162726c301afecdb25c30d6bb109864222a8652f5ad0eabd1ed19dde","endpoint_named_sha256":"dabb8fb38541516d8b4f85c50ce4ad48ef493dffabb7d64774ba48163f5269e9"},{"protocol":"qwen_task_scope_training_v100_s202004_rehearsal_fixed","kernel":"PRIVATE_PARENT_a857a0656c17","exact_version":1,"archive_bytes":310396959,"archive_sha256":"78bee8e7efdc0a0b2c53e2d65df5dd87a595f2f92315de3098272fbea312b577","endpoint_npz_sha256":"804bc91b917ebbd775d1bfd5db3173fc6cb6d04b4772f168357f00b793599b03","endpoint_named_sha256":"1966010724c83fa924cf38ca9cf13097e7da40608cf57308a997a6689dd418a6"},{"protocol":"qwen_task_scope_training_v100_s202004_rehearsal_varied","kernel":"PRIVATE_PARENT_126365c55392","exact_version":1,"archive_bytes":310512128,"archive_sha256":"085ec936b197ff7eb5ed7f1043456420cccac9f2bee1c72eb4a8c0b26c5e6663","endpoint_npz_sha256":"0645eecccdf0f141d0c0ffeceae0787b9c720287e510e915721c5e041c05ad77","endpoint_named_sha256":"8f6a9005ad4e5d1dba038b8403039067062fef2fdb033dc5e8e91ad39ad82fbf"}]')
