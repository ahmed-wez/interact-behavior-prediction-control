"""Lossless cache exchange for one explicitly identified frozen model and convention."""
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def ordered_histories(histories):
    keys = sorted(histories)
    digest = hashlib.sha256()
    for key in keys:
        if not key or len(key)>8192 or not all(type(t) is int and 0<=t<151936 for t in key):
            raise ValueError('invalid prefix')
        digest.update(struct.pack('<I',len(key)))
        digest.update(struct.pack(f'<{len(key)}I',*key))
    if len(set(keys))!=len(keys) or not 0<len(keys)<=30000:
        raise ValueError('invalid history inventory')
    return keys, digest.hexdigest()


def write_cache(folder, states, identity):
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    keys, history_sha = ordered_histories(states)
    array = np.stack([states[k] for k in keys])
    if array.dtype!=np.dtype('<f4') or array.shape!=(len(keys),896) or not np.isfinite(array).all():
        raise ValueError('invalid frozen activations')
    data = array.tobytes(order='C')
    (folder/'states.f32').write_bytes(data)
    receipt = dict(identity=identity, history_sha256=history_sha, rows=len(keys),
                   bytes=len(data), states_sha256=hashlib.sha256(data).hexdigest())
    (folder/'manifest.json').write_text(json.dumps(receipt,sort_keys=True)+'\n')
    return receipt


def read_cache(folder, histories, identity, expected):
    """Expected manifest is pinned by the consuming study after independent retrieval."""
    folder = Path(folder)
    actual = json.loads((folder/'manifest.json').read_bytes())
    keys, history_sha = ordered_histories(histories)
    size = len(keys)*896*4
    path = folder/'states.f32'
    if (actual!=expected or actual['identity']!=identity or actual['history_sha256']!=history_sha
            or actual['rows']!=len(keys) or actual['bytes']!=size or path.stat().st_size!=size):
        raise ValueError('cache identity mismatch')
    data = path.read_bytes()
    if len(data)!=size or hashlib.sha256(data).hexdigest()!=actual['states_sha256']:
        raise ValueError('cache payload mismatch')
    array = np.frombuffer(data,dtype='<f4').reshape(len(keys),896)
    if not np.isfinite(array).all():
        raise ValueError('nonfinite cache')
    return dict(zip(keys,array,strict=True))
