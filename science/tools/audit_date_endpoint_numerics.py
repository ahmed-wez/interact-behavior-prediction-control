"""Replay four full-vocabulary cells from a single frozen date endpoint."""
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np


def replay_cells(archive, prefix, report, state, ids, forced):
    if len(ids) != 8 or len(set(ids)) != 8 or len(forced) != 8:
        raise ValueError('Invalid numerical fixture')
    if not (report['complete'] and report['passed'] and len(report['cells']) == 4):
        raise ValueError('Incomplete endpoint numerical gate')
    worst = 0.
    for step, cell in enumerate(report['cells']):
        filename = f'step_{step}.npz'
        if (cell['step'] != step or cell['state'] != state or cell['file'] != filename
                or cell['case_ids'] != ids or not cell['passed'] or not cell['no_activation_patch']
                or cell['forced_prefixes'] != [list(row[:step]) for row in forced]):
            raise ValueError('Wrong endpoint, ordering, or forced prefix')
        info = archive.getinfo(prefix + '/' + filename)
        if info.file_size != cell['bytes'] or info.file_size > 32 * 1024**2:
            raise ValueError('Invalid numerical payload size')
        blob = archive.read(info)
        if sha256(blob).hexdigest() != cell['sha256']:
            raise ValueError('Payload digest mismatch')
        comparisons = {'single_xor': 'batch4_vs_native_single'}
        if step:
            comparisons['uncached_xor'] = 'cached_vs_uncached_batch4'
        keys = {'reference', *comparisons}
        with ZipFile(BytesIO(blob)) as inner:
            if (sorted(inner.namelist()) != sorted(k+'.npy' for k in keys)
                    or sum(i.file_size for i in inner.infolist()) > 32 * 1024**2):
                raise ValueError('Invalid numerical array archive')
        with np.load(BytesIO(blob), allow_pickle=False) as a:
            ref = a['reference']
            if (ref.shape != (8, 151936) or cell['shape'] != list(ref.shape)
                    or ref.dtype.str not in ('<f4', '<f8') or cell['reference_dtype'] != ref.dtype.str
                    or not np.isfinite(ref).all() or set(cell['checks']) != set(comparisons.values())):
                raise ValueError('Invalid reference logits or comparison set')
            bits = np.dtype(f'<u{ref.itemsize}')
            for key, label in comparisons.items():
                delta = a[key]
                if delta.dtype != bits or delta.shape != ref.shape:
                    raise ValueError('Invalid XOR array')
                other = (ref.view(bits) ^ delta).view(ref.dtype)
                error = float(np.max(np.abs(ref.astype(np.float64)-other)))
                same = bool(np.array_equal(ref.argmax(1), other.argmax(1)))
                if (not np.isfinite(error) or error > 2e-4 or not same or
                        cell['checks'][label] != dict(max_abs=error, argmax_same=True, passed=True)):
                    raise ValueError('Numerical gate or reported comparison mismatch')
                worst = max(worst, error)
    return dict(cells=4, comparisons=7, maximum_absolute_error=worst)


def read_stage(raw, native, stage, ids, forced):
    state = {'before': 0, 'after': 96}[stage]
    report = json.loads((native/stage/'numerics/checks.json').read_bytes())
    with ZipFile(raw/'pilot_results.zip') as archive:
        return replay_cells(archive, f'output/{stage}/numerics', report, state, ids, forced)
