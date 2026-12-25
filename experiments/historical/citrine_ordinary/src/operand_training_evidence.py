"""Append-only, per-event storage for the matched acquisition training callback."""
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


class TrainingEvidence:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(exist_ok=False)
        self.index = 0

    def __call__(self, step, event, value):
        if type(step) is not int or not 0 <= step <= 96 or not event.isidentifier():
            raise ValueError('Invalid evidence event')
        dest = self.folder / f'{self.index:04d}_{step:03d}_{event}.zip'
        with tempfile.NamedTemporaryFile(dir=self.folder, delete=False) as f:
            tmp = Path(f.name)
        try:
            with ZipFile(tmp, 'w', compression=ZIP_DEFLATED, compresslevel=1) as archive:
                count = 0

                def encode(obj):
                    nonlocal count
                    if isinstance(obj, np.ndarray):
                        if obj.dtype.kind not in 'fiub':
                            raise ValueError('Invalid evidence array type')
                        name = f'array_{count}.npy'
                        count += 1
                        with archive.open(name, 'w') as member:
                            np.lib.format.write_array(member, obj, allow_pickle=False)
                        return {'array_member': name}
                    if isinstance(obj, dict):
                        if 'array_member' in obj or any(type(k) is not str for k in obj):
                            raise ValueError('Invalid evidence field name')
                        return {k:encode(v) for k,v in obj.items()}
                    if isinstance(obj, (tuple,list)):
                        return [encode(v) for v in obj]
                    return obj.item() if isinstance(obj,np.generic) else obj

                payload = dict(index=self.index, step=step, event=event, value=encode(value))
                archive.writestr('event.json',json.dumps(payload, allow_nan=False))
            with tmp.open('rb') as saved:
                os.fsync(saved.fileno())
            os.link(tmp,dest)
            self.index += 1
        finally:
            tmp.unlink(missing_ok=True)


def read_event(path):
    """Read numeric arrays in memory without extracting archive members."""
    with ZipFile(path) as archive:
        infos = archive.infolist()
        names = {i.filename for i in infos}
        if len(names)!=len(infos) or len(names)>128 or sum(i.file_size for i in infos)>128*1024**2:
            raise ValueError('Invalid evidence archive size or duplicate names')
        if archive.getinfo('event.json').file_size>4*1024**2:
            raise ValueError('Oversized event description')
        used = {'event.json'}

        def decode(obj):
            if isinstance(obj,dict) and 'array_member' in obj:
                name=obj['array_member']
                if set(obj)!={'array_member'} or name!=f'array_{len(used)-1}.npy':
                    raise ValueError('Unexpected evidence array reference')
                used.add(name)
                return np.load(BytesIO(archive.read(name)),allow_pickle=False)
            if isinstance(obj,dict):
                return {k:decode(v) for k,v in obj.items()}
            return [decode(v) for v in obj] if isinstance(obj,list) else obj

        record=decode(json.loads(archive.read('event.json')))
        if used!=names:
            raise ValueError('Unreferenced evidence members')
        return record
