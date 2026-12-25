"""UNFROZEN bounded streaming JSON output, with failure-record headroom.

Resource limits never remove a scientific case. Exceeding a limit stops the
cohort and preserves its partial files; the family primary stays unevaluable.
"""
from pathlib import Path
import json,os

OUTPUT_CAP=1024*1024**2
FAILURE_RESERVE=2*1024**2
ROOT=None
CHECK=None


def configure(root):
    global ROOT
    root=Path(root).resolve();assert root.is_dir()
    assert ROOT is None, 'One output scope per scientific child; no resumption'
    ROOT=root


def set_check(check):
    global CHECK
    assert CHECK is None and callable(check)
    CHECK=check


def cap_for(path):
    name=Path(path).name
    if name in ('forecasts.json','forecast_partial.json'):return 256*1024**2
    if name=='oracle_requests.json':return 128*1024**2
    if name=='primitive_trace.json':return 64*1024**2
    return 16*1024**2


def account():
    assert ROOT is not None
    files=list(ROOT.rglob('*'))
    assert all(not p.is_symlink() for p in files)
    total=sum(p.stat().st_size for p in files if p.is_file())
    assert total<=OUTPUT_CAP-FAILURE_RESERVE,'Output resource limit; preserve partial cohort'
    return total


def write(path,value,exclusive=False):
    assert ROOT is not None
    path=Path(path).resolve();assert path.is_relative_to(ROOT)
    path.parent.mkdir(parents=True,exist_ok=True)
    assert not path.is_symlink() and (not exclusive or not path.exists())
    temp=path.with_suffix(path.suffix+'.tmp');assert not temp.exists()
    failure=path.name in ('failure.json','execution.json')
    total=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    limit=OUTPUT_CAP if failure else OUTPUT_CAP-FAILURE_RESERVE
    file_cap=min(cap_for(path),FAILURE_RESERVE//2) if failure else cap_for(path)
    written=0;buffer=[];buffer_bytes=0
    with temp.open('xb') as f:
        def flush():
            nonlocal written,buffer_bytes
            if not buffer:return
            if not failure and CHECK is not None:CHECK()
            data=''.join(buffer).encode('utf-8')
            assert written+len(data)<=file_cap,'Per-file resource cap; retain partial cohort'
            assert total+written+len(data)<=limit,'Aggregate output cap; retain partial cohort'
            f.write(data);written+=len(data);buffer.clear();buffer_bytes=0
        for chunk in json.JSONEncoder(allow_nan=False,separators=(',',':'),ensure_ascii=True).iterencode(value):
            buffer.append(chunk);buffer_bytes+=len(chunk)
            if buffer_bytes>=1024**2:flush()
        buffer.append('\n');flush();f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def put(path,value):write(path,value)
