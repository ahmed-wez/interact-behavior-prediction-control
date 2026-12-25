"""CPU synthetic bounded-I/O checks; no model/backend/provider calls."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,io,json,sys,tempfile,zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
import proper_axis_storage_v105 as storage
from proper_axis_zip_evidence_v105 import FullArchive


def main():
    assert not {'torch','transformers'}&set(sys.modules)
    refused=[]
    with tempfile.TemporaryDirectory(prefix='v105-bounded-io-') as directory:
        root=Path(directory);out=root/'output';out.mkdir()
        storage.configure(out);storage.OUTPUT_CAP=8192;storage.FAILURE_RESERVE=1024
        storage.put(out/'ordinary.json',dict(ok=True))
        assert json.loads((out/'ordinary.json').read_text())==dict(ok=True)
        for name,fn in [('outside_root',lambda:storage.put(root/'escaped.json',{})),
                        ('exclusive_existing',lambda:storage.write(out/'ordinary.json',{},True)),
                        ('aggregate_cap',lambda:storage.put(out/'too_large.json',dict(text='x'*10000)))]:
            try:fn()
            except AssertionError:refused.append(name)
            else:raise AssertionError('Missing refusal '+name)
        storage.put(out/'failure.json',dict(partial=True))
        try:storage.put(out/'nonfinite.json',dict(value=float('nan')))
        except ValueError:refused.append('nonfinite_JSON')
        else:raise AssertionError('Nonfinite JSON accepted')
        def deadline():raise TimeoutError('Synthetic global deadline')
        storage.set_check(deadline)
        try:storage.put(out/'late.json',{})
        except TimeoutError:refused.append('same_global_deadline')
        else:raise AssertionError('Deadline not enforced')
        storage.put(out/'execution.json',dict(complete=False))
        # The real array shape is streamed to compressed ZIP, never extracted.
        # Two constant synthetic tensors compress to well under 1MiB; peak row
        # storage is <2MiB rather than two 29MiB arrays.
        zp=root/'full.zip'
        with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for name,offset in [('base',0.),('A_0',3.)]:
                with z.open(f'output/geometry/{name}_logits.npy','w',force_zip64=True) as f:
                    np.lib.format.write_array_header_1_0(f,dict(shape=(48,151936),fortran_order=False,descr='<f4'))
                    for row in range(48):f.write(np.full(151936,row+offset,dtype='<f4').tobytes())
            z.writestr('output/primitive_trace.json','[]')
        h=hashlib.sha256(zp.read_bytes()).hexdigest();archive=FullArchive(zp,h)
        assert archive.json('primitive_trace.json',16)==[]
        for name,offset in [('base',0.),('A_0',3.)]:
            with archive.rows(f'geometry/{name}_logits.npy') as read:
                for row in range(48):
                    value=read();assert value.shape==(151936,) and np.all(value==row+offset)
        try:
            with archive.rows('geometry/base_logits.npy') as read:read()
        except AssertionError:refused.append('incomplete_NPY_stream')
        else:raise AssertionError('Skipped rows accepted')
        archive.close()
        try:FullArchive(zp,'0'*64)
        except AssertionError:refused.append('wrong_full_archive_hash')
        else:raise AssertionError('Unpinned full archive accepted')
        bad=root/'bad.zip'
        with zipfile.ZipFile(bad,'w') as z:z.writestr('../escape','x')
        try:FullArchive(bad,hashlib.sha256(bad.read_bytes()).hexdigest())
        except AssertionError:refused.append('archive_traversal')
        else:raise AssertionError('Unsafe member accepted')
        stored_bytes=zp.stat().st_size
    paths=['src/proper_axis_storage_v105.py','tools/proper_axis_zip_evidence_v105.py',
           'tools/check_proper_axis_storage_v105.py','tools/analyze_proper_axis_interaction_v105.py',
           'src/proper_axis_qualification_v105.py','experiments/qwen_proper_axis_interaction_v105.py']
    result=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),passed=True,UNFROZEN=True,
        all_refusals=refused,all96_full_vocabulary_synthetic_rows_verified=True,
        synthetic_uncompressed_array_bytes=2*48*151936*4,compressed_fixture_bytes=stored_bytes,
        zero_large_array_extraction=True,failure_record_headroom_works=True,
        no_neural_backend_or_provider_work=True,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    assert not {'torch','transformers'}&set(sys.modules)
    dest=ROOT/'results/proper_axis_interaction_v105_UNFROZEN_bounded_IO_checks_20261210.json'
    with dest.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
