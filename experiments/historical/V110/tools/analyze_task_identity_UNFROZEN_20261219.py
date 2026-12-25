"""First complete CPU audit for the unfrozen task-identity diagnostic.

Reject partial runs; retain negative complete scientific results. Synthetic
fixtures are explicitly marked and cannot produce a production verification.
No Torch/Transformers import, model operation or provider request.
"""
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import argparse, hashlib, io, json, re, stat, sys, zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src')]
import task_identity_audit_math_UNFROZEN_20261219 as math
from task_identity_audit_plan_UNFROZEN_20261219 import expected_trace,cost_from_trace,canonical_sha,FORCED


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def safe(zipper,limit,count=10000):
    info=zipper.infolist();assert len(info)<=count and sum(i.file_size for i in info)<=limit
    names=set()
    for i in info:
        p=PurePosixPath(i.filename)
        assert p.parts and not p.is_absolute() and '..' not in p.parts
        assert '\\' not in i.filename and '\x00' not in i.filename and not re.match(r'^[A-Za-z]:',i.filename)
        assert p.as_posix()==i.filename.rstrip('/') and i.filename not in names
        assert not stat.S_ISLNK(i.external_attr>>16)
        names.add(i.filename)
    return info


class Evidence:
    def __init__(self,native,full_zip):
        self.native=Path(native);self.raw=self.native.parent
        assert self.native.is_dir() and not self.native.is_symlink()
        manifest=json.loads((self.raw/'archive_manifest.json').read_text())
        assert set(manifest)=={'native_records.zip','pilot_results.zip'}
        self.z=zipfile.ZipFile(full_zip)
        for name,path,cap in [('native_records.zip',self.raw/'native_records.zip',128*1024**2),
                              ('pilot_results.zip',Path(full_zip),2*1024**3)]:
            assert path.is_file() and not path.is_symlink() and path.stat().st_size==manifest[name]['bytes']<=cap
            assert sha(path)==manifest[name]['sha256']
        safe(self.z,2*1024**3)
        with zipfile.ZipFile(self.raw/'native_records.zip') as z:
            safe(z,128*1024**2)
            for i in z.infolist():
                if i.is_dir():continue
                assert i.filename.startswith('native/')
                relative=i.filename[len('native/'):]
                local=self.native/relative;assert local.is_file() and not local.is_symlink()
                body=z.read(i);assert body==local.read_bytes()==self.z.read('output/'+relative)
        self.manifest=manifest

    def json(self,name):
        p=self.native/name
        assert p.is_file() and not p.is_symlink() and p.stat().st_size<=128*1024**2
        body=p.read_bytes();assert body==self.z.read('output/'+name)
        return json.loads(body)

    def binary(self,name,cap):
        i=self.z.getinfo('output/'+name);assert i.file_size<=cap
        return self.z.read(i)

    def arrays(self,name,cap,count=4096):
        body=self.binary(name,cap)
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            infos=safe(z,cap,count)
            assert all(len(PurePosixPath(i.filename).parts)==1 and i.filename.endswith('.npy') for i in infos)
            # Bound declared NumPy shapes BEFORE np.load can allocate. ZIP
            # uncompressed-byte caps alone do not bound a malicious NPY header.
            for info in infos:
                with z.open(info) as f:
                    version=np.lib.format.read_magic(f)
                    assert version in ((1,0),(2,0))
                    read=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
                    shape,order,dtype=read(f)
                    assert not order and len(shape) in (1,2) and all(type(n) is int and n>0 for n in shape)
                    assert dtype in (np.dtype('<f4'),np.dtype('<f8'),np.dtype('<u4'),np.dtype('<u8'))
                    elements=1
                    for n in shape:elements*=n
                    assert elements*dtype.itemsize==info.file_size-f.tell()<=cap
        with np.load(io.BytesIO(body),allow_pickle=False) as z:
            result={k:z[k] for k in z.files}
        assert all(v.flags.c_contiguous and v.dtype in (np.dtype('<f4'),np.dtype('<f8'),np.dtype('<u4'),np.dtype('<u8')) for v in result.values())
        assert all(np.isfinite(v).all() for v in result.values())
        return result


def verify(native,full_zip,protocol_path,tokenizer_path,synthetic=False):
    assert not {'torch','transformers'}&set(sys.modules)
    e=Evidence(native,full_zip)
    p=json.loads(Path(protocol_path).read_text());assert e.json('protocol.json')==p
    assert p['frozen'] is True and p['UNFROZEN'] is False and p['no_training'] is True
    assert p.get('synthetic_fixture',False)==synthetic
    if not synthetic:
        assert p['experiment_kind']=='actual_neural_research'
        receipt_path=ROOT/p['submission_receipt']
        assert receipt_path.resolve().is_relative_to(ROOT/'results')
        receipt=json.loads(receipt_path.read_text())
        assert receipt['accepted'] and receipt['acceptance_uncertain'] is False
        assert type(receipt['version']) is int and receipt['version']>0
        assert receipt['requested_ref']==receipt['actual_ref']==p['requested_kernel']
        assert receipt['exact_ref']==p['requested_kernel']+'/'+str(receipt['version'])
        assert receipt['private'] and receipt['accelerator']=='NvidiaTeslaT4'
        assert receipt['native_platform_timeout_requested_seconds']==1200
        assert receipt['global_scientific_self_cap_seconds']==660 and receipt['child_timeout_seconds']==720
        retrieval=json.loads((Path(native).parent/'retrieval_receipt.json').read_text())
        assert retrieval['complete'] and retrieval['finished'] and retrieval['ref']==receipt['exact_ref']
    assert [p[k] for k in ('one_global_seconds','child_seconds','platform_seconds')]==[660,720,1200]
    assert p['conditions']==list(math.CONDITIONS) and p['maximum_batch']==4 and p['generation_cap']==32
    assert p['forced_numerical_prefixes']==[list(v) for v in FORCED]
    data=e.json('dataset.json');assert data==json.loads((ROOT/p['data_file']).read_text())
    assert sha(ROOT/p['data_file'])==p['data_sha256']
    required={'src/task_identity_runtime_UNFROZEN_20261219.py','src/task_identity_controls_UNFROZEN_20261219.py',
              'src/task_identity_qualification_UNFROZEN_20261219.py','experiments/task_identity_causal_UNFROZEN_20261219.py'}
    assert required<=set(p['scientific_sources'])
    assert e.json('source_manifest.json')==p['scientific_sources']
    for name,h in p['scientific_sources'].items():
        assert sha(ROOT/name)==hashlib.sha256(e.z.read(name)).hexdigest()==h
    ex=e.json('execution.json');assert ex['complete'] and ex['error_type'] is None
    assert ex.get('synthetic_fixture',False)==synthetic
    assert ex['scientific_seconds']<660 and [ex[k] for k in ('one_global_seconds','child_seconds','platform_seconds')]==[660,720,1200]
    assert ex['no_training'] and ex['no_partial_neural_resume'] and ex['no_independent_operator_or_prevention_claim']
    summary=json.loads((Path(native).parent/'execution_summary.json').read_text())
    assert summary['returncode']==0 and not summary['child_timed_out']
    assert summary['child_wall_seconds']<720 and summary['session_seconds']<1200
    assert summary['protocol_sha256']==sha(protocol_path) and summary['scientific_source_hashes']==p['scientific_sources']
    env=e.json('environment.json')
    assert env['model']==p['model']=='Qwen/Qwen2.5-0.5B-Instruct'
    assert env['revision']==p['revision']=='7ae557604adf67be50417f59c2c2f167def9a775'
    assert env['fp32'] and env['eager'] and env['tf32'] is False and 'T4' in env['gpu']
    assert all(env[k]==v for k,v in p['required_runtime_versions'].items())
    assert env['tokenizer_files_sha256']==p['tokenizer_files_sha256'] and env['whole_public_named_sha256']==p['whole_public_named_sha256']
    assert env['all_special_token_ids']==p['all_special_token_ids']
    from tokenizers import Tokenizer
    assert sha(tokenizer_path)==p['tokenizer_files_sha256']['tokenizer.json']
    tok=Tokenizer.from_file(str(tokenizer_path));tokens=e.json('input_token_ids.json')
    rows={r['case_id']:r for rr in data['groups'].values() for r in rr};assert len(rows)==456
    assert set(tokens)==set(rows)
    for key,row in rows.items():
        math.truth(row);assert tok.encode(row['prompt'],add_special_tokens=False).ids==tokens[key]
    # Selected parameter bytes bind both real existing states, without loading
    # a pretrained model or treating its old derivative failures as repaired.
    from task_identity_parent_UNFROZEN_20261219 import SPECS,NAMES,REF,ARCHIVE_SHA,ARCHIVE_BYTES
    binding=e.json('parent_binding.json');assert binding['ref']==REF and binding['states']==SPECS
    assert binding['archive_sha256']==ARCHIVE_SHA and binding['archive_bytes']==ARCHIVE_BYTES
    assert binding['original_V102_technical_failures_unchanged'] and binding['no_checkpoint_upload']
    for state,spec in SPECS.items():
        body=e.binary('checkpoints/'+state+'.npz',40*1024**2)
        assert len(body)==spec['bytes'] and hashlib.sha256(body).hexdigest()==spec['sha256']
        h=hashlib.sha256()
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            assert z.namelist()==[n+'.npy' for n in NAMES]
            for name in NAMES:
                with z.open(name+'.npy') as f:
                    assert np.lib.format.read_magic(f)==(1,0)
                    shape,order,dtype=np.lib.format.read_array_header_1_0(f)
                    assert shape==(896,4864) and not order and dtype==np.dtype('<f4')
                    h.update(name.encode()+b'\0');count=0
                    while chunk:=f.read(1024**2):h.update(chunk);count+=len(chunk)
                    assert count==896*4864*4
        assert h.hexdigest()==spec['named_sha256']
    for filename,state in [('endpoint_loaded.json','endpoint'),('initial_loaded.json','initial'),('endpoint_reloaded.json','endpoint')]:
        assert e.json(filename)==dict(state=state,binary_sha256=SPECS[state]['sha256'],selected_named_sha256=SPECS[state]['named_sha256'])
    integrity=e.json('parameter_integrity.json')
    assert integrity==dict(final_selected_named_sha256=SPECS['endpoint']['named_sha256'],whole_public_named_sha256=p['whole_public_named_sha256'],no_parameter_updates=True,no_gradients=True)
    zero=e.json('zero_substitution.json');assert zero['zero_substitution_bitwise_equal'] and zero['model_calls']==4
    zero_arrays=e.arrays('zero_reference_logits.npz',16*1024**2)
    assert set(zero_arrays)=={'before','after'} and zero_arrays['before'].shape==(8,151936)
    assert zero['file']=='zero_reference_logits.npz'
    assert zero_arrays['after'].shape==(8,151936) and zero_arrays['before'].dtype==zero_arrays['after'].dtype==np.float32
    assert zero_arrays['before'].tobytes()==zero_arrays['after'].tobytes()
    assert hashlib.sha256(e.binary('zero_reference_logits.npz',16*1024**2)).hexdigest()==zero['sha256']
    lock=e.json('donor_fit_lock.json');lock_sha=hashlib.sha256((Path(native)/'donor_fit_lock.json').read_bytes()).hexdigest()
    assert lock['complete'] and lock['protocol_sha256']==sha(protocol_path) and lock['data_sha256']==p['data_sha256']
    assert lock['conditions']==list(math.CONDITIONS) and lock['recipient_queries_before_lock']==0
    donor=e.arrays('donor_measurements.npz',192*1024**2)
    assert set(donor)=={'hidden_original','logits_original','hidden_query_first','logits_query_first'}
    assert all(v.dtype==np.float32 for v in donor.values())
    assert hashlib.sha256(e.binary('donor_measurements.npz',192*1024**2)).hexdigest()==lock['donor_arrays_sha256']
    bundle=math.rebuild_controls(data,donor)
    vectors=e.arrays('control_vectors.npz',1024**2)
    expected_vectors={**bundle['vectors'],**{'mean_'+t:v for t,v in bundle['task_means'].items()}}
    assert set(vectors)==set(expected_vectors)
    for k,v in vectors.items():
        scale=max(1e-8,bundle['common_norm'],float(np.linalg.norm(expected_vectors[k])))
        assert v.dtype==np.float64 and v.shape==(896,) and np.allclose(v,expected_vectors[k],rtol=1e-12,atol=1e-12*scale)
    # Quantize the independently checked, actually exported FP64 vector for
    # bitwise patch reconstruction; do not change an FP32 tie by rounding an
    # independently rearranged algebraic expression first.
    applied_bundle=dict(bundle,vectors={k:vectors[k] for k in bundle['vectors']},
                        task_means={t:vectors['mean_'+t] for t in bundle['task_means']})
    assert abs(bundle['common_norm']-lock['common_norm'])<=1e-10*max(1,bundle['common_norm'])
    assert hashlib.sha256(e.binary('control_vectors.npz',1024**2)).hexdigest()==lock['control_vectors_sha256']
    for k,v in bundle['head_bias'].items():
        if k=='by_task':
            for task,values in v.items():
                for field,value in values.items():assert lock['head_bias']['by_task'][task][field]==value
                assert lock['head_bias']['by_task'][task]['calibrated_on_donors_only']
        else:assert lock['head_bias'][k]==v
    numeric=e.json('numerical_all.json');expected_numeric=['endpoint/'+c for c in math.CONDITIONS]+['initial/unchanged']
    assert list(numeric)==expected_numeric;max_error=0.;numeric_rows=0;unchanged_refs={};calibration_consistency=[]
    for key,result in numeric.items():
        assert result['complete'] and result['passed'] and result['expected_model_calls']==46 and len(result['cells'])==4
        state,condition=key.split('/');folder='numerical_initial' if state=='initial' else 'numerical_endpoint_'+condition
        assert e.json(folder+'/checks.json')==dict(complete=True,passed=True,cells=result['cells'])
        for step,cell in enumerate(result['cells']):
            name=folder+f'/step_{step}.npz';assert cell['file']==f'step_{step}.npz' and cell['step']==step
            assert cell['passed'] is True
            raw=e.binary(name,32*1024**2);assert len(raw)==cell['bytes'] and hashlib.sha256(raw).hexdigest()==cell['sha256']
            arrays=e.arrays(name,32*1024**2)
            assert set(arrays)==({'reference','single_xor'} if step==0 else {'reference','single_xor','uncached_xor'})
            ref=arrays['reference'];dtype=np.dtype('<f8') if condition=='calibration_only_head_bias' and step==0 else np.dtype('<f4')
            assert ref.shape==(8,151936) and ref.dtype==dtype and cell['reference_dtype']==dtype.str and cell['shape']==[8,151936]
            assert cell['condition']==condition and cell['case_ids']==[r['case_id'] for r in data['groups']['numerical_only']]
            assert cell['forced_prefixes']==[list(v[:step]) for v in FORCED]
            assert cell['no_outcome_conditioned_prefix'] and cell['original_prompt_patch_once']
            if state=='endpoint' and condition=='unchanged':unchanged_refs[step]=ref.copy()
            if condition=='calibration_only_head_bias':
                expected_ref=unchanged_refs[step].astype(np.float64)
                if step==0:
                    for i,r in enumerate(data['groups']['numerical_only']):
                        bias=0. if r['task']=='world' else bundle['head_bias']['by_task'][r['task']]['bias']
                        expected_ref[i,26884]+=bias/2;expected_ref[i,5002]-=bias/2
                difference=float(np.max(np.abs(ref.astype(np.float64)-expected_ref)))
                assert difference<=2e-4 and np.array_equal(ref.argmax(1),expected_ref.argmax(1))
                calibration_consistency.append(difference)
            unsigned=np.dtype('<u8') if dtype==np.dtype('<f8') else np.dtype('<u4')
            for name_xor,reported in [('single_xor','batch4_vs_native_single')]+([] if step==0 else [('uncached_xor','cached_vs_uncached_batch4')]):
                assert arrays[name_xor].dtype==unsigned and arrays[name_xor].shape==ref.shape
                other=np.bitwise_xor(ref.view(unsigned),arrays[name_xor]).view(dtype)
                assert np.isfinite(other).all()
                error=float(np.max(np.abs(ref.astype(np.float64)-other)));same=bool(np.array_equal(ref.argmax(1),other.argmax(1)))
                assert cell['checks'][reported]==dict(max_abs=error,argmax_same=same,passed=bool(error<=2e-4 and same))
                assert error<=2e-4 and same;max_error=max(max_error,error);numeric_rows+=8
    # Independently decode every generated response and rebuild finite-panel
    # gates; no production grader or qualification function is imported.
    generations={};initial={};conditions={c:{} for c in math.CONDITIONS};generation_count=0
    for state,condition in [('initial','unchanged')]+[('endpoint',c) for c in math.CONDITIONS]:
        scores=initial if state=='initial' else conditions[condition]
        for layout in math.LAYOUTS:
            item=e.json('generation_'+state+'_'+condition+'_'+layout+'.json')
            generations[state,condition,layout]=item
            expected=data['groups']['recipient_'+layout]
            assert len(item['records'])==128 and [r['case_id'] for r in item['records']]==[r['case_id'] for r in expected]
            for record in item['records']:
                scores[record['case_id']]=math.grade(rows[record['case_id']],record,tok,set(p['all_special_token_ids']))
                generation_count+=1
            for batch in item['batches']:
                for i,key in enumerate(batch['case_ids']):
                    assert batch['first_token_argmax'][i]==next(r['tokens'][0] for r in item['records'] if r['case_id']==key)
                    ids=batch['top_ids'][i];vals=batch['top_logits'][i]
                    assert len(ids)==len(set(ids))==len(vals)==32 and all(0<=x<151936 for x in ids) and np.isfinite(vals).all()
                    assert all(a>=b for a,b in zip(vals[:-1],vals[1:]))
                    assert batch['first_token_argmax'][i] in ids and vals[ids.index(batch['first_token_argmax'][i])]==max(vals)
                    for token,value in zip((26884,5002),batch['canonical_logits'][i]):
                        if token in ids:assert value==vals[ids.index(token)]
    assert generation_count==4608
    rebuilt=math.decision(data,initial,conditions);reported=e.json('decision.json')
    assert rebuilt['eligibility']==e.json('baseline_eligibility.json') and all(rebuilt['eligibility'].values())
    for k,v in rebuilt.items():assert reported[k]==v
    assert reported['evaluable'] and reported['complete'] and reported['numerical_pass']
    assert reported['no_prevention_or_independent_replication_claim'] and reported['full_FV_attention_head_baseline_NOT_implemented']
    trace=e.json('primitive_trace.json');expected=expected_trace(data,tokens,p['pad_token_id'],lock_sha,generations)
    assert trace==expected and e.json('cost_ledger.json')==cost_from_trace(expected,tokens)
    n=lock['primitive_trace_prefix_count'];assert n==52 and canonical_sha(trace[:n])==lock['primitive_trace_prefix_sha256']
    patches=e.json('patch_trace.json');prefills=[t for t in trace if t['kind']=='prefill'];assert len(patches)==len(prefills)==1492
    patch_manifest=e.json('patch_array_manifest.json');patch_arrays=e.arrays('patch_vectors.npz',64*1024**2)
    assert patch_manifest['file']=='patch_vectors.npz'
    assert hashlib.sha256(e.binary('patch_vectors.npz',64*1024**2)).hexdigest()==patch_manifest['sha256']
    assert len(e.binary('patch_vectors.npz',64*1024**2))==patch_manifest['bytes']
    assert set(patch_arrays)=={f'b{i:04d}_{suffix}' for i in range(1492) for suffix in ('before','after')}
    array_manifest={k:dict(shape=list(v.shape),dtype=v.dtype.str,sha256=hashlib.sha256(v.tobytes()).hexdigest()) for k,v in patch_arrays.items()}
    assert array_manifest==patch_manifest['arrays']
    donor_hidden={};before_baseline={};maximum_prepatch_error=0.
    for i,(frame,event) in enumerate(zip(patches,prefills)):
        for k in ('case_ids','condition','state','phase','fit_lock_sha256','width'):assert frame[k]==event[k]
        assert frame['positions']==event['patch_positions'] and frame['prefill_only'] and frame['array_key']==f'b{i:04d}'
        before=patch_arrays[frame['array_key']+'_before'];after=patch_arrays[frame['array_key']+'_after']
        math.verify_patch(frame,before,after,applied_bundle,rows)
        if frame['phase'].startswith('capture_donor_'):
            for key,value in zip(frame['case_ids'],before):assert key not in donor_hidden;donor_hidden[key]=value
        if frame['phase'].startswith('generation_endpoint_'):
            for key,value in zip(frame['case_ids'],before):
                if frame['condition']=='unchanged':before_baseline[key]=value
                else:
                    difference=float(np.max(np.abs(value.astype(np.float64)-before_baseline[key])))
                    maximum_prepatch_error=max(maximum_prepatch_error,difference)
                    assert difference<=2e-4, 'Upstream state changed between fixed-weight conditions'
    assert len(donor_hidden)==192
    for layout in math.LAYOUTS:
        expected_hidden=np.stack([donor_hidden[r['case_id']] for r in data['groups']['donor_'+layout]])
        assert expected_hidden.tobytes()==donor['hidden_'+layout].tobytes()
    n=lock['patch_trace_prefix_count'];assert n==52 and canonical_sha(patches[:n])==lock['patch_trace_prefix_sha256']
    prefix={k:v for k,v in array_manifest.items() if int(k[1:5])<n}
    assert canonical_sha(prefix)==lock['patch_arrays_prefix_sha256']
    timing=e.json('phase_wall_seconds.json');assert all(v>=0 for v in timing.values())
    assert sum(timing.values())<=ex['scientific_seconds']+1e-6
    result=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),verification_complete=not synthetic,
        synthetic_fixture_verification=synthetic,scientific_status=rebuilt['status'],signature_supported=rebuilt['signature_supported'],
        generation_records_verified=generation_count,numeric_comparison_rows_verified=numeric_rows,
        all18_numerical_states_conditions_verified=True,all72_numeric_cells_verified=True,
        all17_conditions_retained=True,all1492_prefill_patch_frames_verified=True,
        maximum_full_vocab_numeric_error=max_error,maximum_upstream_prepatch_difference=maximum_prepatch_error,
        task_conditioned_head_calibration_reconstructed=True,head_calibration_numeric_consistency=calibration_consistency,
        source_count=len(p['scientific_sources']),no_new_neural_calls=True,cost_ledger=cost_from_trace(expected,tokens),
        decision=rebuilt,limitations=[
            'Independent token/algebra/archive verification is not independent neural replication.',
            'Only selected prompt-position pre/post residuals are exported; other positions and actual neural execution remain source-attested.',
            'Generation greedy decisions beyond selected first-token logits remain source-attested; raw tokens/EOS/grades are independently checked.',
            'One existing endpoint, two recipient scenes and known structures do not establish generalizable prevention, new learning or a novel function-vector method.'
        ])
    e.z.close();assert not {'torch','transformers'}&set(sys.modules)
    return result


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--native',required=True);a.add_argument('--full-zip',required=True)
    a.add_argument('--protocol',required=True);a.add_argument('--tokenizer-json',required=True);a.add_argument('--output',required=True)
    a.add_argument('--synthetic-fixture',action='store_true');x=a.parse_args()
    output=Path(x.output);assert not output.exists()
    if not x.synthetic_fixture:assert output.resolve().is_relative_to(ROOT/'results')
    result=verify(x.native,x.full_zip,x.protocol,x.tokenizer_json,x.synthetic_fixture)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('verification_complete','synthetic_fixture_verification','scientific_status','generation_records_verified')}))
