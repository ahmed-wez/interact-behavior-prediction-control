"""Complete synthetic archive fixture. NEVER a neural or research outcome.

Uses pure arrays and copied already-owned checkpoint bytes. No model/backend,
provider call, GPU allocation or real experiment record is generated.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys,tempfile,zipfile,copy,importlib.util
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
import task_identity_factorial_UNFROZEN_20261219 as design
import task_identity_controls_UNFROZEN_20261219 as control
import task_identity_qualification_UNFROZEN_20261219 as production_q
import task_identity_numerics_UNFROZEN_20261219 as numeric
import task_identity_parent_UNFROZEN_20261219 as parent
import task_identity_audit_math_UNFROZEN_20261219 as independent
from task_identity_audit_plan_UNFROZEN_20261219 import expected_trace,cost_from_trace,canonical_sha,FORCED
from analyze_task_identity_UNFROZEN_20261219 import verify


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def array_manifest(values):return {k:dict(shape=list(v.shape),dtype=v.dtype.str,sha256=hashlib.sha256(v.tobytes()).hexdigest()) for k,v in values.items()}


def main():
    receipt=ROOT/'results/task_identity_complete_synthetic_auditor_fixture_v4_UNFROZEN_20261219.json'
    assert not receipt.exists()
    token=ROOT/'cache/interface_tokenizers/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer.json'
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(token));data=design.make_data()
    rows={r['case_id']:r for rr in data['groups'].values() for r in rr}
    tokens={k:tok.encode(r['prompt'],add_special_tokens=False).ids for k,r in rows.items()};width=max(map(len,tokens.values()))
    preserved=[];corruptions=[]
    with tempfile.TemporaryDirectory(prefix='task_identity_CPU_FIXTURE_',dir=ROOT/'cache') as temp:
        temp=Path(temp);raw=temp/'raw';out=temp/'output';raw.mkdir();out.mkdir()
        datafile=temp/'dataset.json';put(datafile,data)
        paths=['src/'+n for n in ['task_identity_factorial_UNFROZEN_20261219.py','task_identity_controls_UNFROZEN_20261219.py',
            'task_identity_qualification_UNFROZEN_20261219.py','task_identity_runtime_UNFROZEN_20261219.py',
            'task_identity_numerics_UNFROZEN_20261219.py','task_identity_parent_UNFROZEN_20261219.py',
            'task_identity_audit_math_UNFROZEN_20261219.py','task_identity_audit_plan_UNFROZEN_20261219.py']]
        paths+=['experiments/task_identity_causal_UNFROZEN_20261219.py','tools/analyze_task_identity_UNFROZEN_20261219.py']
        sources={n:sha(ROOT/n) for n in paths}
        oldp=json.loads((ROOT/'protocols/qwen_fixed_batch_dense_diagnostic_v109.json').read_text())
        p={k:oldp[k] for k in ('model','revision','required_runtime_versions','tokenizer_files_sha256','whole_public_named_sha256','all_special_token_ids')}
        p.update(protocol='CPU_FIXTURE_ONLY_NOT_A_RESEARCH_RUN',experiment_kind='CPU_fixture',synthetic_fixture=True,
            frozen=True,UNFROZEN=False,no_training=True,one_global_seconds=660,child_seconds=720,platform_seconds=1200,
            maximum_batch=4,generation_cap=32,pad_token_id=151643,conditions=list(design.CONDITIONS),
            forced_numerical_prefixes=[list(v) for v in FORCED],data_file=str(datafile.relative_to(ROOT)),
            data_sha256=sha(datafile),scientific_sources=sources)
        protocol=temp/'protocol.json';put(protocol,p)
        put(out/'protocol.json',p);put(out/'dataset.json',data);put(out/'source_manifest.json',sources);put(out/'input_token_ids.json',tokens)
        put(out/'environment.json',dict(model=p['model'],revision=p['revision'],gpu='SYNTHETIC T4-shape fixture, NO GPU',
            fp32=True,eager=True,tf32=False,whole_public_named_sha256=p['whole_public_named_sha256'],
            tokenizer_files_sha256=p['tokenizer_files_sha256'],all_special_token_ids=p['all_special_token_ids'],**p['required_runtime_versions']))
        put(out/'parent_binding.json',dict(ref=parent.REF,states=parent.SPECS,archive_bytes=parent.ARCHIVE_BYTES,
            archive_sha256=parent.ARCHIVE_SHA,original_V102_technical_failures_unchanged=True,no_checkpoint_upload=True))
        checkpoint=out/'checkpoints';checkpoint.mkdir()
        old=ROOT/'results/raw/qwen_task_contrast_learning_v102_s204104_paired_task_contrast_kaggle_v1/pilot_results.zip'
        with zipfile.ZipFile(old) as z:
            for state,spec in parent.SPECS.items():
                b=z.read(spec['member']);assert hashlib.sha256(b).hexdigest()==spec['sha256']
                (checkpoint/(state+'.npz')).write_bytes(b)
        for filename,state in [('endpoint_loaded.json','endpoint'),('initial_loaded.json','initial'),('endpoint_reloaded.json','endpoint')]:
            put(out/filename,dict(state=state,binary_sha256=parent.SPECS[state]['sha256'],selected_named_sha256=parent.SPECS[state]['named_sha256']))
        put(out/'parameter_integrity.json',dict(final_selected_named_sha256=parent.SPECS['endpoint']['named_sha256'],
            whole_public_named_sha256=p['whole_public_named_sha256'],no_parameter_updates=True,no_gradients=True))
        z=np.zeros((8,151936),dtype=np.float32);z[:,151645]=3
        np.savez_compressed(out/'zero_reference_logits.npz',before=z,after=z)
        put(out/'zero_substitution.json',dict(zero_substitution_bitwise_equal=True,model_calls=4,names=list(parent.NAMES),
            file='zero_reference_logits.npz',sha256=sha(out/'zero_reference_logits.npz')))
        groups={l:data['groups']['donor_'+l] for l in design.LAYOUTS};hidden={};logits={}
        donor_hidden={}
        for layout,rr in groups.items():
            x=np.zeros((96,896),dtype=np.float32);z=np.full((96,151936),-3,dtype=np.float32)
            for i,r in enumerate(rr):
                t=1 if r['task']=='new_game' else -1
                x[i,:4]=[t,r['d'],r['a']+2*r['b'],t*(2*r['d']-1)]
                z[i,26884]=1-r['d']-(2 if r['task']=='new_game' else 0);z[i,5002]=2;donor_hidden[r['case_id']]=x[i]
            hidden[layout]=x;logits[layout]=z
        bundle=control.make_bundle(groups,hidden,logits);assert bundle['head_bias']['bias']!=0
        assert bundle['head_bias']['by_task']['old_game']['bias']!=bundle['head_bias']['by_task']['new_game']['bias']
        np.savez_compressed(out/'donor_measurements.npz',**{'hidden_'+l:hidden[l] for l in design.LAYOUTS},**{'logits_'+l:logits[l] for l in design.LAYOUTS})
        np.savez_compressed(out/'control_vectors.npz',**bundle['vectors'],**{'mean_'+t:v for t,v in bundle['task_means'].items()})
        def score(ok):return dict(valid=True,semantic_correct=bool(ok),eos=True,complete_correct=bool(ok),valid_wrong=not ok,hidden_non_EOS_special=False,generated_token_count=2)
        recipient=[r for l in design.LAYOUTS for r in data['groups']['recipient_'+l]]
        baseline={r['case_id']:score(not(r['layout']=='query_first' and r['task']!='world' and r['a']==r['b']==1 and r['m']==1)) for r in recipient}
        def generations(positive):
            all_scores={c:copy.deepcopy(baseline) for c in design.CONDITIONS}
            if positive:
                for c in design.CONDITIONS:
                    if (c.startswith('task_') and c.endswith('_requested')) or c=='pooled_residual_contrast':all_scores[c]={r['case_id']:score(True) for r in recipient}
                    elif c.startswith('task_') and c.endswith('_opposite'):all_scores[c]={r['case_id']:score(not(r['layout']=='query_first' and r['task']!='world' and r['a']==r['b']==1)) for r in recipient}
            outputs={}
            for state,c in [('initial','unchanged')]+[('endpoint',c) for c in design.CONDITIONS]:
                scores=baseline if state=='initial' else all_scores[c]
                for layout in design.LAYOUTS:
                    rr=data['groups']['recipient_'+layout];records=[];batches=[]
                    for r in rr:
                        actual=r['d'] if scores[r['case_id']]['complete_correct'] else 1-r['d']
                        rawids=[(26884,5002)[actual],151645]
                        records.append(dict(case_id=r['case_id'],tokens=rawids,text=tok.decode(rawids,skip_special_tokens=True),ended_with_eos=True,capped_without_eos=False))
                    for start in range(0,128,4):
                        selected=records[start:start+4];keys=[r['case_id'] for r in selected]
                        first=[r['tokens'][0] for r in selected]
                        batches.append(dict(case_ids=keys,prompt_width=width,maximum_unpadded_prompt_width=max(len(tokens[k]) for k in keys),
                            whole_panel_padding=True,input_nonpad_tokens=sum(len(tokens[k]) for k in keys),executed_decode_steps=2,
                            all_tensor_rows_charged_until_longest_answer=True,first_token_argmax=first,
                            top_ids=[[w,*range(31)] for w in first],top_logits=[[10.,*([0.]*31)] for _ in first],
                            canonical_logits=[[10. if w==26884 else 0.,10. if w==5002 else 0.] for w in first]))
                    outputs[state,c,layout]=dict(records=records,batches=batches)
                    put(out/('generation_'+state+'_'+c+'_'+layout+'.json'),outputs[state,c,layout])
            decision=production_q.evaluate(data,baseline,all_scores,True)
            assert decision['signature_supported']==positive
            put(out/'decision.json',decision);put(out/'baseline_eligibility.json',production_q.baseline_gates(data,baseline))
            return outputs
        def patches(trace):
            frames=[];arrays={}
            for event in trace:
                if event['kind']!='prefill':continue
                keys=event['case_ids'];before=np.zeros((len(keys),896),dtype=np.float32)
                for i,key in enumerate(keys):
                    if event['phase'].startswith('capture_donor_'):before[i]=donor_hidden[key]
                    else:
                        r=rows[key];before[i,:5]=[(int(hashlib.sha256(key.encode()).hexdigest()[:4],16)%16)/16,r['a'],r['b'],r['m'],1 if event['state']=='endpoint' else -1]
                after=before.copy();norms=[]
                for i,key in enumerate(keys):
                    mode,v=control.operation(bundle,event['condition'],rows[key]['task'])
                    spec=dict(case_id=key,mode=mode,applied_norm=0.)
                    if mode!='none':
                        v=v.astype(np.float32);after[i]=before[i]+v if mode=='add' else v
                        applied=float(np.linalg.norm(after[i].astype(np.float64)-before[i].astype(np.float64)))
                        spec.update(applied_norm=applied,before_norm=float(np.linalg.norm(before[i].astype(np.float64))))
                        if mode=='add':
                            nominal=float(np.linalg.norm(v.astype(np.float64)));spec.update(nominal_norm=nominal,norm_error=abs(applied-nominal))
                    norms.append(spec)
                index=len(frames);key=f'b{index:04d}'
                arrays[key+'_before']=before;arrays[key+'_after']=after
                frames.append(dict(condition=event['condition'],case_ids=keys,positions=event['patch_positions'],width=event['width'],
                    prefill_only=True,norms=norms,array_key=key,state=event['state'],phase=event['phase'],fit_lock_sha256=event['fit_lock_sha256']))
            return frames,arrays
        gens=generations(True)
        prefix_trace=expected_trace(data,tokens,151643,'PLACEHOLDER',gens)[:52]
        prefix_frames,prefix_arrays=patches(prefix_trace)
        put(out/'donor_fit_lock.json',dict(complete=True,protocol_sha256=sha(protocol),data_sha256=p['data_sha256'],
            conditions=list(design.CONDITIONS),recipient_queries_before_lock=0,donor_arrays_sha256=sha(out/'donor_measurements.npz'),
            control_vectors_sha256=sha(out/'control_vectors.npz'),primitive_trace_prefix_count=52,
            primitive_trace_prefix_sha256=canonical_sha(prefix_trace),patch_trace_prefix_count=52,
            patch_trace_prefix_sha256=canonical_sha(prefix_frames),patch_arrays_prefix_sha256=canonical_sha(array_manifest(prefix_arrays)),
            head_bias=bundle['head_bias'],common_norm=bundle['common_norm']))
        lock_sha=sha(out/'donor_fit_lock.json')
        numeric_results={}
        for state,c in [('endpoint',c) for c in design.CONDITIONS]+[('initial','unchanged')]:
            folder=out/('numerical_initial' if state=='initial' else 'numerical_endpoint_'+c);folder.mkdir();cells=[]
            for step in range(4):
                dtype=np.float64 if c=='calibration_only_head_bias' and step==0 else np.float32
                reference=np.zeros((8,151936),dtype=dtype);reference[:,151645]=3
                if dtype==np.float64:
                    for i,r in enumerate(data['groups']['numerical_only']):
                        bias=0. if r['task']=='world' else bundle['head_bias']['by_task'][r['task']]['bias']
                        reference[i,26884]+=bias/2;reference[i,5002]-=bias/2
                single=reference.copy();single[:,42]=1e-5
                cell=numeric.export_cell(folder/f'step_{step}.npz',reference,single,None if step==0 else single)
                cell.update(step=step,case_ids=[r['case_id'] for r in data['groups']['numerical_only']],condition=c,
                    forced_prefixes=[list(v[:step]) for v in FORCED],no_outcome_conditioned_prefix=True,original_prompt_patch_once=True)
                cells.append(cell)
            put(folder/'checks.json',dict(complete=True,passed=True,cells=cells))
            numeric_results[state+'/'+c]=dict(complete=True,passed=True,cells=cells,expected_model_calls=46,
                eight_fresh_probes=True,three_cached_steps=True,no_backward_or_training=True)
        put(out/'numerical_all.json',numeric_results)
        def pack_and_audit(positive):
            gens=generations(positive);trace=expected_trace(data,tokens,151643,lock_sha,gens)
            frames,arrays=patches(trace);assert len(trace)==3184 and len(frames)==1492
            ledger=cost_from_trace(trace,tokens);assert ledger['totals']['batch_sequences']==ledger['totals']['lm_head_positions']==11008
            put(out/'primitive_trace.json',trace);put(out/'patch_trace.json',frames);put(out/'cost_ledger.json',ledger)
            np.savez_compressed(out/'patch_vectors.npz',**arrays)
            put(out/'patch_array_manifest.json',dict(arrays=array_manifest(arrays),file='patch_vectors.npz',bytes=(out/'patch_vectors.npz').stat().st_size,
                sha256=sha(out/'patch_vectors.npz'),selected_prompt_positions_only=True,other_positions_and_actual_neural_execution_remain_source_attested=True))
            put(out/'phase_wall_seconds.json',dict(SYNTHETIC_ONLY=1.))
            put(out/'execution.json',dict(complete=True,error_type=None,synthetic_fixture=True,scientific_seconds=100.,
                one_global_seconds=660,child_seconds=720,platform_seconds=1200,no_training=True,no_partial_neural_resume=True,
                no_independent_operator_or_prevention_claim=True))
            put(raw/'execution_summary.json',dict(returncode=0,child_timed_out=False,child_wall_seconds=101.,session_seconds=102.,
                protocol_sha256=sha(protocol),scientific_source_hashes=sources,synthetic_fixture=True))
            native=raw/'native';native.mkdir(exist_ok=True)
            # Only regenerable fixture files are rewritten between the two
            # synthetic outcomes; never modify a canonical research artifact.
            for file in out.rglob('*.json'):
                dst=native/file.relative_to(out);dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(file.read_bytes())
            with zipfile.ZipFile(raw/'native_records.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                for f in sorted(native.rglob('*')):
                    if f.is_file():z.write(f,'native/'+f.relative_to(native).as_posix())
            with zipfile.ZipFile(raw/'pilot_results.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                for f in sorted(out.rglob('*')):
                    if f.is_file():z.write(f,'output/'+f.relative_to(out).as_posix())
                for name in sources:z.write(ROOT/name,name)
            put(raw/'archive_manifest.json',{n:dict(bytes=(raw/n).stat().st_size,sha256=sha(raw/n)) for n in ('native_records.zip','pilot_results.zip')})
            result=verify(native,raw/'pilot_results.zip',protocol,token,synthetic=True)
            assert result['synthetic_fixture_verification'] and not result['verification_complete']
            assert result['signature_supported']==positive
            preserved.append(dict(positive_contract=positive,status=result['scientific_status'],generations=result['generation_records_verified'],
                numeric_rows=result['numeric_comparison_rows_verified'],model_calls=result['cost_ledger']['totals']['model_calls'],
                full_archive_sha256=sha(raw/'pilot_results.zip')))
            return frames,arrays
        frames,arrays=pack_and_audit(True)
        # Deeper semantic mutations exercise the independent patch verifier,
        # rather than merely failing an outer-file SHA check.
        ix=next(i for i,f in enumerate(frames) if f['condition'].startswith('task_'))
        frame=frames[ix];before=arrays[frame['array_key']+'_before'];after=arrays[frame['array_key']+'_after']
        for label,change in [('wrong_direction',lambda a:2*before-a),('single_coordinate_corruption',lambda a:np.where(np.arange(896)[None,:]==2,a+.001,a).astype(np.float32))]:
            bad=change(after.copy())
            try:independent.verify_patch(frame,before,bad,bundle,rows)
            except AssertionError:corruptions.append(label)
            else:raise AssertionError('Patch corruption accepted '+label)
        missing=copy.deepcopy(frame);missing['norms']=missing['norms'][:-1]
        try:independent.verify_patch(missing,before,after,bundle,rows)
        except AssertionError:corruptions.append('missing_norm_row')
        else:raise AssertionError('Missing patch row accepted')
        wrong=copy.deepcopy(frame);wrong['norms'][0]['applied_norm']+=.01
        try:independent.verify_patch(wrong,before,after,bundle,rows)
        except AssertionError:corruptions.append('forged_norm')
        else:raise AssertionError('Forged norm accepted')
        pack_and_audit(False)
        # A fixture archive cannot be accepted in production mode.
        try:verify(raw/'native',raw/'pilot_results.zip',protocol,token,synthetic=False)
        except AssertionError:corruptions.append('synthetic_as_production')
        else:raise AssertionError('Synthetic archive accepted as production')
        assert not {'torch','transformers'}&set(sys.modules)
    result=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),passed=True,UNFROZEN=True,
        synthetic_only=True,no_neural_calls=True,no_model_loaded=True,no_provider_or_allocation=True,
        positive_and_negative_complete_archives_verified=preserved,deep_corruptions_refused=corruptions,
        all_synthetic_temporary_files_regenerable=True,actual_neural_runtime_unvalidated=True,
        fixture_source_sha256=sha(__file__))
    put(receipt,result);print(json.dumps(result))


if __name__=='__main__':main()
