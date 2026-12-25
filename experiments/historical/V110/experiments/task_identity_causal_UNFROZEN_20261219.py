"""UNFROZEN remote-only collector; no allocation/build is supplied.

Refuses all current proposal files: an actual frozen source/data/protocol closure
and separate fresh resource admission are mandatory. One global clock only.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, time, sys, shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src')]
import numpy as np
from v43_full_selected_overlay_v94 import remote_guard


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def put(path, value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def json_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def array_manifest(arrays):
    return {k:dict(shape=list(v.shape),dtype=v.dtype.str,sha256=hashlib.sha256(v.tobytes()).hexdigest()) for k,v in arrays.items()}


def main(protocol_path, output):
    remote_guard()  # BEFORE any model/backend import or output creation.
    assert Path('/kaggle/input').is_dir()
    started=time.monotonic();stage='source_guard';complete=False
    p=json.loads(Path(protocol_path).read_text())
    assert p.get('frozen') is True and p.get('UNFROZEN') is False, 'Unfrozen designs cannot execute'
    assert not p.get('synthetic_fixture',False) and p['experiment_kind']=='actual_neural_research'
    assert p['model']=='Qwen/Qwen2.5-0.5B-Instruct'
    assert p['revision']=='7ae557604adf67be50417f59c2c2f167def9a775'
    assert [p[k] for k in ('one_global_seconds','child_seconds','platform_seconds')]==[660,720,1200]
    assert p['maximum_batch']==4 and p['generation_cap']==32 and p['no_training'] is True
    assert shutil.disk_usage('/kaggle/working').free>=8*1024**3, 'Remote writable artifact/download reserve'
    for name,h in p['scientific_sources'].items():
        assert digest(name)==h
    out=Path(output)
    assert out.resolve().is_relative_to(Path('/kaggle/working')) and not out.exists()
    out.mkdir(parents=True)
    def check():
        assert time.monotonic()-started<660, 'One global scientific deadline; no phase reset or neural resume'
    import continued_learning_model_v96 as model_io
    import v43_full_selected_overlay_v94 as overlay
    import task_identity_factorial_UNFROZEN_20261219 as design
    import task_identity_controls_UNFROZEN_20261219 as controls
    import task_identity_parent_UNFROZEN_20261219 as parent
    import task_identity_numerics_UNFROZEN_20261219 as numeric
    import task_identity_qualification_UNFROZEN_20261219 as qualification
    from task_identity_runtime_UNFROZEN_20261219 import Runtime, Ledger
    assert p['conditions']==list(design.CONDITIONS)
    assert p['forced_numerical_prefixes']==[list(v) for v in numeric.FORCED]
    data=json.loads(Path(p['data_file']).read_text())
    assert digest(p['data_file'])==p['data_sha256'] and data==design.make_data()
    ledger=Ledger();rt=None;times={};error=None;numeric_records={}
    def timed(label,fn):
        nonlocal stage
        check();stage=label;ledger.phase=label;t=time.monotonic()
        try:return fn()
        finally:times[label]=time.monotonic()-t
    def ids(group):return [r['case_id'] for r in data['groups'][group]]
    put(out/'protocol.json',p);put(out/'dataset.json',data);put(out/'source_manifest.json',p['scientific_sources'])
    try:
        binding=timed('exact_parent_archive',lambda:parent.extract_own_mount(out/'checkpoints',check))
        put(out/'parent_binding.json',binding)
        model,tok,environment=timed('public_loading',lambda:model_io.load_public(p,check))
        put(out/'environment.json',environment)
        rt=Runtime(model,tok,data,check,ledger)
        put(out/'input_token_ids.json',rt.tokens)
        numerical_ids=ids('numerical_only')
        def public_zero():
            with rt.torch.no_grad():
                before=[rt.prefill_rows(numerical_ids[k:k+4],cache=False)[0].clone() for k in (0,4)]
                names=overlay.attach(model)
                after=[rt.prefill_rows(numerical_ids[k:k+4],cache=False)[0] for k in (0,4)]
                assert all(rt.torch.equal(a,b) for a,b in zip(before,after))
                np.savez_compressed(out/'zero_reference_logits.npz',
                    before=np.concatenate([v.detach().cpu().numpy() for v in before]),
                    after=np.concatenate([v.detach().cpu().numpy() for v in after]))
                return dict(zero_substitution_bitwise_equal=True,names=names,model_calls=4,
                    file='zero_reference_logits.npz',sha256=digest(out/'zero_reference_logits.npz'))
        zero=timed('public_zero_substitution',public_zero);put(out/'zero_substitution.json',zero)
        put(out/'endpoint_loaded.json',timed('load_endpoint',lambda:parent.load_state(model,out/'checkpoints','endpoint')))
        rt.current_state='endpoint'
        activation={};logits={}
        for layout in design.LAYOUTS:
            activation[layout],logits[layout]=timed('capture_donor_'+layout,lambda layout=layout:rt.capture_donors(ids('donor_'+layout)))
        donor_rows={l:data['groups']['donor_'+l] for l in design.LAYOUTS}
        bundle=timed('fit_donor_controls',lambda:controls.make_bundle(donor_rows,activation,logits))
        check()
        np.savez_compressed(out/'donor_measurements.npz',**{f'{kind}_{l}':arrays[l] for kind,arrays in [('hidden',activation),('logits',logits)] for l in design.LAYOUTS})
        np.savez_compressed(out/'control_vectors.npz',**bundle['vectors'],**{'mean_'+t:v for t,v in bundle['task_means'].items()})
        assert not any(rt.rows[k]['group'].startswith('recipient_') for t in rt.trace for k in t['case_ids'])
        put(out/'donor_fit_lock.json',dict(complete=True,recorded_utc=datetime.now(timezone.utc).isoformat(),
            protocol_sha256=digest(protocol_path),data_sha256=p['data_sha256'],conditions=list(design.CONDITIONS),
            donor_arrays_sha256=digest(out/'donor_measurements.npz'),control_vectors_sha256=digest(out/'control_vectors.npz'),
            primitive_trace_prefix_count=len(rt.trace),primitive_trace_prefix_sha256=json_sha(rt.trace),
            patch_trace_prefix_count=len(rt.patch_trace),patch_trace_prefix_sha256=json_sha(rt.patch_trace),
            patch_arrays_prefix_sha256=json_sha(array_manifest(rt.patch_arrays)),
            head_bias=bundle['head_bias'],common_norm=bundle['common_norm'],recipient_queries_before_lock=0))
        rt.fit_lock_sha256=digest(out/'donor_fit_lock.json')
        for condition in design.CONDITIONS:
            with rt.condition(condition,bundle):
                result=timed('numerical_endpoint_'+condition,lambda condition=condition:numeric.run(rt,numerical_ids,out/('numerical_endpoint_'+condition)))
            numeric_records['endpoint/'+condition]=result;put(out/'numerical_all.json',numeric_records)
            assert result['complete'] and result['passed'], 'Numerical prerequisite failed; no confirmation'
        put(out/'initial_loaded.json',timed('load_initial',lambda:parent.load_state(model,out/'checkpoints','initial')))
        rt.current_state='initial'
        result=timed('numerical_initial',lambda:numeric.run(rt,numerical_ids,out/'numerical_initial'))
        numeric_records['initial/unchanged']=result;put(out/'numerical_all.json',numeric_records)
        assert result['complete'] and result['passed']
        initial={};conditions={}
        def generate(state,condition):
            scores={}
            for layout in design.LAYOUTS:
                records,batches,_=timed('generation_'+state+'_'+condition+'_'+layout,
                    lambda layout=layout:rt.generate(ids('recipient_'+layout)))
                for row in records:
                    key=row['case_id'];r=rt.rows[key]
                    assert row['text']==tok.decode(row['tokens'],skip_special_tokens=True)
                    scores[key]=qualification.grade(r,row['tokens'],row['text'],p['all_special_token_ids'])
                put(out/('generation_'+state+'_'+condition+'_'+layout+'.json'),dict(records=records,batches=batches))
            return scores
        initial=generate('initial','unchanged')
        put(out/'endpoint_reloaded.json',timed('reload_endpoint',lambda:parent.load_state(model,out/'checkpoints','endpoint')))
        rt.current_state='endpoint'
        conditions['unchanged']=generate('endpoint','unchanged')
        eligibility=qualification.baseline_gates(data,conditions['unchanged'])
        put(out/'baseline_eligibility.json',eligibility)
        if not all(eligibility.values()):
            put(out/'decision.json',dict(status='UNEVALUABLE_BASELINE_CONDITION',gates=eligibility,
                no_remaining_interventions_run=True,no_prevention_claim=True))
            return
        for condition in design.CONDITIONS:
            if condition=='unchanged':continue
            with rt.condition(condition,bundle):
                conditions[condition]=generate('endpoint',condition)
        decision=qualification.evaluate(data,initial,conditions,True);put(out/'decision.json',decision)
        current=timed('final_selected_integrity',lambda:model_io.named_sha({n:model.get_parameter(n) for n in parent.NAMES}))
        assert current==parent.SPECS['endpoint']['named_sha256']
        assert all(w.grad is None and not w.requires_grad for w in model.parameters())
        rt.close();overlay.detach(model)
        whole=timed('final_public_integrity',lambda:model_io.named_sha(dict(model.named_parameters())))
        assert whole==p['whole_public_named_sha256']
        put(out/'parameter_integrity.json',dict(final_selected_named_sha256=current,whole_public_named_sha256=whole,
            no_parameter_updates=True,no_gradients=True))
        check();complete=True
    except BaseException as exc:
        error=type(exc).__name__
        raise
    finally:
        if rt is not None:
            if not complete:
                rt.contract.abort()
                rt.hook.remove()
            put(out/'primitive_trace.json',rt.trace);put(out/'patch_trace.json',rt.patch_trace)
            np.savez_compressed(out/'patch_vectors.npz',**rt.patch_arrays)
            put(out/'patch_array_manifest.json',dict(arrays=array_manifest(rt.patch_arrays),
                file='patch_vectors.npz',bytes=(out/'patch_vectors.npz').stat().st_size,
                sha256=digest(out/'patch_vectors.npz'),selected_prompt_positions_only=True,
                other_positions_and_actual_neural_execution_remain_source_attested=True))
        put(out/'cost_ledger.json',ledger.export());put(out/'phase_wall_seconds.json',times)
        if time.monotonic()-started>=660:
            complete=False;error=error or 'GlobalDeadlineExceededDuringFinalExport'
        put(out/'execution.json',dict(complete=complete,stage=stage,error_type=error,
            scientific_seconds=time.monotonic()-started,one_global_seconds=660,child_seconds=720,platform_seconds=1200,
            no_training=True,no_model_family_change=True,no_partial_neural_resume=True,
            no_independent_operator_or_prevention_claim=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--protocol',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();main(args.protocol,args.output)
