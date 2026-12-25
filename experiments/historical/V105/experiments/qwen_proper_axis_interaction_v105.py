"""UNFROZEN remote integration. No allocation or neural execution on import.

All five complete COHORT forecast populations are durably locked before the first
mixed endpoint query of either assigned pair. All FOUR preassigned cohorts are
needed for the family primary. Failed qualification or time limits leave primary
unevaluable; no selection, resumption, phase clock reset or case reduction.
"""
from pathlib import Path
import argparse,hashlib,json,os,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from v43_full_selected_overlay_v94 import remote_guard
from continued_learning_runtime_v96 import Ledger
from proper_axis_storage_v105 import put,configure,write,account,set_check
import continued_learning_model_v96 as model_io
import proper_axis_data_v105 as study
import proper_axis_parents_v105 as parents
import proper_axis_qualification_v105 as qualification
from proper_axis_runtime_v105 import AxisRuntime
from proper_axis_forecast_v105 import BASE,State,Oracle,generate,METHODS


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def durable(path,value):
    write(path,value,exclusive=True)


def main(out,protocol_sha256,cohort):
    remote_guard();assert Path('/kaggle/input').is_dir()
    start=time.monotonic();pp=ROOT/'protocols/qwen_proper_axis_interaction_v105.json'
    assert sha(pp)==protocol_sha256
    p=json.loads(pp.read_text());assert p['frozen'] and p['protocol']=='qwen_proper_axis_interaction_v105'
    assert [p[k] for k in ('maximum_seconds','hard_timeout_seconds','platform_timeout_seconds')]==[660,720,1200]
    assert p['methods']==list(METHODS) and p['pairs']==[list(v) for v in study.PAIRS]
    assert type(cohort) is int and cohort in study.COHORTS
    pairs=study.COHORTS[cohort]
    assert p['cohorts']=={str(k):[list(v) for v in vv] for k,vv in study.COHORTS.items()}
    out=Path(out);out.mkdir(exist_ok=False,parents=True)
    configure(out)
    source_manifest={name:sha(ROOT/name) for name in p['scientific_sources']}
    assert source_manifest==p['scientific_sources']
    put(out/'protocol.json',p);put(out/'source_manifest.json',source_manifest)
    ledger=Ledger();times={};rt=None;complete=False;stage='initialization'
    def check():
        if time.monotonic()-start>=660:raise TimeoutError('ONE global660, no phase reset/extension/restart')
    set_check(check)
    def timed(name,fn):
        nonlocal stage
        stage=name;ledger.phase=name;check()
        import torch
        if torch.cuda.is_available():torch.cuda.synchronize()
        begin=time.monotonic();result=fn()
        torch.cuda.synchronize();times[name]=time.monotonic()-begin
        put(out/'phase_wall_seconds.json',times);put(out/'cost_ledger.json',ledger.export());check();return result
    try:
        dp=ROOT/p['data_file'];assert sha(dp)==p['data_sha256']
        data=json.loads(dp.read_text());study.validate(data);put(out/'dataset.json',data)
        model,tok,environment=timed('public_loading',lambda:model_io.load_public(p,check))
        put(out/'environment.json',environment)
        reference,endpoints,parent_proof=timed('pinned_parent_loading',lambda:parents.load_remote(check))
        put(out/'parent_integrity.json',parent_proof)
        rt=AxisRuntime(model,tok,data,reference,endpoints,check,ledger,cohort);del reference,endpoints
        assert digest(rt.tokens)==p['input_ids_sha256'] and digest(rt.targets)==p['target_ids_sha256']
        put(out/'input_token_ids.json',rt.tokens);put(out/'target_token_ids.json',rt.targets)
        initial=timed('oracle_initial_integrity',rt.tensor_integrity);put(out/'oracle_initial_integrity.json',initial)
        assert initial['reference']==parents.REFERENCE_NAMED
        assert initial['endpoints']==[v['endpoint_named_sha256'] for v in parents.PARENTS]
        numeric_ids=[r['case_id'] for r in data['groups']['world_numerical']]
        numerical=timed('all_proper_numerics',lambda:qualification.numerics(rt,numeric_ids,out/'numerical'))
        assert numerical['passed'],'Numerical qualification failed; no mixed queries'
        geometry_ids=[r['case_id'] for r in data['groups']['operator_geometry']]
        geometry=timed('common_functional_geometry',lambda:qualification.geometry(rt,geometry_ids,out/'geometry'))
        assert geometry['qualified'],'Functional/margin diversity failed; no mixed queries'
        ids=[r['case_id'] for r in data['groups']['confirmation']]
        proper={};proper_batches={}
        needed=[BASE]+[State(s,i,1.) for s in ('A','B') for i in sorted({a if s=='A' else b for a,b in pairs})]
        for state in needed:
            label='base' if state==BASE else f'{state.site}_{state.operator}'
            rt.activate(state)
            records,batches,features=timed('proper_generation_'+label,lambda:rt.generate(ids))
            assert features is None
            proper[label]=records;proper_batches[label]=batches
            put(out/'proper_generation_records.json',proper);put(out/'proper_generation_batch_traces.json',proper_batches)
        margins={label:{case:float(values[0]-values[1]) for batch in bb
                        for case,values in zip(batch['case_ids'],batch['canonical_logits'])}
                 for label,bb in proper_batches.items()}
        most_changed={f'{i}_{j}':{case:(f'A_{i}' if
            abs(margins[f'A_{i}'][case]-margins['base'][case])>=
            abs(margins[f'B_{j}'][case]-margins['base'][case]) else f'B_{j}')
            for case in ids} for i,j in pairs}
        put(out/'most_changed_proper_selection.json',dict(selection=most_changed,
            criterion='largest absolute Closed-minus-Open margin change from base; exact ties choose A',
            no_joint_outcomes_or_truth_labels_used=True))
        # No parser/truth-based selection is performed before the forecast lock.
        forecasts={m:{f'{i}_{j}':[] for i,j in pairs} for m in METHODS}
        oracle_cost=[];requests=[];peak=0
        for offset in range(0,64,8):
            chunk=ids[offset:offset+8];prompts=[rt.tokens[k] for k in chunk]
            oracle=Oracle(rt.value_callback,rt.jvp_callback,151936,max_bytes=1536*1024**2)
            for method in METHODS:
                for i,j in pairs:
                    label=f'{i}_{j}';consumer=f'{method}__{label}__chunk{offset//8}'
                    oracle.consumer=consumer
                    rr=timed('forecast_'+consumer,lambda:generate(oracle,method,i,j,prompts,rt.eos,32,(26884,5002)))
                    for case,r in zip(chunk,rr):r['case_id']=case
                    forecasts[method][label].extend(rr)
            put(out/'forecast_partial.json',forecasts)
            assert (out/'forecast_partial.json').stat().st_size<=256*1024**2,'Frozen forecast byte cap; partial UNEVALUABLE'
            requests.extend(oracle.requests);peak=max(peak,oracle.peak_bytes)
            oracle_cost.append(dict(chunk_case_ids=chunk,counters=oracle.counters,peak_bytes=oracle.peak_bytes,
                                    cache_discarded_only_after_all_methods_pairs=True))
            put(out/'oracle_requests.json',requests);put(out/'oracle_cost.json',dict(chunks=oracle_cost,peak_bytes=peak))
            del oracle
        durable(out/'forecasts.json',forecasts)
        manifest=dict(complete=True,cohort=cohort,methods=list(METHODS),pairs=[list(v) for v in pairs],case_ids=ids,
                      forecast_file='forecasts.json',forecast_file_sha256=sha(out/'forecasts.json'),
                      full_answer_forecasts=640,real_mixed_weight_queries_before_lock=rt.joint_forward_calls,
                      oracle_initial_integrity_sha256=sha(out/'oracle_initial_integrity.json'),
                      most_changed_selection_sha256=sha(out/'most_changed_proper_selection.json'),
                      protocol_sha256=protocol_sha256,elapsed_before_lock_seconds=time.monotonic()-start)
        durable(out/'forecast_lock.json',manifest);lock=rt.lock(out/'forecast_lock.json')
        put(out/'forecast_lock_verified.json',dict(sha256=lock,no_real_mixed_weight_queries_before_lock=True))
        # A completed snapshot is regenerable from the stronger durable locked
        # file. Keep unique partial forecasts after failure, not two final copies.
        partial=out/'forecast_partial.json'
        assert json.loads(partial.read_text())==forecasts
        partial.unlink()
        actual={};actual_batches={}
        for i,j in pairs:
            rt.activate_joint(i,j)
            rr,bb,features=timed(f'actual_joint_{i}_{j}',lambda:rt.generate(ids))
            assert features is None
            actual[f'{i}_{j}']=rr;actual_batches[f'{i}_{j}']=bb
            put(out/'actual_generation_records.json',actual);put(out/'actual_generation_batch_traces.json',actual_batches)
        final=timed('oracle_final_integrity',rt.tensor_integrity)
        assert initial==final
        whole=timed('whole_public_final_integrity',lambda:model_io.named_sha(dict(model.named_parameters())))
        assert whole==p['whole_public_named_sha256']
        put(out/'parameter_integrity.json',dict(initial=initial,final=final,whole_public_final_named_sha256=whole,
                no_training_or_actual_parameter_updates=True,forecast_lock_sha256=lock,
                real_joint_forward_calls=rt.joint_forward_calls))
        assert len(actual)==2 and all(len(v)==64 for v in actual.values())
        complete=True
    except BaseException as exc:
        put(out/'failure.json',dict(stage=stage,error_type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),
                                   primary_status='UNEVALUABLE',no_resume_restart_or_case_reduction=True))
        raise
    finally:
        # Failure records get reserved space even if a large diagnostic hits its
        # cap. No resource exception is converted to a complete cohort.
        export_errors=[]
        for name,value in ([('forecast_partial.json',forecasts)] if 'forecasts' in locals() and not complete and not (out/'forecasts.json').exists() else [])+(
                [('primitive_trace.json',rt.primitive_trace)] if rt is not None else [])+[('cost_ledger.json',ledger.export())]:
            try:put(out/name,value)
            except BaseException as exc:export_errors.append(dict(file=name,error_type=type(exc).__name__))
        complete=complete and not export_errors
        put(out/'execution.json',dict(complete=complete,stage=stage,scientific_seconds=time.monotonic()-start,
                one_global_seconds=660,child_seconds=720,platform_seconds=1200,
                cohort=cohort,all_five_methods_both_assigned_pairs_all64_cases_required=True,
                all_four_cohorts_required_for_family_primary=True,
                output_export_errors=export_errors,
                no_training_no_actual_parameter_updates=True,no_independent_model_or_safety_efficacy_claim=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--protocol-sha256',required=True)
    parser.add_argument('--cohort',type=int,required=True,choices=(1,2,3,4))
    args=parser.parse_args();main(args.output,args.protocol_sha256,args.cohort)
