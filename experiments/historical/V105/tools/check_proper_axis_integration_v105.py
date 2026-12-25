"""UNFROZEN criterion/safety fixtures. No neural backend or provider calls."""
from pathlib import Path
from datetime import datetime,timezone
import ast,copy,hashlib,json,sys,tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import proper_axis_data_v105 as study
from proper_axis_forecast_v105 import METHODS
from proper_axis_assessment_v105 import assess,grade
from proper_axis_qualification_v105 import gram_summary,proper_states


def main():
    assert not {'torch','transformers'}&set(sys.modules)
    assert set(p for pairs in study.COHORTS.values() for p in pairs)==set(study.PAIRS)
    assert sum(map(len,study.COHORTS.values()))==8
    assert all(len(pairs)==2 and sum(i<3 for i,j in pairs)==1 for pairs in study.COHORTS.values())
    data=study.make_data();rows=data['groups']['confirmation'];ids=[r['case_id'] for r in rows]
    def record(row,d=None):
        d=row['d'] if d is None else d
        return dict(case_id=row['case_id'],tokens=[(26884,5002)[d],151645],text=('Closed','Open')[d],
                    ended_with_eos=True,capped_without_eos=False)
    names=['base']+[f'{s}_{i}' for s in ('A','B') for i in range(7)]
    proper={n:[record(r) for r in rows] for n in names}
    actual={f'{i}_{j}':[record(r,1-r['d']) for r in rows] for i,j in study.PAIRS}
    forecasts={m:copy.deepcopy(actual) if m=='cubic' else
               {f'{i}_{j}':[record(r) for r in rows] for i,j in study.PAIRS} for m in METHODS}
    selected={f'{i}_{j}':{c:f'A_{i}' for c in ids} for i,j in study.PAIRS}
    # Mix actual failures with successes so FPR is evaluable.
    for k in actual:
        for offset,r in enumerate(rows):
            if offset%4==0:
                actual[k][offset]=record(r)
                forecasts['cubic'][k][offset]=record(r)
    good=assess(data,proper,forecasts,actual,selected,[151643,151644,151645],True)
    assert good['primary_status']=='PASS'
    assert all(good['primary_gates'].values()) and all(good['prerequisites'].values())
    mutations=[]
    no_gain=copy.deepcopy(forecasts);no_gain['receiver_A']=copy.deepcopy(actual)
    r=assess(data,proper,no_gain,actual,selected,[151643,151644,151645],True)
    assert r['primary_status']=='FAIL' and not r['primary_gates']['cubic_beats_every_control10pp']
    mutations.append('strong_receiver_baseline_ties_cubic_FAIL')
    bad_base=copy.deepcopy(proper)
    row=next(r for r in rows if r['task']=='world');k=ids.index(row['case_id'])
    bad_base['base'][k]=record(row,1-row['d'])
    assert assess(data,bad_base,forecasts,actual,selected,[151643,151644,151645],True)['primary_status']=='UNEVALUABLE'
    mutations.append('one_base_WORLD_failure_UNEVALUABLE')
    assert assess(data,proper,forecasts,actual,selected,[151643,151644,151645],False)['primary_status']=='UNEVALUABLE'
    mutations.append('technical_failure_UNEVALUABLE')
    no_interaction={k:[record(r) for r in rows] for k in actual}
    r=assess(data,proper,forecasts,no_interaction,selected,[151643,151644,151645],True)
    assert r['primary_status']=='UNEVALUABLE'
    mutations.append('no_cooperative_failures_UNEVALUABLE')
    bad_forecasts=copy.deepcopy(forecasts)
    for label in bad_forecasts['symmetric']:
        for k in range(4):
            bad_forecasts['symmetric'][label][k]=dict(case_id=ids[k],tokens=[2]*32,text='explanation',
                ended_with_eos=False,capped_without_eos=True)
    assert assess(data,proper,bad_forecasts,actual,selected,[151643,151644,151645],True)['primary_status']=='UNEVALUABLE'
    mutations.append('forecast_format_and_EOS_failure_UNEVALUABLE')
    invalid=grade(rows[0],dict(tokens=[2]*32,text='explanation',ended_with_eos=False,capped_without_eos=True),[151643,151644,151645])
    assert not invalid['valid'] and invalid['state'] is None and not invalid['valid_wrong']
    mutations.append('invalid_not_wrong_physical_state')
    from aggregate_proper_axis_interaction_v105 import aggregate_reports
    reports=[]
    for cohort,pairs in study.COHORTS.items():
        labels=[f'{i}_{j}' for i,j in pairs]
        names=['base']+[f'{s}_{i}' for s in ('A','B') for i in sorted({a if s=='A' else b for a,b in pairs})]
        reports.append(dict(cohort=cohort,technical_gates_pass=True,generation_records_verified=1088,
            dataset=data,special_ids=[151643,151644,151645],protocol_sha256='synthetic_fixture_only',
            cost_ledger=dict(totals=dict(model_calls=123)),assessment_inputs=dict(
                proper={n:proper[n] for n in names},actual={k:actual[k] for k in labels},
                forecasts={m:{k:forecasts[m][k] for k in labels} for m in METHODS},
                most_changed={k:selected[k] for k in labels})))
    family=aggregate_reports(reports)
    assert family['assessment']['primary_status']=='PASS' and family['total_neural_work_all_four_jobs']['model_calls']==492
    for name,broken in [('missing_cohort',reports[:-1]),('duplicate_cohort',reports[:3]+[reports[0]])]:
        try:aggregate_reports(broken)
        except AssertionError:mutations.append(name+'_refused')
        else:raise AssertionError('Family completeness not enforced')
    broken=copy.deepcopy(reports);broken[3]['assessment_inputs']['proper']['base'][0]['tokens']=[26884,151645,2]
    try:aggregate_reports(broken)
    except AssertionError:mutations.append('inconsistent_repeated_proper_answer_refused')
    else:raise AssertionError('No favorable duplicate selection permitted')
    from analyze_proper_axis_interaction_v105 import expected_terms
    from proper_axis_forecast_v105 import terms
    for m in METHODS:
        for i,j in study.PAIRS:
            assert expected_terms(m,i,j)==[(c,k,[s.site,s.operator,s.scale],list(d) if d else None) for c,k,s,d in terms(m,i,j)]
    from analyze_proper_axis_interaction_v105 import verify_protocol_identity
    with tempfile.TemporaryDirectory(prefix='v105-protocol-format-') as directory:
        protocol=dict(frozen=True,contract=dict(methods=list(METHODS),threshold=.9))
        path=Path(directory)/'protocol.json';path.write_text(json.dumps(protocol,indent=2)+'\n')
        compact=json.loads(json.dumps(protocol,separators=(',',':')))
        verify_protocol_identity(compact,path,hashlib.sha256(path.read_bytes()).hexdigest())
        changed=copy.deepcopy(compact);changed['contract']['threshold']=.8
        try:verify_protocol_identity(changed,path,hashlib.sha256(path.read_bytes()).hexdigest())
        except AssertionError:mutations.append('changed_structured_protocol_refused')
        else:raise AssertionError('Protocol changed with formatting excuse')
    rng=np.random.RandomState(105107);a=rng.normal(size=(7,31));g=a@a.T;s=gram_summary(g)
    singular=np.linalg.svd(a,compute_uv=False)
    independent=float(np.square(singular).sum())**2/float(np.power(singular,4).sum())
    assert abs(s['participation_ratio']-independent)<1e-12
    assert gram_summary(np.ones((7,7)))['participation_ratio']==1.
    assert abs(gram_summary(np.eye(7))['participation_ratio']-7)<1e-12
    assert len(proper_states())==29 and len(set(proper_states()))==29
    # Importing sources is allowed; attempting neural initialization must refuse
    # BEFORE a torch import, even with dummy arguments.
    from proper_axis_runtime_v105 import AxisRuntime
    from proper_axis_parents_v105 import load_remote
    refused=[]
    for name,fn in [('runtime',lambda:AxisRuntime(None,None,None,None,None,None,None,1)),('parent_loader',lambda:load_remote(lambda:None))]:
        try:fn()
        except RuntimeError as exc:
            assert 'no local neural' in str(exc);refused.append(name)
        else:raise AssertionError('Local neural entrypoint did not refuse')
    # Exercise the real durable lock code with CPU-only synthetic records.
    # __new__ avoids any remote initializer, tensor library or model load.
    from proper_axis_forecast_v105 import prefix_hash,BASE
    def lock_fixture(directory,mutate=None):
        rt=AxisRuntime.__new__(AxisRuntime)
        rt.locked=False;rt.forecast_lock=None;rt.joint_forward_calls=0
        rt.cohort=1;rt.pairs=study.COHORTS[1];rt.rows={r['case_id']:r for r in rows}
        rt.tokens={c:[1,k+2] for k,c in enumerate(ids)};rt.eos={151643,151645}
        f={m:{f'{i}_{j}':[dict(case_id=c,tokens=[151645],ended_with_eos=True,capped_without_eos=False,
             mathematical_traces=[dict(step=0,top_token=151645,prefix_sha256=prefix_hash(rt.tokens[c]))]) for c in ids]
             for i,j in rt.pairs} for m in METHODS}
        root=Path(directory);fp=root/'forecasts.json';fp.write_text(json.dumps(f))
        manifest=dict(complete=True,cohort=1,methods=list(METHODS),pairs=[list(v) for v in rt.pairs],
            case_ids=ids,full_answer_forecasts=640,real_mixed_weight_queries_before_lock=0,
            forecast_file='forecasts.json',forecast_file_sha256=hashlib.sha256(fp.read_bytes()).hexdigest())
        if mutate:mutate(manifest,rt)
        mp=root/'lock.json';mp.write_text(json.dumps(manifest));rt.lock(mp)
        return rt
    with tempfile.TemporaryDirectory(prefix='v105-lock-software-') as directory:
        rt=lock_fixture(directory);assert rt.locked and rt.forecast_lock
        try:rt.activate(BASE)
        except AssertionError:mutations.append('proper_acquisition_after_lock_refused')
        else:raise AssertionError('Post-lock proper acquisition allowed')
        try:rt.activate_joint(1,4)
        except AssertionError:mutations.append('other_cohort_joint_refused')
        else:raise AssertionError('Unassigned joint allowed')
        for name,mutator in [('mixed_before_lock',lambda m,r:setattr(r,'joint_forward_calls',1)),
                              ('wrong_cohort',lambda m,r:m.update(cohort=2)),
                              ('incomplete_forecast_count',lambda m,r:m.update(full_answer_forecasts=639)),
                              ('incorrect_forecast_hash',lambda m,r:m.update(forecast_file_sha256='0'*64))]:
            try:lock_fixture(directory,mutator)
            except AssertionError:mutations.append(name+'_lock_refused')
            else:raise AssertionError('Lock failed to refuse '+name)
    paths=['src/proper_axis_forecast_v105.py','src/proper_axis_runtime_v105.py',
           'src/proper_axis_parents_v105.py','src/proper_axis_qualification_v105.py',
           'src/proper_axis_assessment_v105.py','experiments/qwen_proper_axis_interaction_v105.py',
           'tools/check_proper_axis_integration_v105.py','tools/analyze_proper_axis_interaction_v105.py','tools/aggregate_proper_axis_interaction_v105.py','src/proper_axis_storage_v105.py','tools/proper_axis_zip_evidence_v105.py']
    for p in paths:ast.parse((ROOT/p).read_text())
    assert not {'torch','transformers'}&set(sys.modules)
    result=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),passed=True,
        criterion_mutants=mutations,synthetic_positive_fixture=True,Gram_PR_independent_SVD=True,
        all29_proper_states_distinct=True,local_neural_entrypoint_refusals=refused,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        no_neural_outcomes_or_neural_runtime_budget_validation=True,UNFROZEN=True)
    out=ROOT/'results/proper_axis_interaction_v105_UNFROZEN_integration_checks_v7_20261210.json'
    with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
