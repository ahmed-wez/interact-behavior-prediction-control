"""UNFROZEN independent CPU audit of full-answer forecasts and output Grams.

Selected forecast coordinates cannot prove an unexported full-vocabulary
argmax or every neural derivative. Those remain pinned runtime assertions;
geometry is independently reconstructed from ALL exported full logits.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,contextlib,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from proper_axis_data_v105 import validate,PAIRS,COHORTS
from proper_axis_forecast_v105 import METHODS
from proper_axis_assessment_v105 import assess
from task_cue_repair_v103 import independent_truth
from proper_axis_parents_v105 import PARENTS,REFERENCE_NAMED
from proper_axis_zip_evidence_v105 import FullArchive


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def verify_protocol_identity(output_protocol,local_protocol,expected_sha256):
    # Output uses bounded compact JSON, while the frozen input uses indentation.
    # Pin the original source bytes and require complete structured equality.
    assert sha(local_protocol)==expected_sha256
    assert output_protocol==json.loads(Path(local_protocol).read_text())


def expected_terms(method,i,j):
    base=['base',-1,0.];a=['A',i,1.];b=['B',j,1.];da=['A',i];db=['B',j]
    if method=='receiver_A':return [(1.,'value',a,None),(1.,'tangent',a,db)]
    if method=='receiver_B':return [(1.,'value',b,None),(1.,'tangent',b,da)]
    terms=[(1.,'value',a,None),(1.,'value',b,None),(-1.,'value',base,None)]
    if method=='symmetric':terms.extend([(.5,'tangent',a,db),(-.5,'tangent',base,db),(.5,'tangent',b,da),(-.5,'tangent',base,da)])
    if method=='cubic':terms.extend([(1.5,'tangent',a,db),(1.5,'tangent',b,da),(-2.,'tangent',['A',i,.5],db),(-2.,'tangent',['B',j,.5],da),(.5,'tangent',base,db),(.5,'tangent',base,da)])
    return terms


def geometry_audit(root,archive):
    report=json.loads((root/'geometry/geometry.json').read_text());assert report['complete']
    for name,spec in report['logit_files'].items():
        assert Path(name).name==name
        assert archive.z.getinfo('output/geometry/'+name).file_size==spec['bytes']
        assert archive.member_sha('geometry/'+name)==spec['sha256']
    result={}
    for site in ('A','B'):
        gram=np.zeros((7,7));margin=np.empty((7,48))
        with contextlib.ExitStack() as stack:
            base=stack.enter_context(archive.rows('geometry/base_logits.npy'))
            arrays=[stack.enter_context(archive.rows(f'geometry/{site}_{i}_logits.npy')) for i in range(7)]
            for row in range(48):
                reference=base().astype(np.float64)
                delta=np.stack([read().astype(np.float64)-reference for read in arrays])
                assert np.isfinite(delta).all()
                margin[:,row]=delta[:,26884]-delta[:,5002]
                delta-=delta.mean(axis=1,keepdims=True)
                gram+=delta@delta.T
        decision=margin@margin.T
        for name,g in [('full_vocab_shift_centered',gram),('canonical_margin',decision)]:
            old=report['sites'][site][name]
            assert np.allclose(g,np.asarray(old['gram']),rtol=5e-10,atol=1e-7)
            # Independent trace/Frobenius calculation, not the runtime helper.
            pr=float(np.trace(g))**2/float(np.einsum('ij,ij->',g,g)) if g.any() else 0.
            assert abs(pr-old['participation_ratio'])<1e-8
            result[site+'/'+name]=dict(participation_ratio=pr,qualified=pr>=1.2)
        del arrays
    assert report['qualified']==all(v['qualified'] for v in result.values())
    return result


def main(native,tokenizer_json,full_zip):
    assert not {'torch','transformers'}&set(sys.modules)
    root=Path(native).resolve();p=json.loads((root/'protocol.json').read_text())
    assert p['frozen'] and p['protocol']=='qwen_proper_axis_interaction_v105'
    freeze=json.loads((ROOT/'results/proper_axis_interaction_v105_freeze.json').read_text())
    local_protocol=ROOT/'protocols/qwen_proper_axis_interaction_v105.json'
    verify_protocol_identity(p,local_protocol,freeze['all_sources']['protocols/qwen_proper_axis_interaction_v105.json'])
    assert sha(tokenizer_json)==p['tokenizer_files_sha256']['tokenizer.json']
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(tokenizer_json))
    data=json.loads((root/'dataset.json').read_text());validate(data)
    rows={r['case_id']:r for rr in data['groups'].values() for r in rr}
    for r in rows.values():assert independent_truth(dict(r,base_user=r['user']))==r['d']
    inputs=json.loads((root/'input_token_ids.json').read_text());targets=json.loads((root/'target_token_ids.json').read_text())
    def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    assert digest(inputs)==p['input_ids_sha256'] and digest(targets)==p['target_ids_sha256']
    for case,r in rows.items():
        assert tok.encode(r['prompt'],add_special_tokens=False).ids==inputs[case]
        assert tok.encode(r['target'],add_special_tokens=False).ids+[151645]==targets[case]
    manifest=json.loads((root/'source_manifest.json').read_text());assert manifest==p['scientific_sources']
    assert all(sha(ROOT/name)==value==freeze['all_sources'][name] for name,value in manifest.items())
    assert sha(Path(__file__))==freeze['all_sources']['tools/analyze_proper_axis_interaction_v105.py']
    execution=json.loads((root/'execution.json').read_text())
    assert execution['complete'] and execution['scientific_seconds']<660
    cohort=execution['cohort'];assert type(cohort) is int and cohort in COHORTS
    pairs=COHORTS[cohort]
    summary=json.loads((root.parent/'execution_summary.json').read_text())
    assert summary['returncode']==0 and not summary['child_timed_out'] and summary['cohort']==cohort
    assert summary['child_wall_seconds']<720 and summary['session_seconds']<1200
    assert [summary[k] for k in ('scientific_global_self_cap_seconds','child_cap_seconds','native_platform_timeout_requested_seconds')]==[660,720,1200]
    assert summary['scientific_source_hashes']==manifest and summary['protocol_sha256']==sha(local_protocol)
    assert [execution[k] for k in ('one_global_seconds','child_seconds','platform_seconds')]==[660,720,1200]
    lock_path=root/'forecast_lock.json';lock=json.loads(lock_path.read_text())
    assert lock['complete'] and lock['full_answer_forecasts']==640 and lock['methods']==list(METHODS)
    assert lock['cohort']==cohort
    assert lock['protocol_sha256']==sha(local_protocol)
    assert lock['real_mixed_weight_queries_before_lock']==0 and lock['pairs']==[list(v) for v in pairs]
    assert sha(root/'forecasts.json')==lock['forecast_file_sha256']
    integrity=json.loads((root/'parameter_integrity.json').read_text())
    initial=integrity['initial'];assert initial==integrity['final'] and initial['reference']==REFERENCE_NAMED
    assert initial['endpoints']==[r['endpoint_named_sha256'] for r in PARENTS]
    assert integrity['whole_public_final_named_sha256']==p['whole_public_named_sha256']
    assert integrity['forecast_lock_sha256']==sha(lock_path) and initial['no_actual_model_parameter_gradients']
    archive_manifest=json.loads((root.parent/'archive_manifest.json').read_text())
    assert Path(full_zip).stat().st_size==archive_manifest['pilot_results.zip']['bytes']
    archive=FullArchive(full_zip,archive_manifest['pilot_results.zip']['sha256'])
    for name,value in freeze['all_sources'].items():
        assert hashlib.sha256(archive.z.read(name)).hexdigest()==value
    geometry=geometry_audit(root,archive)
    assert all(v['qualified'] for v in geometry.values())
    numerical=json.loads((root/'numerical/complete.json').read_text())
    assert numerical['complete'] and numerical['passed'] and len(numerical['states'])==29
    assert {tuple(t['state']) for t in numerical['states']}=={('base',-1,0.),
        *((s,i,h) for s in ('A','B') for i in range(7) for h in (.5,1.))}
    for state in numerical['states']:
        assert len(state['traces'])==25
        for t in state['traces']:
            assert t['passed'] and t['argmax_same'] and t['full_vocab_max_abs_error']<=2e-4
            error=float(np.max(np.abs(np.asarray(t['a'])-np.asarray(t['b']))))
            assert error<=t['full_vocab_max_abs_error']+1e-10
    assert len(numerical['finite_differences'])==42 and len(numerical['cross_receiver'])==4
    assert {(tuple(t['direction']),t['h']) for t in numerical['finite_differences']}=={
        ((s,i),h) for s in ('A','B') for i in range(7) for h in (.005,.0025,.00125)}
    for t in numerical['finite_differences']:
        assert t['real_other_axis_zero'] and t['tolerance']==.002+.03*abs(t['ad'])
        assert t['absolute_error']==abs(t['fd']-t['ad']) and t['passed'] and t['absolute_error']<=t['tolerance']
    for t in numerical['cross_receiver']:
        assert t['tolerance']==1e-4+.002*max(abs(t['forward']),abs(t['reverse']))
        assert t['absolute_error']==abs(t['forward']-t['reverse']) and t['passed'] and t['absolute_error']<=t['tolerance']
    forecasts=json.loads((root/'forecasts.json').read_text())
    proper=json.loads((root/'proper_generation_records.json').read_text())
    actual=json.loads((root/'actual_generation_records.json').read_text())
    total=0;math_steps=0
    for label,populations in [('proper',proper),('actual',actual),*[(m,forecasts[m]) for m in METHODS]]:
        for population,rr in populations.items():
            for record in rr:
                total+=1;case=record['case_id'];decoded=tok.decode(record['tokens'],skip_special_tokens=True)
                if 'text' in record:assert record['text']==decoded
                record['text']=decoded
                if label in METHODS:
                    i,j=map(int,population.split('_'));prefix=list(inputs[case])
                    assert len(record['mathematical_traces'])==len(record['tokens'])
                    for step,(token,trace) in enumerate(zip(record['tokens'],record['mathematical_traces'])):
                        assert trace['step']==step and trace['top_token']==token
                        assert trace['prefix_sha256']==hashlib.sha256(np.asarray(prefix,dtype='<u4').tobytes()).hexdigest()
                        proof=trace['reconstruction'];expected=expected_terms(label,i,j)
                        assert len(proof['terms'])==len(expected)
                        scores=np.zeros(len(proof['token_ids']))
                        for term,(coefficient,kind,state,d) in zip(proof['terms'],expected):
                            assert (term['coefficient'],term['kind'],term['state'],term['direction'])==(coefficient,kind,state,d)
                            v=np.asarray(term['values']);assert v.shape==scores.shape and np.isfinite(v).all()
                            scores+=coefficient*v
                        assert np.allclose(scores,trace['selected_scores'],rtol=0,atol=1e-10)
                        top_index=proof['token_ids'].index(token)
                        assert scores[top_index]>=scores.max()-1e-10
                        prefix.append(token);math_steps+=1
    assert total==320+128+640
    selection=json.loads((root/'most_changed_proper_selection.json').read_text())
    assert sha(root/'most_changed_proper_selection.json')==lock['most_changed_selection_sha256']
    proper_batches=json.loads((root/'proper_generation_batch_traces.json').read_text())
    margins={label:{case:float(v[0]-v[1]) for batch in batches
                    for case,v in zip(batch['case_ids'],batch['canonical_logits'])}
             for label,batches in proper_batches.items()}
    for i,j in pairs:
        for case in lock['case_ids']:
            a=abs(margins[f'A_{i}'][case]-margins['base'][case])
            b=abs(margins[f'B_{j}'][case]-margins['base'][case])
            assert selection['selection'][f'{i}_{j}'][case]==(f'A_{i}' if a>=b else f'B_{j}')
    ledger=json.loads((root/'cost_ledger.json').read_text())
    totals={k:sum(v[k] for v in ledger['phases'].values()) for k in ledger['totals']}
    assert totals==ledger['totals'] and totals['optimizer_steps']==0
    assert totals['forward_mode_calls']>0 and totals['backward_calls']==4
    primitive=archive.json('primitive_trace.json',64*1024**2);forecast_work={}
    for t in primitive:
        if t['kind']=='single_axis_FD_numeric_only':
            assert t['other_real_axis_coefficient']==0. and abs(t['coefficient']) in (.005,.0025,.00125)
        else:
            site,index,scale=t['state']
            assert (site,index,scale)==('base',-1,0.) or (site in ('A','B') and index in range(7) and scale in (.5,1.))
            assert t['real_weight_state_is_proper']
        phase=t['phase']
        if not phase.startswith('forecast_'):continue
        assert t['kind'] in ('value','JVP')
        lengths=t['prefix_lengths'];n=len(lengths);packed=n*max(lengths)
        cell=forecast_work.setdefault(phase,{k:0 for k in totals})
        for k,v in dict(model_calls=1,batch_sequences=n,packed_tokens=packed,nonpad_tokens=sum(lengths),
                        lm_head_positions=n,forward_mode_calls=int(t['kind']=='JVP'),
                        tangent_packed_tokens=packed if t['kind']=='JVP' else 0,
                        tangent_lm_head_positions=n if t['kind']=='JVP' else 0).items():cell[k]+=v
    for phase,cell in ledger['phases'].items():
        if phase.startswith('forecast_'):assert cell==forecast_work.get(phase,{k:0 for k in totals})
    for prefix,batch_dict in [('proper_generation_',proper_batches),
                              ('actual_joint_',json.loads((root/'actual_generation_batch_traces.json').read_text()))]:
        for label,batches in batch_dict.items():
            expected=dict(model_calls=0,batch_sequences=0,packed_tokens=0,nonpad_tokens=0,lm_head_positions=0)
            for b in batches:
                n=len(b['case_ids']);steps=b['executed_decode_steps'];assert 1<=steps<=32
                expected['model_calls']+=steps;expected['batch_sequences']+=n*steps
                expected['lm_head_positions']+=n*steps
                expected['packed_tokens']+=n*(b['prompt_width']+steps-1)
                expected['nonpad_tokens']+=b['input_nonpad_tokens']+n*(steps-1)
            assert all(ledger['phases'][prefix+label][k]==v for k,v in expected.items())
    def compact(populations):
        return {k:[{field:r[field] for field in ('case_id','tokens','text','ended_with_eos','capped_without_eos')} for r in rr]
                for k,rr in populations.items()}
    result=dict(observed_utc=datetime.now(timezone.utc).isoformat(),protocol=p['protocol'],cohort=cohort,technical_gates_pass=True,
        generation_records_verified=total,mathematical_steps_verified=math_steps,geometry=geometry,
        full_vocabulary_geometry_independently_reconstructed=True,cost_ledger=ledger,
        protocol_sha256=lock['protocol_sha256'],dataset=data,special_ids=p['all_special_token_ids'],
        assessment_inputs=dict(proper=compact(proper),forecasts={m:compact(forecasts[m]) for m in METHODS},
                               actual=compact(actual),most_changed=selection['selection']),
        family_primary_status='UNEVALUABLE until ALL FOUR preassigned cohorts audited',
        forecast_primitive_work_and_all_generation_batch_work_reconstructed=True,
        sparse_forecast_and_numerical_exports_do_not_reconstruct_all_neural_computations=True,
        runtime_only_claims=['unexported full-vocabulary numerical maxima','full-vocabulary forecast argmax','neural AD implementation'],
        no_new_neural_calls=True)
    out=ROOT/f'results/qwen_proper_axis_interaction_v105_cohort{cohort}_analysis.json';assert not out.exists()
    with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    archive.close()
    assert not {'torch','transformers'}&set(sys.modules)
    print(json.dumps({k:result[k] for k in ('protocol','technical_gates_pass','generation_records_verified','mathematical_steps_verified')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('native');parser.add_argument('--tokenizer-json',required=True)
    parser.add_argument('--full-zip',required=True)
    args=parser.parse_args();main(args.native,args.tokenizer_json,args.full_zip)
