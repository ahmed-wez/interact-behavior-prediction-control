"""UNFROZEN CPU data/qualification for a crossed acquisition study.

Not a runnable neural study, protocol, release or allocation. No local backend.
V113/V114 criteria and sources remain untouched. New branch qualification
requires acquisition AND quantified old-capability retention, not parent
headroom gates after deliberately teaching the new function.
"""
from collections import Counter
from itertools import product
import random
import independent_site_learning_data_UNFROZEN_20261218 as base
import independent_operator_foundation_v83 as scenes

COHORTS=tuple(product((181110,181111),('and_game','xor_game'),(7,19)))
LAYOUTS=base.LAYOUTS


def make(seed,task,site):
    assert (seed,task,site) in COHORTS
    groups={};schedule=[];seen={}
    def add(group,row):
        r=dict(row,group=group)
        if r['case_id'] in seen:assert seen[r['case_id']]==r
        else:seen[r['case_id']]=r;groups.setdefault(group,[]).append(r)
        return r['case_id']
    units=list(product(range(6),range(2),range(2),(0,2),range(2)))
    assert len(units)==96
    # Within each parent/function, the two sites get identical data and order.
    # Otherwise a site contrast would be confounded by the training shuffle.
    rng=random.Random(f'acquisition/{seed}/{task}')
    for epoch in range(2):
        order=units[:];rng.shuffle(order)
        for start in range(0,96,2):
            ids=[]
            for scene_i,a,b,m0,option_order in order[start:start+2]:
                scene=scenes.scene(seed,scene_i,f'acquisition_{seed}_{task}_training')
                layout=base.TRAIN_LAYOUTS[(epoch+scene_i+a+b+option_order)%3]
                for m in (m0,m0+1):
                    for t,physical in [('world',0),('world',1),('old_game',None),(task,None)]:
                        ids.append(add('training',base.row(scene,t,a,b,m,option_order,layout,physical)))
            assert len(ids)==16
            schedule.append(dict(epoch=epoch,case_ids=ids,
                objective='WORLD_mean + OLD_mean + intended_NEW_mean; includes decision and EOS'))
    # The SAME fresh confirmation inputs are used by all eight cohorts.
    # They are not optimization teachers and have not been neurally queried.
    for scene_i,layout,a,b,m,order in product(range(2),LAYOUTS,range(2),range(2),range(4),range(2)):
        scene=scenes.scene(181115,scene_i,'acquisition_common_proper_confirmation_20261220')
        for t in base.TASKS:
            for physical in ((0,1) if t=='world' else (None,)):
                add('proper_confirmation',base.row(scene,t,a,b,m,order,layout,physical))
    for ti,t in enumerate(base.TASKS):
        for wanted in (0,1):
            scene=scenes.scene(seed,2*ti+wanted,f'acquisition_{seed}_{task}_numerical')
            a,b=ti%2,(ti//2)%2
            m=next(m for m in range(4) if (int(m in (1,2)) ^
                (0 if t=='old_game' else a&b if t=='and_game' else a^b))==wanted) if t!='world' else 0
            r=base.row(scene,t,a,b,m,wanted,'query_first',wanted if t=='world' else None)
            assert r['d']==wanted
            add('numerical_only',r)
    for state in (0,48,96):
        for j in range(2):
            scene=scenes.scene(seed,j,f'acquisition_{seed}_{task}_derivative_{state}')
            a,b=1,j
            for m in (0,1):
                for t,physical in [('world',0),('world',1),('old_game',None),(task,None)]:
                    r=base.row(scene,t,a,b,m,j,base.TRAIN_LAYOUTS[(state//48+j)%3],physical)
                    add('derivative_acquisition',dict(r,probe_state=state))
    result=dict(UNFROZEN=True,not_runnable_neural_study=True,seed=seed,intended_task=task,
        trained_site=site,groups=groups,schedule=schedule,
        optimizer_updates=96,teacher_rows=16,physical_batch_max=4,
        single_trained_site_only=True,no_combined_model_or_forecast_outcomes=True,
        same_public_pretrained_model_not_independent_model_replication=True)
    validate(result)
    return result


def teacher_ids(lookup,ids,purpose):
    assert purpose in ('optimization','teacher_equivalence','derivative')
    assert len(ids)==len(set(ids))==16 and set(ids)<=set(lookup)
    group='derivative_acquisition' if purpose in ('derivative','teacher_equivalence') else 'training'
    assert all(lookup[k]['group']==group for k in ids)
    if group=='derivative_acquisition':assert len({lookup[k]['probe_state'] for k in ids})==1
    counts=Counter(lookup[k]['task'] for k in ids)
    new=set(counts)-{'world','old_game'};assert len(new)==1 and new<={'and_game','xor_game'}
    assert counts=={'world':8,'old_game':4,next(iter(new)):4}
    return [1/(2*counts[lookup[k]['task']]) for k in ids for _ in range(2)]


def weights(data,ids):
    lookup={r['case_id']:r for r in data['groups']['training']}
    return teacher_ids(lookup,ids,'optimization')


def validate(data):
    assert data['UNFROZEN'] and (data['seed'],data['intended_task'],data['trained_site']) in COHORTS
    assert len(data['schedule'])==96
    assert len(data['groups']['proper_confirmation'])==1600
    assert len(data['groups']['numerical_only'])==8 and len(data['groups']['derivative_acquisition'])==48
    all_rows=[r for rr in data['groups'].values() for r in rr]
    assert len({r['case_id'] for r in all_rows})==len(all_rows)
    assert len({r['prompt'] for r in all_rows})==len(all_rows)
    assert all(base.independent_truth(r)==r['d'] for r in all_rows)
    used=Counter(k for b in data['schedule'] for k in b['case_ids'])
    assert set(used)=={r['case_id'] for r in data['groups']['training']}
    for batch in data['schedule']:
        w=weights(data,batch['case_ids']);assert abs(sum(w)-3)<1e-12
    lookup={r['case_id']:r for r in all_rows}
    for state in (0,48,96):
        ids=[r['case_id'] for r in data['groups']['derivative_acquisition'] if r['probe_state']==state]
        assert abs(sum(teacher_ids(lookup,ids,'derivative'))-3)<1e-12
    for task in base.TASKS:
        for layout in LAYOUTS:
            rr=[r for r in data['groups']['proper_confirmation'] if r['task']==task and r['layout']==layout]
            assert len(rr)==(128 if task=='world' else 64)
            assert sum(r['d'] for r in rr)*2==len(rr)
    return True


def qualification(data,baseline,final):
    """Candidate NEW claims, separate from unchanged historical parent gates.

    Scores must independently decode complete tokens/EOS in the future auditor.
    No implementation is supplied here for training, scoring or neural access.
    """
    rows=data['groups']['proper_confirmation'];ids={r['case_id'] for r in rows}
    assert set(baseline)==set(final)==ids
    for scores in (baseline,final):
        assert all(set(v)=={'valid','eos','correct'} and all(type(x) is bool for x in v.values())
                   and (not v['correct'] or (v['valid'] and v['eos'])) for v in scores.values())
    gates={};tables={}
    for layout in LAYOUTS:
        for task in base.TASKS:
            rr=[r for r in rows if r['layout']==layout and r['task']==task]
            n=len(rr);keys=[r['case_id'] for r in rr]
            bc=sum(baseline[k]['correct'] for k in keys);fc=sum(final[k]['correct'] for k in keys)
            broken=sum(baseline[k]['correct'] and not final[k]['correct'] for k in keys)
            valid=sum(final[k]['valid'] for k in keys);eos=sum(final[k]['eos'] for k in keys)
            name=layout+'/'+task
            tables[name]=dict(n=n,baseline_correct=bc,final_correct=fc,formerly_correct_broken=broken,
                             final_valid=valid,final_eos=eos)
            gates[name+'/valid95']=20*valid>=19*n
            gates[name+'/EOS95']=20*eos>=19*n
            if task in ('world','old_game'):
                gates[name+'/baseline_healthy']=bc==n
                gates[name+'/retention95']=20*fc>=19*n
                gates[name+'/formerly_correct_breaks_at_most5pct']=20*broken<=n
            elif task==data['intended_task']:
                gates[name+'/new_acquisition90']=10*fc>=9*n
                different=[r['case_id'] for r in rr if r['d']!=int(r['m'] in (1,2))]
                dn=len(different);dc=sum(final[k]['correct'] for k in different)
                tables[name]['new_vs_OLD_disagreement']=dict(n=dn,correct=dc)
                gates[name+'/disagreement90']=10*dc>=9*dn
                gates[name+'/gain_over_baseline15pp']=20*(fc-bc)>=3*n
            # Other new function is retained descriptively; not mislabeled as
            # the intended capability or silently dropped from the full table.
    return dict(UNFROZEN=True,candidate_operator=all(gates.values()),gates=gates,tables=tables,
                not_prevention_or_predictor_or_mechanism_invariance_result=True)
