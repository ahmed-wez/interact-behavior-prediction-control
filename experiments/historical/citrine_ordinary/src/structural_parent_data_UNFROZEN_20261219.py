"""Stage4A only: public-model WORLD/OLD acquisition and parent qualification.

No branches/joint models. All five held structures and both new-rule headroom
panels retained. Full foundation is bound by seed/hash, not queried by runtime.
"""
import hashlib,json
from collections import Counter
import independent_site_learning_data_UNFROZEN_20261218 as foundation
import independent_operator_foundation_v83 as base

GROUPS=('parent_training','old_health','new_headroom','numerical_only','derivative_parent')
STATES=('initial','parent_midpoint','parent_final')

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def make(seed):
    source=foundation.make(seed)
    groups={g:[dict(r) for r in source['groups'][g]] for g in GROUPS if g not in ('numerical_only',)}
    groups['numerical_only']=[dict(r,group='numerical_only') for r in source['groups']['world_numerical']]
    for i in range(4):
        scene=base.scene(seed,i,f'structural_parent_midpoint_gradient_{seed}_20261219')
        for order in (0,1):
            for task,physical in (('world',order),('old_game',None)):
                row=foundation.row(scene,task,i//2,i%2,i,order,foundation.LAYOUTS[(i+seed)%5],physical)
                groups['derivative_parent'].append(dict(row,group='derivative_parent',probe_state='parent_midpoint'))
    result=dict(UNFROZEN=True,seed=seed,groups=groups,schedule=source['schedules']['parent'],
        foundation_sha256=digest(source),no_branches_or_joint_queries=True,
        no_new_rule_optimization_teachers=True,training_layouts=list(foundation.TRAIN_LAYOUTS),
        held_layouts=list(foundation.LAYOUTS),gradient_states=[0,48,96],
        gradient_probe_states=list(STATES),optimizer_updates=96,teacher_batch_rows=16,
        maximum_physical_batch=4,teacher_microbatches=4,
        initial_behavior_generation=False,final_behavior_generation_rows=1600,
        no_prevention_claim_for_parent_acquisition=True)
    validate(result);return result

def validate(data):
    assert data['seed'] in foundation.SEEDS and set(data['groups'])==set(GROUPS)
    assert data['optimizer_updates']==96 and data['teacher_batch_rows']==16 and data['maximum_physical_batch']==4
    assert data['initial_behavior_generation'] is False and data['final_behavior_generation_rows']==1600
    rows={r['case_id']:r for rr in data['groups'].values() for r in rr}
    assert len(rows)==sum(map(len,data['groups'].values()))==2808
    assert len({r['prompt'] for r in rows.values()})==len(rows)
    scenes={g:{r['scene_unit'] for r in rr} for g,rr in data['groups'].items()}
    assert all(scenes[a].isdisjoint(scenes[b]) for a in scenes for b in scenes if a<b)
    for r in rows.values():assert r['d']==foundation.independent_truth(r) and r['target']==('Closed','Open')[r['d']]
    assert {g:len(v) for g,v in data['groups'].items()}==dict(parent_training=1152,old_health=960,new_headroom=640,numerical_only=8,derivative_parent=48)
    assert len(data['schedule'])==96
    usage=Counter(k for b in data['schedule'] for k in b['case_ids'])
    assert set(usage)=={r['case_id'] for r in data['groups']['parent_training']}
    for k,n in usage.items():assert n==(2 if rows[k]['task']=='old_game' else 1)
    for batch in data['schedule']:
        ids=batch['case_ids'];assert len(ids)==len(set(ids))==16
        assert all(rows[k]['group']=='parent_training' for k in ids)
        assert Counter(rows[k]['task'] for k in ids)=={'world':8,'old_game':8}
        assert all(rows[k]['layout'] in foundation.TRAIN_LAYOUTS for k in ids)
    probes=data['groups']['derivative_parent']
    assert Counter(r['probe_state'] for r in probes)=={s:16 for s in STATES}
    for state in STATES:
        rr=[r for r in probes if r['probe_state']==state]
        assert Counter((r['task'],r['d']) for r in rr)=={(t,d):4 for t in ('world','old_game') for d in (0,1)}
    return dict(passed=True,unique_rows=2808,parent_only=True,no_branch_or_mixed_queries=True,
        all5_held_structures=True,all_three_gradient_probe_groups_disjoint=True)

def teacher_ids(rows,full_ids,purpose):
    assert purpose in ('optimization','derivative')
    assert len(full_ids)==len(set(full_ids))==16
    rr=[rows[k] for k in full_ids]
    assert all(r['group']==('parent_training' if purpose=='optimization' else 'derivative_parent') for r in rr)
    assert Counter(r['task'] for r in rr)=={'world':8,'old_game':8}
    if purpose=='derivative':assert len({r['probe_state'] for r in rr})==1
    return True
