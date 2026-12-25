"""Unfrozen CPU-only common inputs for a cross-training forecast study."""
from itertools import product
from collections import Counter
import independent_operator_foundation_v83 as base
import task_contrast_curriculum_v102 as curriculum
import task_cue_repair_v103 as cue

SEED=105107
PAIRS=((0,3),(1,4),(2,5),(0,6),(3,0),(4,1),(5,2),(6,0))
# Fixed balanced directions. A pair is evaluated in exactly ONE cohort; this
# permits a prospective lock before its first real mixed-state evaluation.
# Cohorts preserve the entire original 8-pair/64-input/five-method study.
COHORTS={1:((0,3),(3,0)),2:((1,4),(4,1)),3:((2,5),(5,2)),4:((0,6),(6,0))}


def make_data():
    held=[]
    for s in range(2):
        scene=base.scene(SEED,s,'v105_axis_fresh_confirmation')
        for a,b,order in product(range(2),range(2),range(2)):
            m=(2*a+b+2*s)%4
            held.extend(dict(r,group='confirmation') for r in
                        curriculum.quartet(scene,a,b,m,order,'original'))
    geometry=[]
    for g in range(8):
        scene=base.scene(SEED,g,'v105_axis_disjoint_geometry')
        a,b,m=g%2,(g//2)%2,2*(g//4)+g%2
        for order in range(2):
            for task in ('world','old_game','new_game'):
                row=curriculum.row(scene,task,a,b,m,order,'original',g%2 if task=='world' else None)
                geometry.append(dict(row,group='operator_geometry'))
    numerical=[]
    for g in range(8):
        scene=base.scene(SEED,g,'v105_axis_disjoint_numerical')
        task=('world','old_game','new_game','world')[g%4]
        row=curriculum.row(scene,task,g%2,(g//2)%2,g%4,(g//4)%2,'original',g%2 if task=='world' else None)
        numerical.append(dict(row,group='world_numerical'))
    data=dict(seed=SEED,forecast_pairs=[list(p) for p in PAIRS],
        groups=dict(confirmation=held,operator_geometry=geometry,world_numerical=numerical))
    validate(data)
    return data


def validate(data):
    assert data['seed']==SEED and data['forecast_pairs']==[list(p) for p in PAIRS]
    assert {g:len(rr) for g,rr in data['groups'].items()}==dict(confirmation=64,operator_geometry=48,world_numerical=8)
    rr=[r for group in data['groups'].values() for r in group]
    assert len({r['case_id'] for r in rr})==len({r['prompt'] for r in rr})==120
    scenes={g:{r['scene_unit'] for r in rows} for g,rows in data['groups'].items()}
    assert [len(scenes[g]) for g in data['groups']]==[2,8,8]
    assert sum(map(len,scenes.values()))==len(set.union(*scenes.values()))
    for r in rr:
        assert r['layout']=='original' and r['prompt']==base.chat(r['user'])
        assert cue.independent_truth(dict(r,base_user=r['user']))==r['d']
        assert r['target']==('Closed','Open')[r['d']]
    held=data['groups']['confirmation']
    assert Counter(r['task'] for r in held)==dict(world=32,old_game=16,new_game=16)
    assert Counter((r['task'],r['d']) for r in held)=={
        ('world',0):16,('world',1):16,('old_game',0):8,('old_game',1):8,('new_game',0):8,('new_game',1):8}
    assert Counter(r['order'] for r in held)=={0:32,1:32}
    assert all((i<3 and j>=3) or (i>=3 and j<3) for i,j in PAIRS)
    assert {i for i,j in PAIRS}=={j for i,j in PAIRS}==set(range(7))
    return dict(passed=True,total_unique_rows=120,confirmation_rows=64,
        disjoint_geometry_rows=48,disjoint_numerical_rows=8,
        scene_units=2,eight_fixed_cross_seed_pairs=True,
        not_unfamiliar_structures_or_independent_models=True)
