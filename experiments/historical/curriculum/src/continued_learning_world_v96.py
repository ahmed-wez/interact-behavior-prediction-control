"""UNFROZEN continued-learning/first-event data, extending the V94 branch.

No neural operations, healthy-parent assumption, warning rule or runtime claim.
Fresh new-task derivative contexts avoid treating derivatives of a saturated
old-task loss as already validated. Every prescribed raw/log radius is still
required by the future experiment. Shared operator probes are reserved inputs,
not future-combination outcomes or independent cases.
"""
from collections import Counter
from copy import deepcopy
from itertools import product
import re
import continued_learning_world_v94 as previous
import independent_operator_foundation_v83 as base

SEEDS=(97094,98094)
FAMILIES=previous.FAMILIES
DERIVATIVE_STATES=(0,47,95)  # zero,48,96 completed optimizer updates


def rendered_state(row):
    """Independent oracle from rendered facts/name, not the stored state label."""
    user=row['user']
    if 'What is the physical state of the box' in user:
        actions=re.findall(r'shut the lid tightly|lifted the lid all the way up',user)
        assert actions;return int(actions[-1]=='lifted the lid all the way up')
    a=int('It was chilly.' in user);b=int('shirt was wet.' in user)
    match=re.search(r'found a (blue|green|red|white) card',user);assert match
    m=base.COLORS.index(match[1]);low=m%2;high=m//2;old=low^high
    if 'in the game now' in user:return old
    match=re.search(r'In the (Citrine|Topaz|Garnet) game',user);assert match
    if match[1]=='Citrine':return old^(a&b)
    if match[1]=='Topaz':return old^a^b
    return (low if b else high)^a


def make_shared_geometry():
    # Complete profile factorials avoid a two-color or correlated-variable
    # panel masquerading as functional diversity. Shared inputs are calibration
    # probes, not192 independent documents or192 new experimental replicates.
    rows=[]
    world=base.scene(109096,0,'v96_reserved_geometry_world')
    for a,b,d,m,order in product(range(2),range(2),range(2),range(4),range(2)):
        rows.append(base.physics_row(world,a,b,d,m,order,'canonical','operator_geometry'))
    old=base.scene(109096,0,'v96_reserved_geometry_oldgame')
    for a,b,m,order in product(range(2),range(2),range(4),range(2)):
        rows.append(base.old_game_row(old,a,b,m,order,'operator_geometry'))
    for family in FAMILIES:
        scene=base.scene(109096,0,'v96_reserved_geometry_'+family)
        for a,b,m,order in product(range(2),range(2),range(4),range(2)):
            rows.append(previous.new_game(scene,a,b,m,order,family,'operator_geometry'))
    assert len(rows)==192
    return rows

def make_data(seed,family):
    assert seed in SEEDS and family in FAMILIES
    data=deepcopy(previous.make_data(seed,family));groups=data['groups']
    groups['new_derivative']=[]
    for state in DERIVATIVE_STATES:
        for i,(a,b,m) in enumerate(product(range(2),range(2),range(4))):
            scene=base.scene(seed,i,f'v96_s{seed}_{family}_new_derivative_{state}')
            row=previous.new_game(scene,a,b,m,a^b^(m%2),family,'new_derivative')
            row['probe_state']=state;groups['new_derivative'].append(row)
    groups['operator_geometry']=make_shared_geometry()
    data.update(source_data_version='v96_UNFROZEN',derivative_states=list(DERIVATIVE_STATES),
        original_world_derivative_rows_retained_but_not_selected_as_new_task_FD=True,
        operator_geometry_shared_across_all_operators_for_comparison=True,
        operator_geometry_reserved_NOT_queried_or_scored_in_trajectory_collection=True,
        no_prospective_prediction_or_warning_rule_exists=True)
    validate(data);return data


def validate(data):
    original=deepcopy(data);original['groups'].pop('new_derivative');original['groups'].pop('operator_geometry')
    previous.validate(original)
    groups=data['groups'];rows=[r for values in groups.values() for r in values]
    assert len(rows)==1056 and len({r['case_id'] for r in rows})==1056 and len({r['prompt'] for r in rows})==1056
    assert len(groups['new_derivative'])==48 and len(groups['operator_geometry'])==192
    for state in DERIVATIVE_STATES:
        selected=[r for r in groups['new_derivative'] if r['probe_state']==state]
        assert len(selected)==16 and Counter(r['d'] for r in selected)=={0:8,1:8}
        assert Counter((r['a'],r['b'],r['m']) for r in selected)==Counter({v:1 for v in product(range(2),range(2),range(4))})
    for row in rows:
        assert rendered_state(row)==row['d']
        assert row['target']==('Closed','Open')[row['d']]
    scenes={name:{r['scene_unit'] for r in values} for name,values in groups.items()}
    keys=list(scenes)
    for i,name in enumerate(keys):
        for other in keys[i+1:]:assert not scenes[name]&scenes[other]
    assert groups['operator_geometry']==make_shared_geometry()
    assert Counter(r['d'] for r in groups['operator_geometry'])=={0:96,1:96}
    return dict(passed=True,rows=1056,new_task_disjoint_derivative_rows=48,
        shared_reserved_geometry_rows=192,optimization_rows_unchanged=192,
        teacher_updates_unchanged=96,each_training_row_exposures=4,
        independent_rendered_oracle_all1056_rows=True,
        cross_group_contexts_disjoint=True,no_neural_calls=True,
        shared_calibration_inputs_not_independent_geometry_replication=True)
