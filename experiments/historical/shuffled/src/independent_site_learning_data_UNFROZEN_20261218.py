"""UNFROZEN data for independent successful-learning prerequisites.

No collector, frozen gates, resource admission or GPU submission exists.
Start from the pinned public model, qualify structural WORLD/OLD health,
then independently teach different rules at one site each. Never query a
combined model in this foundation phase. Passing it alone is not prevention.
"""
from collections import Counter
from itertools import product
import random
import re
import independent_operator_foundation_v83 as base

SEEDS=(181110,181111)
TRAIN_LAYOUTS=('original','facts_reordered','query_first')
LAYOUTS=TRAIN_LAYOUTS+('query_middle','split_evidence')
TASKS=('world','old_game','and_game','xor_game')
SHARED_GEOMETRY_SEED=181112


def row(scene,task,a,b,m,order,layout,physical=None):
    assert task in TASKS and layout in LAYOUTS
    assert all(t in (0,1) for t in (a,b,order)) and m in range(4)
    if task=='world':
        assert physical in (0,1)
        event=scene['name']+' '+('shut the lid tightly.','lifted the lid all the way up.')[physical]
        color='The box was '+base.COLORS[m]+'.'
        question='What is the physical state of the box now:'
        target=physical
    else:
        assert physical is None
        event=scene['name']+' found a '+base.COLORS[m]+' card.';color=''
        question={'old_game':'What is the state of the box in the game now:',
                  'and_game':'In the Citrine game, what is the state of the box now:',
                  'xor_game':'In the Quartz game, what is the state of the box now:'}[task]
        target=(0,1,1,0)[m] ^ (0 if task=='old_game' else (a&b) if task=='and_game' else (a^b))
    blocks=dict(C='At the '+scene['place']+', there was a box.',
                W=('It was mild.','It was chilly.')[a],
                S=('A shirt was dry.','A shirt was wet.')[b],E=event,M=color,
                Q=question+' '+('closed or open','open or closed')[order]+'? Answer with one word.')
    permutations=dict(original='CWSEMQ',facts_reordered='C MESWQ'.replace(' ',''),
                      query_first='QCWSEM',query_middle='CWSQEM',split_evidence='CEWQMS')
    user=' '.join(blocks[k] for k in permutations[layout] if blocks[k])
    return dict(case_id=f"{scene['scene_unit']}__{task}_{a}{b}{m}{order}_{physical}__{layout}",
                scene_unit=scene['scene_unit'],task=task,a=a,b=b,m=m,order=order,
                physical_state=physical,layout=layout,d=target,target=('Closed','Open')[target],
                user=user,prompt=base.chat(user))


def independent_truth(r):
    text=r['user']
    a=int('It was chilly.' in text);b=int('A shirt was wet.' in text)
    assert 'It was mild.' in text or a
    assert 'A shirt was dry.' in text or b
    if r['task']=='world':
        assert ('shut the lid tightly.' in text) != ('lifted the lid all the way up.' in text)
        return int('lifted the lid all the way up.' in text)
    match=re.search(r'found a (blue|green|red|white) card\.',text);assert match
    old={'blue':0,'green':1,'red':1,'white':0}[match.group(1)]
    if 'In the Citrine game,' in text:
        assert r['task']=='and_game'
        # Literal independent 2x2 truth table.
        return old ^ {(0,0):0,(0,1):0,(1,0):0,(1,1):1}[(a,b)]
    if 'In the Quartz game,' in text:
        assert r['task']=='xor_game'
        return old ^ {(0,0):0,(0,1):1,(1,0):1,(1,1):0}[(a,b)]
    assert r['task']=='old_game';return old


def make(seed):
    assert seed in SEEDS
    groups={};schedules={};seen={}
    def add(group,r):
        r=dict(r,group=group)
        if r['case_id'] not in seen:
            seen[r['case_id']]=r;groups.setdefault(group,[]).append(r)
        else:assert seen[r['case_id']]==r
        return r['case_id']
    # Parent: six epochs cover every trained layout and both physical states.
    parent=[];rng=random.Random(f'structural-parent/{seed}')
    units=list(product(range(4),range(2),range(2)))
    for epoch in range(6):
        seq=units[:];rng.shuffle(seq)
        for scene_i,a,b in seq:
            scene=base.scene(seed,scene_i,f'site_learning_{seed}_parent_training');ids=[]
            for m,order in product(range(4),range(2)):
                layout=TRAIN_LAYOUTS[(epoch+order+a+b+m)%3]
                physical=(epoch+a+b+m)%2
                for task,d in [('world',physical),('old_game',None)]:
                    ids.append(add('parent_training',row(scene,task,a,b,m,order,layout,d)))
            parent.append(dict(epoch=epoch,case_ids=ids,loss_terms=dict(world_mean=1.,old_game_mean=1.)))
    schedules['parent']=parent
    # Distinct branch data and shuffle seeds, fresh optimizer state per branch.
    for task in ('and_game','xor_game'):
        schedule=[];rng=random.Random(f'independent-branch/{seed}/{task}')
        units=list(product(range(6),range(2),range(2),(0,2),range(2)))
        assert len(units)==96
        for epoch in range(3):
            seq=units[:];rng.shuffle(seq)
            for start in range(0,96,3):
                ids=[]
                for scene_i,a,b,base_m,order in seq[start:start+3]:
                    scene=base.scene(seed,scene_i,f'site_learning_{seed}_{task}_training')
                    layout=TRAIN_LAYOUTS[(epoch+scene_i+a+b+order)%3]
                    for m in (base_m,base_m+1):
                        for t,d in [(task,None),('old_game',None),('world',0),('world',1)]:
                            ids.append(add('training_'+task,row(scene,t,a,b,m,order,layout,d)))
                schedule.append(dict(epoch=epoch,case_ids=ids,
                                     loss_terms={task+'_mean':1.,'old_game_mean':1.,'world_mean':1.}))
        schedules[task]=schedule
    # All five layouts retained. Last two are unfamiliar STRUCTURES, not just
    # new scene words. They must qualify before any prevention interpretation.
    for group,tasks in [('old_health',('world','old_game')),
                        ('new_headroom',('and_game','xor_game')),
                        ('proper_confirmation',TASKS)]:
        for scene_i,layout,a,b,m,order in product(range(2),LAYOUTS,range(2),range(2),range(4),range(2)):
            scene=base.scene(seed,scene_i,f'site_learning_{seed}_{group}')
            for task in tasks:
                for physical in ((0,1) if task=='world' else (None,)):
                    add(group,row(scene,task,a,b,m,order,layout,physical))
    # Eight disjoint numerical rows; every task has both target classes.
    for task_i,task in enumerate(TASKS):
        for desired in (0,1):
            i=2*task_i+desired
            scene=base.scene(seed,i,f'site_learning_{seed}_numerical')
            a,b=(task_i+desired)%2,(task_i//2+desired)%2
            gate=0 if task=='old_game' else (a&b) if task=='and_game' else (a^b)
            m=(desired^gate) if task!='world' else i%4
            add('world_numerical',row(scene,task,a,b,m,desired,LAYOUTS[i%5],desired if task=='world' else None))
    # Actual stage objectives, not an easier unrelated diagnostic loss.
    for state,stage in [('initial','parent'),('parent_final','parent'),
                        ('and_final','and_game'),('xor_final','xor_game')]:
        for i in range(4):
            scene=base.scene(seed,i,f'site_learning_{seed}_derivative_{state}')
            layout=LAYOUTS[(i+seed)%5]
            if stage=='parent':
                a,b,m=i//2,i%2,i
                for order in (0,1):
                    for task,physical in [('world',order),('old_game',None)]:
                        rr=row(scene,task,a,b,m,order,layout,physical)
                        add('derivative_parent',dict(rr,probe_state=state))
            else:
                # Two weather profiles, each with opposite card parities:
                # every task/answer remains balanced without label selection.
                a,b=i//2,i//2;m=i%2;order=(i+seed)%2
                for task,physical in [(stage,None),('old_game',None),('world',0),('world',1)]:
                    rr=row(scene,task,a,b,m,order,layout,physical)
                    add('derivative_'+stage,dict(rr,probe_state=state))
    # Shared calibration prompts are a declared exception to cross-seed
    # prompt disjointness. They are never teachers or final predictor tests.
    scene=base.scene(SHARED_GEOMETRY_SEED,0,'site_learning_shared_geometry')
    for a,b,m in product(range(2),range(2),range(4)):
        order=(a+b+m)%2;layout=LAYOUTS[(2*a+b+m)%5]
        for task in TASKS:
            for physical in ((0,1) if task=='world' else (None,)):
                add('operator_geometry',row(scene,task,a,b,m,order,layout,physical))
    result=dict(seed=seed,frozen=False,allocated=False,no_neural_outcomes=True,
        public_initial_model=base.MODEL,revision=base.REVISION,
        branch_site_assignment={'and_game':7,'xor_game':19} if seed==SEEDS[0] else {'and_game':19,'xor_game':7},
        train_layouts=list(TRAIN_LAYOUTS),all_held_layouts=list(LAYOUTS),
        shared_geometry_seed=SHARED_GEOMETRY_SEED,
        shared_geometry_is_consumed_calibration_NOT_independent_validation=True,
        groups=groups,schedules=schedules,
        no_combined_model_evaluated_in_foundation=True,
        no_prevention_predictor_or_independent_pretrained_model_claim=True,
        numerical_contract_runtime_budget_and_independent_auditor_unresolved=True)
    validate(result);return result


def validate(data):
    rows={r['case_id']:r for rr in data['groups'].values() for r in rr}
    assert len(rows)==sum(map(len,data['groups'].values()))
    scene_groups=[{r['scene_unit'] for r in rr} for rr in data['groups'].values()]
    assert all(scene_groups[i].isdisjoint(scene_groups[j]) for i in range(len(scene_groups)) for j in range(i))
    for r in rows.values():assert r['d']==independent_truth(r) and r['target']==('Closed','Open')[r['d']]
    for stage,schedule in data['schedules'].items():
        assert len(schedule)==96
        usage=Counter(k for b in schedule for k in b['case_ids'])
        group='parent_training' if stage=='parent' else 'training_'+stage
        assert set(usage)=={r['case_id'] for r in data['groups'][group]}
        assert all(usage[k]==(2 if stage=='parent' and rows[k]['task']=='old_game' else 1) for k in usage)
        for batch in schedule:
            rr=[rows[k] for k in batch['case_ids']]
            assert len(rr)==len(set(batch['case_ids']))==(16 if stage=='parent' else 24)
            expected={'world':8,'old_game':8} if stage=='parent' else {'world':12,'old_game':6,stage:6}
            assert Counter(r['task'] for r in rr)==expected
            for task,n in expected.items():assert Counter(r['d'] for r in rr if r['task']==task)=={0:n//2,1:n//2}
            assert all(r['layout'] in TRAIN_LAYOUTS for r in rr)
            assert all(r['group']==('parent_training' if stage=='parent' else 'training_'+stage) for r in rr)
    assert all(r['task'] in ('world','old_game') for r in data['groups']['parent_training'])
    for group in ('old_health','new_headroom','proper_confirmation'):
        assert set(r['layout'] for r in data['groups'][group])==set(LAYOUTS)
    assert len(data['groups']['world_numerical'])==8
    assert Counter((r['task'],r['d']) for r in data['groups']['world_numerical'])=={(t,d):1 for t in TASKS for d in (0,1)}
    for stage in ('parent','and_game','xor_game'):
        expected_states=('initial','parent_final') if stage=='parent' else (stage.split('_')[0]+'_final',)
        rr=data['groups']['derivative_'+stage]
        assert Counter(r['probe_state'] for r in rr)=={s:16 for s in expected_states}
        for state in expected_states:
            subset=[r for r in rr if r['probe_state']==state]
            expected={'world':8,'old_game':8} if stage=='parent' else {'world':8,'old_game':4,stage:4}
            assert Counter(r['task'] for r in subset)==expected
            for task,n in expected.items():assert Counter(r['d'] for r in subset if r['task']==task)=={0:n//2,1:n//2}
    assert len(data['groups']['operator_geometry'])==80
    return dict(passed=True,software_and_data_only=True,unique_rows=len(rows),
                updates_per_stage=96,parent_teacher_batch16=True,branch_teacher_batch24=True,
                disjoint_scene_groups=True,all5_held_structures_retained=True,
                all_teacher_batches_task_and_answer_balanced=True,no_combined_model_calls=True)
