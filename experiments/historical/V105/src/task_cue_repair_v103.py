"""UNFROZEN CPU-only matched input-cue diagnostic; no model work on import."""
from collections import Counter
from itertools import product
import re
import independent_operator_foundation_v83 as base
import task_contrast_curriculum_v102 as curriculum

SEED = 103107
CONDITIONS = ('verbatim', 'repeat_early', 'repeat_late', 'neutral_late')
LAYOUTS = curriculum.LAYOUTS
NEUTRAL = 'Return the answer to the question. Answer with one word.'


def query(row):
    question = {'world':'What is the physical state of the box now:',
        'old_game':'What is the state of the box in the game now:',
        'new_game':'In the Citrine game, what is the state of the box now:'}[row['task']]
    return question+f' {("closed or open", "open or closed")[row["order"]]}? Answer with one word.'


def with_cue(row, condition):
    assert condition in CONDITIONS
    q=query(row);body=row['user']
    assert body.count(q)==1
    text={'verbatim':body,
        'repeat_early':'\n\n'+q+'\n\n'+body+'\n\n',
        'repeat_late':'\n\n'+body+'\n\n'+q+'\n\n',
        'neutral_late':'\n\n'+body+'\n\n'+NEUTRAL+'\n\n'}[condition]
    return dict(row,base_case_id=row['case_id'],case_id=row['case_id']+'__'+condition,
        base_user=body,condition=condition,user=text,prompt=base.chat(text))


def make_data():
    groups={}
    for layout in LAYOUTS:
        for condition in CONDITIONS:
            group=layout+'__'+condition;rows=[]
            for scene_i in range(4):
                scene=base.scene(SEED,scene_i,'v103_task_cue_fresh_held')
                for a,b,m,order in product(range(2),range(2),range(4),range(2)):
                    for r in curriculum.quartet(scene,a,b,m,order,layout):
                        rows.append(dict(with_cue(r,condition),group=group))
            groups[group]=rows
    groups['world_numerical']=[]
    for i in range(8):
        task=('world','old_game','new_game','world')[i%4]
        scene=base.scene(SEED,i,'v103_task_cue_disjoint_numerical')
        r=curriculum.row(scene,task,i%2,(i//2)%2,i%4,(i//4)%2,LAYOUTS[i%3],
            (i//4)%2 if task=='world' else None)
        groups['world_numerical'].append(dict(with_cue(r,CONDITIONS[i%4]),group='world_numerical'))
    result=dict(seed=SEED,groups=groups,conditions=list(CONDITIONS),layouts=list(LAYOUTS),
        no_training_or_neural_intervention=True,
        duplicate_prompts_across_paired_populations_retained_and_charged=True)
    validate(result)
    return result


def independent_truth(row):
    text=row['base_user']
    parsed_task=('world' if 'What is the physical state of the box now:' in text else
        'new_game' if 'In the Citrine game, what is the state of the box now:' in text else
        'old_game' if 'What is the state of the box in the game now:' in text else None)
    assert parsed_task==row['task']
    a=int('It was chilly.' in text);b=int('shirt was wet.' in text)
    assert 'It was mild.' in text or a
    assert 'shirt was dry.' in text or b
    assert (a,b)==(row['a'],row['b'])
    assert int('open or closed?' in text)==row['order']
    if row['task']=='world':
        assert ('shut the lid tightly' in text) != ('lifted the lid all the way up' in text)
        return int('lifted the lid all the way up' in text)
    color=re.search(r'found a (blue|green|red|white) card\.',text)
    assert color
    # Literal independently stated truth table: blue/white Closed; green/red Open.
    parity={'blue':0,'green':1,'red':1,'white':0}[color[1]]
    return parity if row['task']=='old_game' else parity ^ (a & b)


def validate(data):
    groups=data['groups'];expected={layout+'__'+condition:512 for layout in LAYOUTS for condition in CONDITIONS}
    expected['world_numerical']=8
    assert {k:len(v) for k,v in groups.items()}==expected
    rows=[r for rr in groups.values() for r in rr]
    assert len({r['case_id'] for r in rows})==len(rows)==6152
    assert len({r['scene_unit'] for r in groups['world_numerical']})==8
    held={r['scene_unit'] for g,rr in groups.items() if g!='world_numerical' for r in rr}
    assert len(held)==4 and held.isdisjoint(r['scene_unit'] for r in groups['world_numerical'])
    for row in rows:
        assert row['d']==independent_truth(row) and row['target']==('Closed','Open')[row['d']]
        plain=dict(row,user=row['base_user'],case_id=row['base_case_id'])
        assert with_cue(plain,row['condition'])['prompt']==row['prompt']
    for layout in LAYOUTS:
        reference=groups[layout+'__verbatim']
        for condition in CONDITIONS:
            rr=groups[layout+'__'+condition]
            fields=('base_case_id','scene_unit','task','a','b','m','order','physical_state','d','target','base_user')
            assert [tuple(r[k] for k in fields) for r in rr]==[tuple(r[k] for k in fields) for r in reference]
        assert Counter(r['task'] for r in reference)==dict(world=256,old_game=128,new_game=128)
    return dict(total_rows=len(rows),held_scene_units=4,disjoint_numerical=8,
        all_truths_and_targets_independently_parsed=True,paired_conditions=True)


def summarize(rows,scores):
    return {task:dict(n=len(rr),valid=sum(scores[r['case_id']]['valid'] for r in rr),
        eos=sum(scores[r['case_id']]['eos'] for r in rr),
        semantic_correct=sum(scores[r['case_id']]['semantic_correct'] is True for r in rr),
        complete_correct=sum(scores[r['case_id']]['complete_correct'] for r in rr))
        for task in ('world','old_game','new_game')
        for rr in [[r for r in rows if r['task']==task]]}
