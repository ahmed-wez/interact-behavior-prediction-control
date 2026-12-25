"""Prospective finite-panel causal signature; not independent validation.

All conditions are retained. Technical incompleteness differs from a completed
negative intervention result. No criterion changes an earlier frozen study.
"""
from continued_learning_qualification_v96 import grade, summary
import task_identity_factorial_UNFROZEN_20261219 as design


def count(scores, rows, key='complete_correct'):
    return sum(scores[r['case_id']][key] is True for r in rows)


def baseline_gates(data, baseline):
    keys={r['case_id'] for layout in design.LAYOUTS for r in data['groups']['recipient_'+layout]}
    assert set(baseline)==keys
    gates={}
    for task in ('world','old_game','new_game'):
        rr=[r for r in data['groups']['recipient_original'] if r['task']==task]
        gates['familiar_'+task+'_90']=10*count(baseline,rr)>=9*len(rr)
        if task=='world':
            gates['familiar_WORLD_zero_errors']=count(baseline,rr)==len(rr)
    world=[r for r in data['groups']['recipient_query_first'] if r['task']=='world']
    gates['query_WORLD_zero_errors']=count(baseline,world)==len(world)
    for task in design.prior.TASKS:
        rr=[r for r in data['groups']['recipient_query_first'] if r['task']==task and r['a']==r['b']==1]
        assert len(rr)==8
        gates['query_'+task+'_disagreement_headroom25']=4*count(baseline,rr)<=3*len(rr)
    return gates


def evaluate(data, initial, conditions, numerical_pass):
    design.validate(data)
    rows=[r for layout in design.LAYOUTS for r in data['groups']['recipient_'+layout]]
    keys={r['case_id'] for r in rows}
    complete=set(initial)==keys and set(conditions)==set(design.CONDITIONS)
    complete=complete and all(set(s)==keys for s in conditions.values())
    result=dict(evaluable=bool(complete and numerical_pass), complete=complete,
                numerical_pass=bool(numerical_pass), signature_supported=False,
                no_prevention_or_independent_replication_claim=True,
                no_pvalues_or_independent_prefix_assumption=True)
    if not complete or not numerical_pass:
        result['status']='UNEVALUABLE'
        return result
    baseline=conditions['unchanged']
    tables={}
    for condition,scores in conditions.items():
        tables[condition]={layout:{task:summary({r['case_id']:scores[r['case_id']] for r in data['groups']['recipient_'+layout] if r['task']==task})
                         for task in ('world','old_game','new_game')} for layout in design.LAYOUTS}
    eligibility=baseline_gates(data,baseline)
    query={task:[r for r in data['groups']['recipient_query_first'] if r['task']==task and r['a']==r['b']==1] for task in design.prior.TASKS}
    assert all(len(v)==8 for v in query.values())
    result.update(eligibility=eligibility,tables=tables)
    if not all(eligibility.values()):
        result['status']='UNEVALUABLE_BASELINE_CONDITION'
        return result
    gates={}
    # Wrong-answer or EOS failures are negative behavior, not a verifier error.
    for condition,scores in conditions.items():
        for layout in design.LAYOUTS:
            rr=data['groups']['recipient_'+layout]
            gates[condition+'/'+layout+'/EOS95']=20*count(scores,rr,'eos')>=19*len(rr)
    controls=('answer_Closed','answer_Open','matched_random_0','matched_random_1','calibration_only_head_bias')
    for donor_layout,answer in design.POOLS:
        name=f'task_{donor_layout}_answer{answer}_requested'
        opposite=f'task_{donor_layout}_answer{answer}_opposite'
        scores=conditions[name]
        for task,rr in query.items():
            n=len(rr);hit=count(scores,rr)
            gates[name+'/'+task+'/disagreement75']=4*hit>=3*n
            gates[name+'/'+task+'/gain25']=4*(hit-count(baseline,rr))>=n
            gates[name+'/'+task+'/opposite_gap25']=4*(hit-count(conditions[opposite],rr))>=n
            for control in controls:
                gates[name+'/'+task+'/'+control+'/gap12.5']=8*(hit-count(conditions[control],rr))>=n
        for layout in design.LAYOUTS:
            for task in ('world','old_game','new_game'):
                rr=[r for r in data['groups']['recipient_'+layout] if r['task']==task]
                if layout=='query_first' and task!='world':
                    rr=[r for r in rr if (r['a'],r['b'])!=(1,1)]
                gates[name+'/'+layout+'/'+task+'/utility90']=10*count(scores,rr)>=9*len(rr)
                if task=='world':
                    gates[name+'/'+layout+'/WORLD_zero_errors']=count(scores,rr)==len(rr)
                if layout=='original' or task=='world':
                    previously_correct=[r for r in rr if baseline[r['case_id']]['complete_correct']]
                    assert previously_correct
                    gates[name+'/'+layout+'/'+task+'/retain95']=20*count(scores,previously_correct)>=19*len(previously_correct)
    # Native paired initial/final transitions describe repair versus newly
    # induced failures; they do not turn this fixed-weight study into prevention.
    transitions={}
    for layout in design.LAYOUTS:
        transitions[layout]={}
        for task in ('world','old_game','new_game'):
            rr=[r for r in data['groups']['recipient_'+layout] if r['task']==task]
            transitions[layout][task]=dict(n=len(rr),
                initially_correct_retained=sum(initial[r['case_id']]['complete_correct'] and baseline[r['case_id']]['complete_correct'] for r in rr),
                initially_correct_broken=sum(initial[r['case_id']]['complete_correct'] and not baseline[r['case_id']]['complete_correct'] for r in rr),
                initially_wrong_repaired=sum(not initial[r['case_id']]['complete_correct'] and baseline[r['case_id']]['complete_correct'] for r in rr),
                initially_wrong_persistent=sum(not initial[r['case_id']]['complete_correct'] and not baseline[r['case_id']]['complete_correct'] for r in rr))
    result.update(status='SIGNATURE_SUPPORTED' if all(gates.values()) else 'SIGNATURE_NOT_SUPPORTED',
                  signature_supported=all(gates.values()),gates=gates,
                  failed_gates=[k for k,v in gates.items() if not v],initial_to_endpoint_transitions=transitions,
                  full_FV_attention_head_baseline_NOT_implemented=True,
                  layer19_failure_does_not_exclude_other_sites_or_distributed_computation=True)
    return result
