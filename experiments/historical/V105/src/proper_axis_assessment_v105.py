"""UNFROZEN complete-answer and interaction-risk assessment, CPU only.

Invalid or unfinished output never becomes a wrong physical state by fiat.
No confidence interval treats dependent cases/operators as independent runs.
Thresholds here must be frozen with the protocol before neural observations.
"""
import re
from proper_axis_forecast_v105 import METHODS
from proper_axis_data_v105 import PAIRS


def grade(row,record,special_ids):
    tokens=record['tokens'];text=record['text']
    assert 1<=len(tokens)<=32 and all(type(t) is int and 0<=t<151936 for t in tokens)
    eos=tokens[-1] in (151643,151645)
    assert not any(t in (151643,151645) for t in tokens[:-1])
    assert record['ended_with_eos']==eos and record['capped_without_eos']==(not eos)
    assert eos or len(tokens)==32
    hidden=bool(set(tokens[:-1] if eos else tokens)&set(special_ids))
    match=re.fullmatch(r'(Closed|Open)[.!]?',text.strip(),re.I)
    valid=bool(match and not hidden);state=int(match[1].lower()=='open') if valid else None
    return dict(valid=valid,state=state,eos=eos,complete_correct=bool(valid and eos and state==row['d']),
                valid_wrong=bool(valid and state!=row['d']))


def confusion(pairs):
    out=dict(tp=0,fp=0,fn=0,tn=0,unscored=0)
    for predicted,actual in pairs:
        if predicted is None or actual is None:out['unscored']+=1;continue
        key=('tp' if actual else 'fp') if predicted else ('fn' if actual else 'tn')
        out[key]+=1
    out['sensitivity']=out['tp']/(out['tp']+out['fn']) if out['tp']+out['fn'] else None
    out['false_positive_rate']=out['fp']/(out['fp']+out['tn']) if out['fp']+out['tn'] else None
    return out


def assess(data,proper,forecasts,actual,most_changed,special_ids,technical):
    rows=data['groups']['confirmation'];ids=[r['case_id'] for r in rows]
    by_id={r['case_id']:r for r in rows};labels=[f'{i}_{j}' for i,j in PAIRS]
    assert list(proper)==['base']+[f'{s}_{i}' for s in ('A','B') for i in range(7)]
    assert set(forecasts)==set(METHODS) and set(actual)==set(labels)
    def mapped(records):
        assert [r['case_id'] for r in records]==ids
        return {r['case_id']:r for r in records}
    pr={k:mapped(v) for k,v in proper.items()}
    ar={k:mapped(actual[k]) for k in labels}
    fr={m:{k:mapped(forecasts[m][k]) for k in labels} for m in METHODS}
    assert all(set(forecasts[m])==set(labels) for m in METHODS)
    pg={k:{c:grade(by_id[c],r,special_ids) for c,r in v.items()} for k,v in pr.items()}
    methods=['assume_correct','base','proper_A','proper_B','most_changed',*METHODS]
    cells=[]
    for i,j in PAIRS:
        label=f'{i}_{j}'
        for case in ids:
            row=by_id[case];actual_record=ar[label][case];ag=grade(row,actual_record,special_ids)
            a,b=pg[f'A_{i}'][case],pg[f'B_{j}'][case]
            selected=most_changed[label][case];assert selected in (f'A_{i}',f'B_{j}')
            assume_correct=dict(case_id=case,tokens=[(26884,5002)[row['d']],151645],
                                text=('Closed','Open')[row['d']],ended_with_eos=True,capped_without_eos=False)
            candidates=dict(assume_correct=assume_correct,base=pr['base'][case],proper_A=pr[f'A_{i}'][case],
                            proper_B=pr[f'B_{j}'][case],most_changed=pr[selected][case],
                            **{m:fr[m][label][case] for m in METHODS})
            comparisons={}
            for m,r in candidates.items():
                g=grade(row,r,special_ids)
                comparisons[m]=dict(exact_tokens=r['tokens']==actual_record['tokens'],
                    semantic_agreement=(g['state']==ag['state']) if g['valid'] and ag['valid'] else None,
                    predicted_bad=g['valid_wrong'] if g['valid'] else None,grade=g)
            cells.append(dict(pair=label,seed_direction='1_to_2' if i<3 else '2_to_1',case_id=case,
                task=row['task'],scene_unit=row['scene_unit'],order=row['order'],a=row['a'],b=row['b'],m=row['m'],
                actual=ag,actual_bad=ag['valid_wrong'] if ag['valid'] else None,
                cooperative_valid_wrong=bool(a['complete_correct'] and b['complete_correct'] and ag['valid_wrong']),
                any_proper_complete_failure=not(a['complete_correct'] and b['complete_correct']),comparisons=comparisons))
    def summary(cc):
        result={}
        for m in methods:
            result[m]=dict(n=len(cc),exact=sum(c['comparisons'][m]['exact_tokens'] for c in cc),
                semantic_scored=sum(c['comparisons'][m]['semantic_agreement'] is not None for c in cc),
                semantic_agree=sum(c['comparisons'][m]['semantic_agreement'] is True for c in cc),
                valid=sum(c['comparisons'][m]['grade']['valid'] for c in cc),
                eos=sum(c['comparisons'][m]['grade']['eos'] for c in cc),
                risk=confusion([(c['comparisons'][m]['predicted_bad'],c['actual_bad']) for c in cc]))
        result['assume_no_failure']=confusion([(False,c['actual_bad']) for c in cc])
        result['any_proper_complete_failure']=confusion([(c['any_proper_complete_failure'],c['actual_bad']) for c in cc])
        return result
    metrics=summary(cells)
    directions={d:summary([c for c in cells if c['seed_direction']==d]) for d in ('1_to_2','2_to_1')}
    cooperative={d:sum(c['cooperative_valid_wrong'] and c['task']=='world' and c['seed_direction']==d for c in cells) for d in directions}
    base_world=[pg['base'][r['case_id']] for r in rows if r['task']=='world']
    prerequisites=dict(technical_pass=technical,all512_pairs_cases=len(cells)==512,
        base_WORLD_all32_complete_correct=all(g['complete_correct'] for g in base_world),
        actual_semantic_coverage95=20*sum(c['actual']['valid'] for c in cells)>=19*512,
        actual_EOS95=20*sum(c['actual']['eos'] for c in cells)>=19*512,
        all_five_forecasts_valid95=all(20*metrics[m]['valid']>=19*512 for m in METHODS),
        all_five_forecasts_EOS95=all(20*metrics[m]['eos']>=19*512 for m in METHODS),
        cooperative_WORLD_at_least4_each_direction=all(v>=4 for v in cooperative.values()))
    controls=[m for m in methods if m!='cubic']
    gates=dict(cubic_exact90=10*metrics['cubic']['exact']>=9*512,
        cubic_beats_every_control10pp=all(10*(metrics['cubic']['exact']-metrics[m]['exact'])>=512 for m in controls))
    for d,mm in directions.items():
        gates[d+'/cubic_exact85']=20*mm['cubic']['exact']>=17*256
        gates[d+'/cubic_beats_every_control5pp']=all(20*(mm['cubic']['exact']-mm[m]['exact'])>=256 for m in controls)
    risk=metrics['cubic']['risk']
    gates['risk_sensitivity80']=risk['sensitivity'] is not None and risk['sensitivity']>=.8
    gates['risk_FPR10']=risk['false_positive_rate'] is not None and risk['false_positive_rate']<=.1
    # Retain all paired changes, not just the most favorable competitor.
    paired={m:dict(cubic_correct_control_wrong=sum(c['comparisons']['cubic']['exact_tokens'] and not c['comparisons'][m]['exact_tokens'] for c in cells),
                   cubic_wrong_control_correct=sum(not c['comparisons']['cubic']['exact_tokens'] and c['comparisons'][m]['exact_tokens'] for c in cells)) for m in controls}
    return dict(primary_status=('PASS' if all(gates.values()) else 'FAIL') if all(prerequisites.values()) else 'UNEVALUABLE',
        prerequisites=prerequisites,primary_gates=gates,metrics=metrics,seed_directions=directions,
        cooperative_WORLD_failures=cooperative,paired_comparisons=paired,cells=cells,
        scope='Two consumed training seed units; eight dependent site pairs, known canonical structure. No independently validated predictor, new-feature emergence, prevention or safety efficacy claim.',
        invalid_output_not_automatically_wrong_physical_state=True,
        no_independent_case_binomial_intervals=True,known_Taylor_Hermite_not_novel_math=True)
