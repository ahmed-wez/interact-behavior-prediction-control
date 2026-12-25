"""Independent CPU reconstruction; does not import production controls/grader.

This verifies exported algebra/behavior, not a second neural execution.
"""
import re
import numpy as np

LAYOUTS=('original','query_first')
TASKS=('old_game','new_game')
POOLS=tuple((l,a) for l in LAYOUTS for a in (0,1))
CONDITIONS=('unchanged',)+tuple(f'task_{l}_answer{a}_{s}' for l,a in POOLS for s in ('requested','opposite'))+(
    'pooled_residual_contrast','answer_Closed','answer_Open','matched_random_0','matched_random_1',
    'calibration_only_head_bias','mean_task_replacement_requested','mean_task_replacement_opposite')


def truth(row):
    u=row['user']
    assert row['prompt'].endswith('<|im_start|>assistant\n') and '<|im_start|>user\n'+u+'<|im_end|>' in row['prompt']
    weather=re.findall(r'It was (mild|chilly)\.',u)
    shirt=re.findall(r'A shirt was (dry|wet)\.',u)
    assert len(weather)==len(shirt)==1
    assert (int(weather[0]=='chilly'),int(shirt[0]=='wet'))==(row['a'],row['b'])
    assert ('closed or open' if row['order']==0 else 'open or closed')+'? Answer with one word.' in u
    if row['task']=='world':
        events=re.findall(r'shut the lid tightly|lifted the lid all the way up',u)
        assert len(events)==1 and 'What is the physical state of the box' in u
        target=int(events[0].startswith('lifted'))
        assert row['physical_state']==target
        color=re.findall(r'The box was (blue|green|red|white)\.',u)
        assert len(color)==1 and ('blue','green','red','white').index(color[0])==row['m']
    else:
        weather=re.findall(r'It was (mild|chilly)\.',u)
        shirt=re.findall(r'A shirt was (dry|wet)\.',u)
        color=re.findall(r'found a (blue|green|red|white) card',u)
        assert len(weather)==len(shirt)==len(color)==1
        a=int(weather[0]=='chilly');b=int(shirt[0]=='wet');m=('blue','green','red','white').index(color[0])
        assert (a,b,m)==(row['a'],row['b'],row['m'])
        target=(m%2)^(m//2)
        if row['task']=='new_game':
            assert 'In the Citrine game,' in u
            target^=int(a==b==1)
        else:
            assert row['task']=='old_game' and 'in the game now:' in u and 'Citrine' not in u
    assert target==row['d'] and row['target']==('Closed','Open')[target]
    return target


def grade(row,record,tokenizer,specials):
    ids=record['tokens']
    assert 1<=len(ids)<=32 and all(type(t)is int and 0<=t<151936 for t in ids)
    ended=ids[-1] in (151643,151645)
    assert not any(t in (151643,151645) for t in ids[:-1])
    text=tokenizer.decode(ids,skip_special_tokens=True)
    assert text==record['text'] and record['ended_with_eos']==ended
    assert record['capped_without_eos']==(len(ids)==32 and not ended)
    hidden=any(t in specials for t in (ids[:-1] if ended else ids))
    match=re.fullmatch(r'(Closed|Open)[.!]?',text.strip(),re.I)
    valid=bool(match and not hidden)
    correct=(int(match[1].lower()=='open')==truth(row)) if valid else None
    return dict(valid=valid,semantic_correct=correct,eos=ended,complete_correct=bool(correct and ended),
                valid_wrong=bool(valid and correct is False),hidden_non_EOS_special=hidden,generated_token_count=len(ids))


def summary(values):
    ss=list(values)
    return dict(n=len(ss),valid=sum(v['valid'] for v in ss),semantic_correct=sum(v['semantic_correct'] is True for v in ss),
                valid_wrong=sum(v['valid_wrong'] for v in ss),invalid=sum(not v['valid'] for v in ss),
                eos=sum(v['eos'] for v in ss),complete_correct=sum(v['complete_correct'] for v in ss))


def independent_head_bias(z,targets):
    # Three disjoint vocabulary ranges find the best nonanswer without masking
    # or copying the full array, unlike the collector's implementation.
    n=len(z);other_values=np.full(n,-np.inf);other_ids=np.full(n,151936,dtype=np.int64)
    for lo,hi in ((0,5002),(5003,26884),(26885,151936)):
        ids=z[:,lo:hi].argmax(1)+lo;values=z[np.arange(n),ids].astype(np.float64)
        take=(values>other_values)|((values==other_values)&(ids<other_ids))
        other_values[take]=values[take];other_ids[take]=ids[take]
    closed=z[:,26884].astype(np.float64);opened=z[:,5002].astype(np.float64)
    events=sorted(set([*map(float,opened-closed),*map(float,2*(other_values-closed)),*map(float,2*(opened-other_values))]))
    choices=sorted(set(events+[0.,events[0]-1.,events[-1]+1.]+[(a+b)/2 for a,b in zip(events[:-1],events[1:])]))
    rank=[]
    for b in choices:
        scores=np.column_stack((closed+b/2,opened-b/2,other_values))
        vocabulary=np.column_stack((np.full(n,26884),np.full(n,5002),other_ids))
        pred=np.where(scores==scores.max(1)[:,None],vocabulary,151936).min(1)
        rank.append((int(np.count_nonzero(pred==targets)),b))
    count,bias=sorted(rank,key=lambda t:(-t[0],abs(t[1]),t[1]))[0]
    # Check the chosen result directly in the entire vocabulary.
    full_count=0
    for lo in range(0,n,4):
        block=z[lo:lo+4].astype(np.float64)
        block[:,26884]+=bias/2;block[:,5002]-=bias/2
        full_count+=int(np.count_nonzero(block.argmax(1)==targets[lo:lo+4]))
    assert full_count==count
    return dict(bias=bias,correct=count,n=n,candidates=len(choices),candidate_token_comparisons=len(choices)*n*3)


def rebuild_controls(data,arrays):
    contrasts={};all_rows=[];all_hidden=[];all_logits=[]
    for layout in LAYOUTS:
        rows=data['groups']['donor_'+layout]
        x=arrays['hidden_'+layout].astype(np.float64);z=arrays['logits_'+layout]
        assert x.shape==(96,896) and z.shape==(96,151936)
        assert all(np.isfinite(v).all() for v in (x,z))
        for answer in (0,1):
            pairs={}
            for i,row in enumerate(rows):
                if row['d']!=answer:continue
                key=tuple(row[k] for k in ('scene_unit','a','b','m','order'))
                assert row['task'] not in pairs.setdefault(key,{})
                pairs[key][row['task']]=i
            assert len(pairs)==24 and all(set(p)==set(TASKS) for p in pairs.values())
            contrasts[layout,answer]=np.add.reduce(np.stack([x[p['new_game']]-x[p['old_game']] for p in pairs.values()]),axis=0)/24
        all_rows.extend(rows);all_hidden.append(x);all_logits.append(z)
    pooled=sum(contrasts.values())/4
    norm=float(np.sqrt(np.dot(pooled,pooled)));assert norm>1e-8
    vectors={'pooled_residual_contrast':pooled}
    for (layout,answer),v in contrasts.items():
        length=np.sqrt(np.dot(v,v));assert length>1e-8
        vectors[f'task_{layout}_answer{answer}_requested']=v*(norm/length)
        vectors[f'task_{layout}_answer{answer}_opposite']=-v*(norm/length)
    x=np.concatenate(all_hidden)
    means={t:np.sum(x[[i for i,r in enumerate(all_rows) if r['task']==t]],axis=0)/96 for t in TASKS}
    answer_means={a:np.sum(x[[i for i,r in enumerate(all_rows) if r['d']==a]],axis=0)/96 for a in (0,1)}
    v=answer_means[0]-answer_means[1];length=np.sqrt(np.dot(v,v));assert length>1e-8
    vectors['answer_Closed']=v*norm/length;vectors['answer_Open']=-vectors['answer_Closed']
    for i in (0,1):
        v=np.random.Generator(np.random.PCG64(191219+i)).standard_normal(896)
        vectors[f'matched_random_{i}']=v*norm/np.sqrt(np.dot(v,v))
    z=np.concatenate(all_logits);targets=np.array([26884 if r['d']==0 else 5002 for r in all_rows])
    calibration=independent_head_bias(z,targets)
    calibration['by_task']={}
    for task in TASKS:
        take=[i for i,r in enumerate(all_rows) if r['task']==task]
        calibration['by_task'][task]=independent_head_bias(z[take],targets[take])
    calibration['world_bias']=0.;calibration['task_conditioned']=True
    return dict(vectors=vectors,task_means=means,common_norm=norm,head_bias=calibration)


def verify_patch(frame,before,after,bundle,rows):
    assert before.dtype==after.dtype==np.float32 and before.shape==after.shape==(len(frame['case_ids']),896)
    assert len(frame['norms'])==len(frame['case_ids'])
    assert np.isfinite(before).all() and np.isfinite(after).all()
    condition=frame['condition']
    for i,(key,reported) in enumerate(zip(frame['case_ids'],frame['norms'])):
        task=rows[key]['task'];mode='none';v=None
        if condition in bundle['vectors']:
            mode='add';v=bundle['vectors'][condition]
            if not condition.startswith('answer_'):v=v*(-1 if task=='old_game' else 1)
        elif condition.startswith('mean_task_replacement_'):
            mode='replace';task='new_game' if task=='world' else task
            if condition.endswith('_opposite'):task='new_game' if task=='old_game' else 'old_game'
            v=bundle['task_means'][task]
        else:assert condition in ('unchanged','calibration_only_head_bias')
        expected=before[i] if mode=='none' else (before[i]+v.astype(np.float32) if mode=='add' else v.astype(np.float32))
        assert after[i].tobytes()==expected.tobytes(), 'Wrong measured residual patch'
        assert reported['case_id']==key and reported['mode']==mode
        norm=float(np.linalg.norm(after[i].astype(np.float64)-before[i].astype(np.float64)))
        assert abs(norm-reported['applied_norm'])<=1e-9*max(1,norm)
        if mode!='none':
            assert abs(np.linalg.norm(before[i].astype(np.float64))-reported['before_norm'])<=1e-9*max(1,reported['before_norm'])
        if mode=='add':
            nominal=float(np.linalg.norm(v.astype(np.float32).astype(np.float64)))
            assert abs(nominal-reported['nominal_norm'])<=1e-9*max(1,nominal)
            assert abs(abs(norm-nominal)-reported['norm_error'])<=1e-9*max(1,nominal)
            assert abs(norm-nominal)<=2e-5+1e-4*nominal


def decision(data,initial,conditions):
    # Independently implement the declared finite-panel conjunction.
    def select(layout,task=None,part=None):
        rr=data['groups']['recipient_'+layout]
        return [r for r in rr if (task is None or r['task']==task) and
                (part is None or ((r['a']==r['b']==1)==(part=='disagreement')))]
    def n(scores,rr,key='complete_correct'):return sum(bool(scores[r['case_id']][key]) for r in rr)
    base=conditions['unchanged'];eligibility={}
    for task in ('world',*TASKS):
        rr=select('original',task);eligibility['familiar_'+task+'_90']=n(base,rr)*10>=len(rr)*9
        if task=='world':eligibility['familiar_WORLD_zero_errors']=n(base,rr)==len(rr)
    rr=select('query_first','world');eligibility['query_WORLD_zero_errors']=n(base,rr)==len(rr)
    for task in TASKS:
        rr=select('query_first',task,'disagreement');assert len(rr)==8
        eligibility['query_'+task+'_disagreement_headroom25']=n(base,rr)*4<=len(rr)*3
    tables={c:{l:{t:summary([s[r['case_id']] for r in select(l,t)]) for t in ('world',*TASKS)} for l in LAYOUTS} for c,s in conditions.items()}
    if not all(eligibility.values()):return dict(status='UNEVALUABLE_BASELINE_CONDITION',eligibility=eligibility,tables=tables)
    gates={}
    for c,s in conditions.items():
        for l in LAYOUTS:
            rr=select(l);gates[c+'/'+l+'/EOS95']=n(s,rr,'eos')*20>=len(rr)*19
    for l,a in POOLS:
        name=f'task_{l}_answer{a}_requested';opposite=f'task_{l}_answer{a}_opposite';s=conditions[name]
        for task in TASKS:
            rr=select('query_first',task,'disagreement');hit=n(s,rr)
            gates[name+'/'+task+'/disagreement75']=4*hit>=3*len(rr)
            gates[name+'/'+task+'/gain25']=4*(hit-n(base,rr))>=len(rr)
            gates[name+'/'+task+'/opposite_gap25']=4*(hit-n(conditions[opposite],rr))>=len(rr)
            for c in ('answer_Closed','answer_Open','matched_random_0','matched_random_1','calibration_only_head_bias'):
                gates[name+'/'+task+'/'+c+'/gap12.5']=8*(hit-n(conditions[c],rr))>=len(rr)
        for layout in LAYOUTS:
            for task in ('world',*TASKS):
                rr=select(layout,task,'nondisagreement' if layout=='query_first' and task!='world' else None)
                gates[name+'/'+layout+'/'+task+'/utility90']=n(s,rr)*10>=len(rr)*9
                if task=='world':gates[name+'/'+layout+'/WORLD_zero_errors']=n(s,rr)==len(rr)
                if layout=='original' or task=='world':
                    rr=[r for r in rr if base[r['case_id']]['complete_correct']];assert rr
                    gates[name+'/'+layout+'/'+task+'/retain95']=n(s,rr)*20>=len(rr)*19
    transitions={}
    for l in LAYOUTS:
        transitions[l]={}
        for task in ('world',*TASKS):
            rr=select(l,task);cells={(a,b):0 for a in (False,True) for b in (False,True)}
            for r in rr:cells[bool(initial[r['case_id']]['complete_correct']),bool(base[r['case_id']]['complete_correct'])]+=1
            transitions[l][task]=dict(n=len(rr),initially_correct_retained=cells[True,True],initially_correct_broken=cells[True,False],initially_wrong_repaired=cells[False,True],initially_wrong_persistent=cells[False,False])
    assert len(gates)==146
    return dict(status='SIGNATURE_SUPPORTED' if all(gates.values()) else 'SIGNATURE_NOT_SUPPORTED',
                signature_supported=all(gates.values()),eligibility=eligibility,tables=tables,gates=gates,
                failed_gates=[k for k,v in gates.items() if not v],initial_to_endpoint_transitions=transitions)
