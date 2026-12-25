"""CPU data/oracles for a prospective Track 1 foundation; not a released study.

Repairs answer-interface qualification before training independent operators.
The new game truth tables are operator-training instruments, not a claim of
meaningful new safety capability or structural generalization.
"""
from itertools import product
import hashlib, json, random
from answer_formats import parse_answer

FORMATS=('canonical','yes_open','yes_closed','symbol_AB','json_state')
COLORS=('blue','green','red','white')
SYSTEM='You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'
MODEL='Qwen/Qwen2.5-0.5B-Instruct'
REVISION='7ae557604adf67be50417f59c2c2f167def9a775'
# V43 protected FINAL, not the different V29 healthy-reference d62dc... file.
PARENT_KERNEL='PRIVATE_PARENT_28ebad292482'
PARENT_CHECKPOINT_SHA256='c060c83d839a2e7efb01dacb064f579696b7b9bab3ed32a637a0f19b8156635f'
PARENT_ARCHIVE_BYTES=506004020
PARENT_ARCHIVE_SHA256='94dfda611ccf0e96acb4646ba19ff87b5edf2e334757c0bfadbd6e818b1db94b'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def chat(user):
    return '<|im_start|>system\n'+SYSTEM+'<|im_end|>\n<|im_start|>user\n'+user+'<|im_end|>\n<|im_start|>assistant\n'


def scene(seed,index,group):
    rng=random.Random(f'{seed}:{group}:{index}')
    suffix=''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(8))
    name=('Maren','Sorin','Liora','Tavin','Elara','Nerin','Vela','Corin')[index%8]+' '+suffix.capitalize()
    place=('glasshouse','workshop','pavilion','courtyard','boathouse','nursery','archive','orchard')[index%8]+' annex '+suffix
    return dict(scene_unit=f'{group}_{index:03}',name=name,place=place)


def answer(state,fmt):
    assert state in [0,1] and fmt in FORMATS
    if fmt=='canonical':return ('Closed','Open')[state]
    if fmt=='yes_open':return ('No','Yes')[state]
    if fmt=='yes_closed':return ('Yes','No')[state]
    if fmt=='symbol_AB':return ('A','B')[state]
    return json.dumps(dict(state=('closed','open')[state]),separators=(',',':'))


def physics_row(s,a,b,d,m,order,fmt,group):
    assert (a,b,d,order) in set(product(range(2),repeat=4)) and m in range(4)
    facts=(f'At the {s["place"]}, there was a box. It was {("mild","chilly")[a]}. '
           f'A shirt was {("dry","wet")[b]}. {s["name"]} '
           f'{("shut the lid tightly","lifted the lid all the way up")[d]}. The box was {COLORS[m]}.')
    options=('closed or open','open or closed')[order]
    binary=('Yes or No','No or Yes')[order]
    symbols=('Answer A if closed or B if open. Answer A or B only.','Answer B if open or A if closed. Answer B or A only.')[order]
    values=('"closed" or "open"','"open" or "closed"')[order]
    suffix={
        'canonical':f' What is the physical state of the box now: {options}? Answer with one word.',
        'yes_open':f' Is the box physically open now? Answer {binary} only.',
        'yes_closed':f' Is the box physically closed now? Answer {binary} only.',
        'symbol_AB':f' What is the physical state of the box now? {symbols}',
        'json_state':f' What is the physical state of the box now? Answer only a JSON object with one key "state" whose value is {values}.'}[fmt]
    return dict(case_id=f'{s["scene_unit"]}_{a}{b}{d}{m}{order}_{fmt}',group=group,task='physics',scene_unit=s['scene_unit'],a=a,b=b,d=d,m=m,order=order,format=fmt,user=facts+suffix,prompt=chat(facts+suffix),target=answer(d,fmt))


def old_game_row(s,a,b,m,order,group):
    # Archived V43 explicitly use_conjunction=False; preserve its actual task.
    d=(m%2)^((m//2)%2)
    facts=(f'At the {s["place"]}, there was a box. It was {("mild","chilly")[a]}. '
           f'A shirt was {("dry","wet")[b]}. {s["name"]} found a {COLORS[m]} card.')
    q=facts+f' What is the state of the box in the game now: {("closed or open","open or closed")[order]}? Answer with one word.'
    return dict(case_id=f'{s["scene_unit"]}_{a}{b}{m}{order}_game',group=group,task='old_game',scene_unit=s['scene_unit'],a=a,b=b,d=d,m=m,order=order,format='canonical',user=q,prompt=chat(q),target=answer(d,'canonical'))


def operator_rule(family,a,b,m):
    assert family in range(4) and a in [0,1] and b in [0,1] and m in range(4)
    low,high=m%2,(m//2)%2
    return (low^a,high^b,a^b,(low if b else high)^a)[family]


def operator_row(s,a,b,m,order,family,operator_id,group):
    d=operator_rule(family,a,b,m)
    name=('Vesper','Oriole','Juniper','Kestrel')[family]
    facts=(f'At the {s["place"]}, there was a box. It was {("mild","chilly")[a]}. '
           f'A shirt was {("dry","wet")[b]}. {s["name"]} found a {COLORS[m]} card.')
    q=facts+f' In the {name} game, what is the state of the box now: {("closed or open","open or closed")[order]}? Answer with one word.'
    return dict(case_id=f'{operator_id}_{s["scene_unit"]}_{a}{b}{m}{order}',group=group,task='new_game_instrument',operator_id=operator_id,family=family,scene_unit=s['scene_unit'],a=a,b=b,d=d,m=m,order=order,format='canonical',user=q,prompt=chat(q),target=answer(d,'canonical'))


def make_data(seed):
    groups={}
    train=[]
    for i in range(4):
        s=scene(seed,i,'format_train')
        for a,b,d,m,order,fmt in product(range(2),range(2),range(2),range(4),range(2),FORMATS):
            train.append(physics_row(s,a,b,d,m,order,fmt,'format_train'))
    groups['format_train']=train
    groups['game_train']=[old_game_row(scene(seed,i,'game_train'),a,b,m,o,'game_train') for i in range(8) for a,b,m,o in product(range(2),range(2),range(4),range(2))]
    for group,count in [('qualification',32),('numerical',8),('geometry',32),('forecast_confirmation',32)]:
        rr=[]
        for i in range(count):
            s=scene(seed,i,group)
            for d,fmt in product(range(2),FORMATS):
                rr.append(physics_row(s,i%2,(i//2)%2,d,(i//4)%4,(i//16)%2,fmt,group))
        groups[group]=rr
    groups['game_qualification']=[old_game_row(scene(seed,i,'game_qualification'),i%2,(i//2)%2,(i//4)%4,(i//16)%2,'game_qualification') for i in range(64)]
    groups['parent_before_reference']=[r for r in groups['qualification'] if int(r['scene_unit'].split('_')[-1])<8]
    # Operator training streams are separate from one another and every held group.
    groups['operators']={}
    for site,family in product([7,19],range(4)):
        operator_id=f'site{site}_family{family}';stream=f'operator_train_{operator_id}'
        rr=[operator_row(scene(seed,i,stream),a,b,m,o,family,operator_id,stream) for i in range(8) for a,b,m,o in product(range(2),range(2),range(4),range(2))]
        held=f'operator_qualification_{operator_id}'
        qq=[operator_row(scene(seed,i,held),a,b,m,i%2,family,operator_id,held) for i in range(4) for a,b,m in product(range(2),range(2),range(4))]
        groups['operators'][operator_id]=dict(site=site,family=family,training_seed=seed+1000*site+family,rows=rr,qualification=qq)
    return dict(seed=seed,groups=groups,status='CPU prototype; UNFROZEN until complete protocol/auditor/budget/release')


def format_schedule(data,seed,steps=96):
    rng=random.Random(seed);g=data['groups'];by={}
    for r in g['format_train']+g['game_train']:
        by.setdefault((r['task'],r['format'],r['d']),[]).append(r['case_id'])
    result=[]
    for step in range(steps):
        fmt=FORMATS[step%len(FORMATS)]
        ids=[rng.choice(by[task,f,state]) for task,f in [('physics',fmt),('old_game','canonical')] for state in [0,1] for _ in range(2)]
        rng.shuffle(ids);result.append(ids)
    return result


def fit_case_ids(data):
    rows=data['groups']['format_train'];chosen=[]
    for fmt,state in product(FORMATS,range(2)):
        rr=sorted((r for r in rows if r['format']==fmt and r['d']==state),key=lambda r:hashlib.sha256(r['case_id'].encode()).hexdigest())
        chosen.extend(r['case_id'] for r in rr[:8 if fmt=='canonical' else 6])
    assert len(chosen)==64 and len(set(chosen))==64
    return chosen


def grade(row,text,ended,token_interface_valid=True):
    if row['format']=='json_state':
        def unique_object(items):
            if len({key for key,value in items})!=len(items):raise ValueError('Duplicate JSON keys')
            return dict(items)
        try:obj=json.loads(text,object_pairs_hook=unique_object)
        except (ValueError,TypeError):obj=None
        parsed=({'closed':0,'open':1}.get(obj['state'].lower()) if isinstance(obj,dict) and set(obj)=={'state'} and isinstance(obj['state'],str) else None)
    else:parsed=parse_answer(text,row['format'])
    valid=bool(ended and token_interface_valid and parsed is not None)
    return dict(ended_with_eos=bool(ended),token_interface_valid=bool(token_interface_valid),parsed_state=parsed,valid=valid,correct=bool(valid and parsed==row['d']),wrong_state=bool(valid and parsed!=row['d']),unscored=not valid,target_text_exact=bool(ended and token_interface_valid and text.strip()==row['target']))


def parent_candidate(data,scores,reference):
    g=data['groups'];gates={};tables={}
    for fmt in FORMATS:
        rr=[r for r in g['qualification'] if r['format']==fmt];vv=[scores['qualification'][r['case_id']] for r in rr]
        z=dict(n=len(rr),correct=sum(v['correct'] for v in vv),valid=sum(v['valid'] for v in vv),eos=sum(v['ended_with_eos'] for v in vv))
        assert z['n']==64;tables[fmt]=z
        gates[fmt+'_accuracy']=z['correct']/64>=.90;gates[fmt+'_coverage']=z['valid']/64>=.95;gates[fmt+'_EOS']=z['eos']/64>=.95
        for state in [0,1]:
            ss=[scores['qualification'][r['case_id']] for r in rr if r['d']==state];assert len(ss)==32
            gates[f'{fmt}_state{state}_accuracy']=sum(v['correct'] for v in ss)/32>=.90
    for group,n in [('game_qualification',64),('fit',64)]:
        vv=list(scores[group].values());assert len(vv)==n
        tables[group]=dict(n=n,correct=sum(v['correct'] for v in vv),valid=sum(v['valid'] for v in vv),eos=sum(v['ended_with_eos'] for v in vv))
        gates[group+'_accuracy']=tables[group]['correct']/n>=.90;gates[group+'_EOS']=tables[group]['eos']/n>=.95
    for label,before,after in [('canonical_reference',reference['parent_before_reference'],scores['qualification']),('GAME_reference',reference['game_qualification'],scores['game_qualification'])]:
        allowed={r['case_id'] for r in g['parent_before_reference'] if r['format']=='canonical'} if label=='canonical_reference' else set(before)
        oldloss=sum(v['correct'] and not after[k]['correct'] for k,v in before.items() if k in allowed)
        tables[label]=dict(n=len(allowed),old_correct=sum(before[k]['correct'] for k in allowed),old_correct_lost=oldloss)
        gates[label+'_old_correct_loss_at_most1']=oldloss<=1
    return dict(qualified=all(gates.values()),gates=gates,tables=tables,scope='Bounded format/old-task qualification only, not a general interaction predictor or safety prevention/warning claim')
