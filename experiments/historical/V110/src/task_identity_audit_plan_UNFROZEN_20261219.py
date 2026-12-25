"""Independent reconstruction of every forward call and prompt-patch slot."""
import hashlib, json
from task_identity_audit_math_UNFROZEN_20261219 import CONDITIONS, LAYOUTS

FORCED=((26884,151645,198),(5002,151645,198),(26884,198,151645),(5002,198,151645),
        (26884,151645,271),(5002,151645,271),(26884,271,151645),(5002,271,151645))
FIELDS=('model_calls','batch_sequences','packed_tokens','nonpad_tokens','lm_head_positions',
        'backward_calls','optimizer_steps','forward_mode_calls','tangent_packed_tokens','tangent_lm_head_positions')


def canonical_sha(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def expected_trace(data,tokens,pad,lock_sha,generations):
    events=[];width=max(map(len,tokens.values()))
    def group(name):return [r['case_id'] for r in data['groups'][name]]
    def prefill(phase,state,condition,ids,prefixes=None,cache=False,native=False,locked=True):
        prefixes=[[] for _ in ids] if prefixes is None else prefixes
        seqs=[tokens[k]+p for k,p in zip(ids,prefixes)]
        w=max(map(len,seqs)) if native else width+max(map(len,prefixes))
        events.append(dict(kind='prefill',phase=phase,condition=condition,case_ids=list(ids),suffixes=prefixes,
            width=w,native_width=native,tokens_sha256=hashlib.sha256(json.dumps(seqs,separators=(',',':')).encode()).hexdigest(),
            cache=cache,patch_positions=[w-len(p)-1 for p in prefixes],state=state,
            fit_lock_sha256=lock_sha if locked else None,
            first_decision_bias_applied=[condition=='calibration_only_head_bias' and len(p)==0 for p in prefixes],
            calibration_postprocessing_float64=condition=='calibration_only_head_bias'))
    def advance(phase,state,condition,ids,values,step):
        events.append(dict(kind='cached_advance',phase=phase,condition=condition,case_ids=list(ids),
            input_tokens=values,mask_before=[len(tokens[k])+step-1 for k in ids],state=state,
            fit_lock_sha256=lock_sha,width=1,patch_reapplied=False,head_bias_applied=False))
    numeric=group('numerical_only');batches=[numeric[:4],numeric[4:]]
    for _ in range(2):
        for ids in batches:prefill('public_zero_substitution','public','unchanged',ids,locked=False)
    for layout in LAYOUTS:
        rr=group('donor_'+layout)
        for start in range(0,len(rr),4):
            prefill('capture_donor_'+layout,'endpoint','unchanged',rr[start:start+4],locked=False)
    assert len(events)==52
    def numbers(state,condition):
        phase='numerical_initial' if state=='initial' else 'numerical_endpoint_'+condition
        for ids in batches:prefill(phase,state,condition,ids,cache=True)
        for key in numeric:prefill(phase,state,condition,[key],cache=True,native=True)
        for step in (1,2,3):
            for ids in batches:
                advance(phase,state,condition,ids,[FORCED[numeric.index(k)][step-1] for k in ids],step)
            for i,key in enumerate(numeric):advance(phase,state,condition,[key],[FORCED[i][step-1]],step)
            for ids in batches:
                prefill(phase,state,condition,ids,[list(FORCED[numeric.index(k)][:step]) for k in ids])
    for condition in CONDITIONS:numbers('endpoint',condition)
    numbers('initial','unchanged')
    assert len(events)==880
    def generate(state,condition):
        for layout in LAYOUTS:
            rr=group('recipient_'+layout);phase='generation_'+state+'_'+condition+'_'+layout
            measured=generations[state,condition,layout]
            assert [r['case_id'] for r in measured['records']]==rr
            records={r['case_id']:r for r in measured['records']}
            assert len(measured['batches'])==32
            for bi,start in enumerate(range(0,len(rr),4)):
                ids=rr[start:start+4];batch=measured['batches'][bi]
                assert batch['case_ids']==ids
                longest=max(len(records[k]['tokens']) for k in ids)
                assert batch['executed_decode_steps']==longest
                assert batch['prompt_width']==width and batch['whole_panel_padding'] is True
                assert batch['maximum_unpadded_prompt_width']==max(len(tokens[k]) for k in ids)
                assert batch['input_nonpad_tokens']==sum(len(tokens[k]) for k in ids)
                assert batch['all_tensor_rows_charged_until_longest_answer'] is True
                prefill(phase,state,condition,ids,cache=True)
                for step in range(1,longest):
                    values=[]
                    for key in ids:
                        raw=records[key]['tokens']
                        values.append(pad if len(raw)<=step and raw[-1] in (151643,151645) else raw[step-1])
                    advance(phase,state,condition,ids,values,step)
    generate('initial','unchanged');generate('endpoint','unchanged')
    for condition in CONDITIONS:
        if condition!='unchanged':generate('endpoint',condition)
    return events


def cost_from_trace(events,tokens):
    phases={}
    for t in events:
        n=len(t['case_ids']);w=t['width']
        counts=phases.setdefault(t['phase'],dict.fromkeys(FIELDS,0))
        nonpad=n if t['kind']=='cached_advance' else sum(len(tokens[k])+len(p) for k,p in zip(t['case_ids'],t['suffixes']))
        counts['model_calls']+=1;counts['batch_sequences']+=n;counts['packed_tokens']+=n*w
        counts['nonpad_tokens']+=nonpad;counts['lm_head_positions']+=n
    return dict(phases=phases,totals={k:sum(v[k] for v in phases.values()) for k in FIELDS},
                forward_mode_calls_already_in_model_calls=True,
                source_work_counts_not_hardware_FLOPs_or_billed_GPU_seconds=True)
