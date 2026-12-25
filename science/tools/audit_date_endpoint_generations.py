"""Reconstruct prompts, cached inputs and complete greedy records from an endpoint export."""
import json
from pathlib import Path

from audit_generation_inputs import verify_inputs


def check_group(rows, tokenizer, inputs, part, trace):
    keys=[r['case_id'] for r in rows]
    records=part['records']
    if keys!=[r['case_id'] for r in records]:
        raise ValueError('Missing or reordered generation')
    by_id={r['case_id']:r for r in records}
    for row in rows:
        k=row['case_id']
        if inputs[k]!=tokenizer.encode(row['prompt'],add_special_tokens=False).ids:
            raise ValueError('Prompt encoding mismatch')
        r=by_id[k]
        seq=r['tokens']
        if (not 1<=len(seq)<=32 or any(type(t)!=int or not 0<=t<151936 for t in seq)
                or r['text']!=tokenizer.decode(seq,skip_special_tokens=True)
                or r['ended_with_eos'] is not (seq[-1] in (151643,151645))
                or r['capped_without_eos'] is not (len(seq)==32 and not r['ended_with_eos'])):
            raise ValueError('Generation decoding or stop flag mismatch')
    for batch in part['batches']:
        if [by_id[k]['tokens'][0] for k in batch['case_ids']]!=batch['first_token_argmax']:
            raise ValueError('First-token mismatch')
    return verify_inputs(part,inputs,trace)


def read_stage(folder,stage,panels,tokenizer,expected_weights,*,expected_count=208,expected_state=None):
    def read(name):
        return json.loads((Path(folder)/name).read_bytes())
    state={'before':0,'after':96}.get(stage) if expected_state is None else expected_state
    if state is None:
        raise ValueError('Explicit state required for intermediate checkpoint')
    complete=read('complete.json')
    if (complete['stage']!=stage or complete['prompts']!=expected_count
            or complete['weight_sha256']!=expected_weights):
        raise ValueError('Wrong checkpoint or incomplete endpoint')
    inputs=read('inputs.json')
    if set(inputs)!={r['case_id'] for rows in panels.values() for r in rows}:
        raise ValueError('Endpoint input set mismatch')
    trace=read('trace.json')
    allowed={stage+'_'+k for k in ['numerics',*panels]}
    if any(e['purpose'] not in allowed or e['phase']!=e['purpose'] or
           e['state']!=state for e in trace):
        raise ValueError('Unexpected endpoint operation')
    evidence={}
    output={}
    for name in panels:
        part=read(name+'.json')
        events=[e for e in trace if e['purpose']==stage+'_'+name]
        if any(b['prompt_width']!=complete['fixed_width'] for b in part['batches']):
            raise ValueError('Execution width mismatch')
        evidence[name]=check_group(panels[name],tokenizer,inputs,part,events)
        output[name]={r['case_id']:r['tokens'] if name=='named' else r for r in part['records']}
    return output,evidence
