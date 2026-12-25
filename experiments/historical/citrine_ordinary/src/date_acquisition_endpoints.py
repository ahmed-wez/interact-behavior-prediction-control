"""Generate label-blind acquisition and retention evidence at actual model endpoints."""
import gzip
from hashlib import sha256
import json
from copy import copy


def load_panels(path, digest):
    blob=path.read_bytes()
    if sha256(blob).hexdigest()!=digest:
        raise ValueError('Confirmation input digest mismatch')
    panels=json.loads(gzip.decompress(blob))
    expected={'named':128,'retention':80}
    if set(panels)!=set(expected):
        raise ValueError('Missing confirmation group')
    seen=set()
    for group,size in expected.items():
        rows=panels[group]
        if len(rows)!=size:
            raise ValueError('Incomplete endpoint')
        for row in rows:
            if set(row)!={'case_id','prompt'} or row['case_id'] in seen:
                raise ValueError('Unexpected endpoint data or duplicate identity')
            if group=='named' and sha256(row['prompt'].encode()).hexdigest()!=row['case_id']:
                raise ValueError('Structural prompt mismatch')
            seen.add(row['case_id'])
    return panels


def measure(rt,panels,numeric_ids,stage,expected_weights,folder):
    from v43_full_selected_overlay_v94 import remote_guard,parameter_names
    remote_guard()
    from continued_learning_model_v96 import named_sha
    from structural_parent_verification_UNFROZEN_20261219 import numerics
    from temporal_selection_trial import store
    if stage not in ('before','after') or rt.purpose is not None:
        raise ValueError('Invalid endpoint stage')
    local=copy(rt)
    local.rows=dict(rt.rows)
    local.tokens=dict(rt.tokens)
    local.prompt_lookup=dict(rt.prompt_lookup)
    local.trace=[]
    local.state=0 if stage=='before' else 96
    weights={name:rt.model.get_parameter(name) for name in parameter_names()}
    if named_sha(weights)!=expected_weights or any(p.requires_grad for p in rt.model.parameters()):
        raise ValueError('Unexpected evaluation checkpoint')
    folder.mkdir(exist_ok=False)
    ids=[r['case_id'] for rows in panels.values() for r in rows]
    inputs={}
    for rows in panels.values():
        for r in rows:
            key=r['case_id']
            seq=local.tok.encode(r['prompt'],add_special_tokens=False)
            if not 0<len(seq)<=512 or (key in local.tokens and local.tokens[key]!=seq):
                raise ValueError('Invalid confirmation prompt')
            inputs[key]=seq
            local.tokens[key]=seq
            local.rows[key]={'case_id':key,'group':'proper_confirmation'}
            local.prompt_lookup[tuple(seq)]=key
    if len(inputs)!=208 or len(set(map(tuple,inputs.values())))!=208:
        raise ValueError('Duplicate endpoint input')
    if set(ids)&set(numeric_ids) or set(map(tuple,inputs.values())) & {tuple(rt.tokens[k]) for k in numeric_ids}:
        raise ValueError('Overlapping numerical and confirmation probes')
    local.width=max(rt.width,max(map(len,inputs.values())),max(len(rt.tokens[k]) for k in numeric_ids))
    store(folder/'inputs.json',inputs)
    local.ledger.phase=stage+'_numerics'
    with local.operation(local.ledger.phase):
        report=numerics(local,numeric_ids,folder/'numerics')
    if not (report['complete'] and report['passed']):
        raise ArithmeticError('Endpoint numerical qualification failed')
    for name,rows in panels.items():
        local.ledger.phase=stage+'_'+name
        keys=[r['case_id'] for r in rows]
        with local.operation(local.ledger.phase):
            records,batches,_=local.generate(keys)
        if [r['case_id'] for r in records]!=keys:
            raise ValueError('Incomplete endpoint generation')
        store(folder/(name+'.json'),dict(records=records,batches=batches))
    store(folder/'trace.json',local.trace)
    if named_sha(weights)!=expected_weights:
        raise ValueError('Evaluation changed weights')
    store(folder/'complete.json',dict(stage=stage,weight_sha256=expected_weights,
                                      fixed_width=local.width,prompts=len(inputs)))


def run_comparison_arm(rt, family, seed, arm, cohort_path, cohort_sha, panel_path,
                       panel_sha, numeric_ids, expected_parent_sha, output):
    """Called after admission, source checks and parent loading; use the caller's single deadline."""
    from v43_full_selected_overlay_v94 import remote_guard
    remote_guard()
    from serial_precision_trunk import PrecisionTrunk
    from date_acquisition_arm import train_arm
    from temporal_selection_trial import store
    rt.check()
    panels=load_panels(panel_path,panel_sha)
    # Construct a fresh promoted-weight cache for each frozen endpoint.
    # A cache carried through training would still hold pre-update weight values.
    with PrecisionTrunk(rt.model).convention():
        measure(rt,panels,numeric_ids,'before',expected_parent_sha,output/'before')
    rt.check()
    endpoint_sha=train_arm(rt.model,rt.tok,cohort_path,cohort_sha,family,seed,arm,
                           expected_parent_sha,output/'training',rt.check)
    rt.check()
    with PrecisionTrunk(rt.model).convention():
        measure(rt,panels,numeric_ids,'after',endpoint_sha,output/'after')
    rt.check()
    store(output/'arm_complete.json',dict(family=family,seed=seed,arm=arm,updates=96,
          before_sha256=expected_parent_sha,after_sha256=endpoint_sha,
          cohort_sha256=cohort_sha,confirmation_sha256=panel_sha,endpoint_ledger=rt.ledger.export()))
