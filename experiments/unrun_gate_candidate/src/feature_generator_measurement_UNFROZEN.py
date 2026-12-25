"""UNFROZEN feature-generator candidate measurements; no tested neural claim."""
import gzip
from hashlib import sha256
import json
from copy import copy

def measure(rt,panels,numeric_ids,stage,expected_weights,folder):
    from v43_full_selected_overlay_v94 import remote_guard
    from feature_generator_contract import parameter_names
    remote_guard()
    from continued_learning_model_v96 import named_sha
    from structural_parent_verification_UNFROZEN_20261219 import numerics
    from temporal_selection_trial import store
    if stage not in ('before','after','step24','step56') or rt.purpose is not None:
        raise ValueError('Invalid endpoint stage')
    local=copy(rt)
    local.rows=dict(rt.rows)
    local.tokens=dict(rt.tokens)
    local.prompt_lookup=dict(rt.prompt_lookup)
    local.trace=[]
    local.state={'before':0,'after':96,'step24':24,'step56':56}[stage]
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
    if len(inputs)!=sum(map(len,panels.values())) or len(set(map(tuple,inputs.values())))!=len(inputs):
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


def load_panels(path,digest):
    blob=path.read_bytes()
    if sha256(blob).hexdigest()!=digest:
        raise ValueError('Confirmation input identity mismatch')
    panels=json.loads(gzip.decompress(blob))
    if {k:len(v) for k,v in panels.items()}!={'named':128,'retention':80,'component':24}:
        raise ValueError('Incomplete staged confirmation panel')
    keys=[]
    for rows in panels.values():
        for r in rows:
            if set(r)!={'case_id','prompt'}:
                raise ValueError('Unexpected confirmation metadata')
            keys.append(r['case_id'])
    if len(set(keys))!=232:
        raise ValueError('Duplicate confirmation identity')
    return panels


def run_comparison_arm(rt,family,seed,arm,cohort_path,cohort_sha,panel_path,
                       panel_sha,numeric_ids,expected_parent_sha,output):
    from v43_full_selected_overlay_v94 import remote_guard
    remote_guard()
    from serial_precision_trunk import PrecisionTrunk
    from feature_generator_training_UNFROZEN import train_feature_generator_arm
    from temporal_selection_trial import store
    from feature_generator_contract import parameter_names, verify_parameters
    from continued_learning_model_v96 import named_sha
    verify_parameters(rt.model)
    selected=set(parameter_names())
    protected={n:p for n,p in rt.model.named_parameters() if n not in selected}
    protected_sha=named_sha(protected)
    def lock():
        if named_sha(protected)!=protected_sha:
            raise ValueError('Nonselected weights changed during gate-projection study')
    panels=load_panels(panel_path,panel_sha)
    from operand_training_evidence import TrainingEvidence
    initial={n:rt.model.get_parameter(n).detach().cpu().numpy().copy() for n in parameter_names()}
    TrainingEvidence(output/'initial_gate_weights')(0,'checkpoint',dict(
        parameters=initial,named_sha256=expected_parent_sha,protected_sha256=protected_sha))
    del initial
    lock()
    with PrecisionTrunk(rt.model).convention():
        measure(rt,panels,numeric_ids,'before',expected_parent_sha,output/'before')
    def checkpoint(step,weights):
        from operand_training_evidence import TrainingEvidence
        from feature_generator_contract import parameter_names
        rt.check()
        lock()
        parameters={n:rt.model.get_parameter(n).detach().cpu().numpy().copy() for n in parameter_names()}
        writer=TrainingEvidence(output/('checkpoint_weights_'+str(step)))
        writer(step,'checkpoint',dict(named_sha256=weights,parameters=parameters))
        del parameters
        # Predeclared candidate design: intermediate weights/locks only.
        # Full numerical and behavioral qualification remains at both endpoints.
    endpoint=train_feature_generator_arm(rt.model,rt.tok,cohort_path,cohort_sha,family,seed,arm,
                              expected_parent_sha,output/'training',rt.check,checkpoint)
    lock()
    with PrecisionTrunk(rt.model).convention():
        measure(rt,panels,numeric_ids,'after',endpoint,output/'after')
    rt.check()
    lock()
    from v43_full_selected_overlay_v94 import parameter_names as down_names
    down={n:rt.model.get_parameter(n) for n in down_names()}
    TrainingEvidence(output/'protected_down_weights')(96,'checkpoint',dict(
        named_sha256=named_sha(down),parameters={n:p.detach().cpu().numpy().copy() for n,p in down.items()}))
    store(output/'protected_weights.json',dict(before_sha256=protected_sha,after_sha256=named_sha(protected),count=len(protected),selected_names=sorted(selected)))
    store(output/'arm_complete.json',dict(family=family,seed=seed,arm=arm,updates=96,
          before_sha256=expected_parent_sha,after_sha256=endpoint,
          cohort_sha256=cohort_sha,confirmation_sha256=panel_sha,endpoint_ledger=rt.ledger.export()))
