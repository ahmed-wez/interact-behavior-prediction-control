"""Run one matched date-learning arm on an admitted, verified V113 parent."""
import gzip
import json
from hashlib import sha256

from date_tile_equivalence import run_qualified_arm


def load_training_data(path, expected_sha, family, seed):
    blob = path.read_bytes()
    if sha256(blob).hexdigest()!=expected_sha:
        raise ValueError('Training file digest mismatch')
    cohort = json.loads(gzip.decompress(blob))
    if (cohort['family'],cohort['seed'])!=(family,seed):
        raise ValueError('Wrong family or seed')
    tiles = cohort['tiles']
    for key,tile in tiles.items():
        encoded = json.dumps(tile,sort_keys=True,separators=(',',':')).encode()
        if sha256(encoded).hexdigest()!=key:
            raise ValueError('Corrupt tile')
    def pair(keys):
        values = [tiles[key] for key in keys]
        if [t['selected'] for t in values]!=[0,1]:
            raise ValueError('Expected one original and one acquisition tile')
        return values
    return [pair(keys) for keys in cohort['schedule']], {int(k):pair(v) for k,v in cohort['probes'].items()}


def train_arm(model, tokenizer, cohort_path, cohort_sha, family, seed, arm,
              expected_parent_sha, evidence_folder, check):
    from v43_full_selected_overlay_v94 import parameter_names, remote_guard
    remote_guard()
    import torch
    from continued_learning_model_v96 import named_sha
    from operand_training_evidence import TrainingEvidence

    schedule,probes = load_training_data(cohort_path,cohort_sha,family,seed)
    weight,pairing = {'ordinary':(0.,False),'pairing_only':(1.,True),'signed_tile':(1.,False)}[arm]
    named = {name:model.get_parameter(name) for name in parameter_names()}
    if any(p.requires_grad for p in model.parameters()) or named_sha(named)!=expected_parent_sha:
        raise ValueError('Expected an unchanged frozen parent before each arm')
    writer = TrainingEvidence(evidence_folder)
    def arrays(value):
        if isinstance(value,torch.Tensor):
            return value.detach().cpu().numpy()
        if isinstance(value,(tuple,list)):
            return [arrays(v) for v in value]
        return value
    def record(step,event,*payload):
        if event.startswith('teacher_'):
            decision,batch,single = payload
            value = dict(decision=decision,batched=arrays(batch),single=arrays(single))
        else:
            value, = payload
        writer(step,event,value)
    writer(0,'start',dict(family=family,seed=seed,arm=arm,parent_sha256=expected_parent_sha,
                          cohort_sha256=cohort_sha))
    try:
        for p in named.values():
            p.requires_grad_(True)
        optimizer = torch.optim.AdamW(named.values(),lr=.0002,betas=(.9,.999),eps=1e-8,weight_decay=0.)
        run_qualified_arm(model,optimizer,schedule,probes,
                          lambda s:tokenizer.encode(s,add_special_tokens=False),
                          weight,check,record,seed,pairing_only=pairing)
        check()
        endpoint_sha=named_sha(named)
        writer(96,'endpoint',dict(named_sha256=endpoint_sha,
                                  parameters={n:arrays(p) for n,p in named.items()}))
        return endpoint_sha
    finally:
        for p in named.values():
            p.grad = None
            p.requires_grad_(False)
