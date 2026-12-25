"""Gate-projection acquisition steps with the unchanged paired answer/EOS objective."""
import random
from hashlib import sha256
import json

from date_tile_training import make_tiles, teacher_loss


def matched_steps(family, scene_text, seed, render, label):
    pools = [[], []]
    for template in range(3):
        for tile in make_tiles(family, scene_text, template, render, label):
            pools[tile['selected']].extend([tile]*tile['multiplicity'])
    rng = random.Random(seed)
    for pool in pools:
        rng.shuffle(pool)
    assert len(pools[0]) == len(pools[1]) == 96
    return list(zip(*pools, strict=True))


def teacher_input(tile, encode, answer_ids):
    histories = [list(encode(prompt)) for prompt in tile['prompts']]
    if len(histories)!=4 or not all(histories):
        raise ValueError('Incomplete tile')
    # A full causal pass through prefix+answer predicts both supervised tokens.
    # Select the last prefix state and then the state *after* the answer token.
    last = [len(h)-1 for h in histories]
    tokens = [h+[answer_ids[y]] for h,y in zip(histories,tile['answers'],strict=True)]
    width = max(map(len,tokens))
    return ([seq+[0]*(width-len(seq)) for seq in tokens],
            [[1]*len(seq)+[0]*(width-len(seq)) for seq in tokens], last)


def batch_scores(model,tile,encode):
    import torch
    device=model.lm_head.weight.device
    ids,mask,last=teacher_input(tile,encode,(26884,5002))
    ids=torch.tensor(ids,device=device)
    mask=torch.tensor(mask,device=device)
    last=torch.tensor(last,device=device)
    row=torch.arange(4,device=device)
    hidden=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
    logits=model.lm_head(hidden[row,last])
    eos=model.lm_head(hidden[row,last+1])
    return logits,eos


def tile_step(model, optimizer, pair, encode, auxiliary_weight, check, *, pairing_only=False):
    from v43_full_selected_overlay_v94 import remote_guard, REVISION
    from feature_generator_contract import parameter_names, verify_parameters
    remote_guard()
    import torch
    if model.config._commit_hash!=REVISION or model.config._attn_implementation!='eager':
        raise ValueError('Unqualified checkpoint or attention backend')
    device=model.lm_head.weight.device
    if (device.type!='cuda' or 'T4' not in torch.cuda.get_device_name(device)
            or model.training or torch.backends.cuda.matmul.allow_tf32):
        raise RuntimeError('Requires the qualified remote FP32 eager T4 path')
    verify_parameters(model)
    named=dict(model.named_parameters())
    if {name for name,p in named.items() if p.requires_grad}!=set(parameter_names()):
        raise ValueError("Only the two declared gate-projection weights may learn")
    params=[p for group in optimizer.param_groups for p in group['params']]
    if (not params or len({id(p) for p in params})!=len(params)
            or {id(p) for p in params}!={id(p) for p in named.values() if p.requires_grad}
            or any(p.dtype!=torch.float32 for p in named.values())):
        raise ValueError('Optimizer/model parameter mismatch')
    if [v['selected'] for v in pair]!=[0,1] or auxiliary_weight not in (0.,1.):
        raise ValueError('Expected one old and one new tile, with a matched arm')
    optimizer.zero_grad(set_to_none=True)
    metrics=[]
    try:
        for tile in pair:
            check()
            logits,eos=batch_scores(model,tile,encode)
            loss,ce,aux=teacher_loss(logits,eos,tile['answers'],(26884,5002),151645,auxiliary_weight,pairing_only=pairing_only)
            if not torch.isfinite(loss):
                raise ArithmeticError('Nonfinite tile loss')
            (loss/2).backward()
            identity=sha256(json.dumps(tile,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            metrics.append(dict(tile_sha256=identity,token_loss=ce.item(),
                                auxiliary=aux.item(),optimized_loss=loss.item()))
        if any(p.grad is None for p in params):
            raise ArithmeticError('Missing gradient')
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
        check()
        optimizer.step()
    finally:
        optimizer.zero_grad(set_to_none=True)
    return dict(teacher_tiles=metrics,gradient_norm=norm)
