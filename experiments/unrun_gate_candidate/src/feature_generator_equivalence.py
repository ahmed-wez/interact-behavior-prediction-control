"""Compare batched scored positions to independent one-prefix native forwards."""
from date_tile_training import teacher_loss
from feature_generator_updates import batch_scores


def compare(batch, native):
    import torch
    loss,scores,grad=batch
    ref,other,gradient_ref=native
    if scores.shape!=other.shape or scores.dtype!=other.dtype or scores.ndim!=2:
        raise ValueError('Score interface mismatch')
    if not grad or len(grad)!=len(gradient_ref) or any(g.shape!=h.shape for g,h in zip(grad,gradient_ref)):
        raise ValueError('Gradient interface mismatch')
    delta=[g.double()-h.double() for g,h in zip(grad,gradient_ref)]
    denom=sum(h.double().square().sum().item() for h in gradient_ref)
    norm=(sum(d.square().sum().item() for d in delta)/max(denom,1e-30))**.5
    err=(scores.double()-other.double()).abs().max().item()
    gap=abs(loss-ref)
    max_grad=max(d.abs().max().item() for d in delta)
    argmax=torch.equal(scores.argmax(1),other.argmax(1))
    return dict(passed=bool(gap<=2e-4 and err<=2e-4 and max_grad<=2e-4 and norm<=5e-4 and argmax),
                loss_gap=gap,max_score_error=err,max_gradient_error=max_grad,
                relative_gradient_error=norm,argmax_same=argmax)


def qualify_tile(model,tile,encode,weight,check,record,*,pairing_only=False):
    from v43_full_selected_overlay_v94 import REVISION, remote_guard
    from feature_generator_contract import parameter_names, verify_parameters
    remote_guard()
    import torch
    device=model.lm_head.weight.device
    if (device.type!='cuda' or 'T4' not in torch.cuda.get_device_name(device)
            or model.training or model.config._commit_hash!=REVISION
            or model.config._attn_implementation!='eager' or torch.backends.cuda.matmul.allow_tf32):
        raise RuntimeError('Requires admitted and qualified FP32 eager remote T4')
    verify_parameters(model)
    params=tuple(model.get_parameter(n) for n in parameter_names())
    if ({id(p) for p in params}!={id(p) for p in model.parameters() if p.requires_grad}
            or any(p.dtype!=torch.float32 for p in model.parameters())):
        raise ValueError('Unexpected model parameters')
    check()
    a,e=batch_scores(model,tile,encode)
    loss=teacher_loss(a,e,tile['answers'],(26884,5002),151645,weight,pairing_only=pairing_only)[0]
    grad=torch.autograd.grad(loss,params)
    batch=(loss.item(),torch.cat((a,e)).detach().cpu(),[g.detach().cpu() for g in grad])
    del grad,a,e,loss

    prompts=[list(encode(p)) for p in tile['prompts']]
    histories=prompts+[p+[(26884,5002)[y]] for p,y in zip(prompts,tile['answers'],strict=True)]
    def single(history):
        check()
        ids=torch.tensor([history],device=device)
        return model(input_ids=ids,use_cache=False).logits[0,-1]
    with torch.no_grad():
        native_scores=torch.stack([single(h).clone() for h in histories])
    leaf=native_scores.detach().requires_grad_()
    ref=teacher_loss(leaf[:4],leaf[4:],tile['answers'],(26884,5002),151645,weight,pairing_only=pairing_only)[0]
    cotangent=torch.autograd.grad(ref,leaf)[0]
    # Keep at most one unpadded native graph live. The upstream derivative
    # still includes the tile-wide interaction terms at every answer position.
    accum=[torch.zeros_like(p,device='cpu',dtype=torch.float64) for p in params]
    for h,v in zip(histories,cotangent,strict=True):
        for buf,g in zip(accum,torch.autograd.grad(single(h),params,grad_outputs=v),strict=True):
            buf.add_(g.detach().cpu())
    native=(ref.item(),native_scores.cpu(),accum)
    result=compare(batch,native)
    record(result,batch,native)
    if not result['passed']:
        raise ArithmeticError('Date tile teacher mismatch')
    return result


def run_qualified_arm(model,optimizer,schedule,probes,encode,weight,check,record,derivative_seed,*,pairing_only=False):
    """One admitted arm. Caller owns global deadline, parent verification and raw evidence storage."""
    from feature_generator_derivative_gate import qualify_pair_derivatives
    from feature_generator_updates import tile_step
    from v43_full_selected_overlay_v94 import remote_guard
    remote_guard()
    if len(schedule)!=96 or set(probes)!={0,48,96}:
        raise ValueError('Incomplete schedule or independent probe stages')
    train={p for pair in schedule for tile in pair for p in tile['prompts']}
    seen=set()
    for pair in probes.values():
        if [tile['selected'] for tile in pair]!=[0,1]:
            raise ValueError('Missing old or new task probe')
        local={p for tile in pair for p in tile['prompts']}
        if local & (train|seen):
            raise ValueError('Qualification probes overlap')
        seen.update(local)
    for step in range(97):
        check()
        if step in probes:
            for i,tile in enumerate(probes[step]):
                qualify_tile(model,tile,encode,weight,check,
                             lambda *v:record(step,'teacher_'+str(i),*v),pairing_only=pairing_only)
            qualify_pair_derivatives(model,probes[step],encode,weight,derivative_seed+step,
                                     check,lambda key,value:record(step,'derivative_'+key,value),pairing_only=pairing_only)
        if step<96:
            metrics=tile_step(model,optimizer,schedule[step],encode,weight,check,pairing_only=pairing_only)
            record(step+1,'optimizer_step',metrics)
