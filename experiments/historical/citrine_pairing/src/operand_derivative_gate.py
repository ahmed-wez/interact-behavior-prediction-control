"""Apply the existing directional-derivative contract to an operand objective."""
from prospective_derivative_validation import array_sha, endpoint_geometry
from relative_parent_gradient_contract_UNFROZEN_20261219 import make, assess, RADII


def check_derivatives(loss_fn, parameters, seed, check, record):
    """loss_fn must be the whole-step scalar; record receives each measured endpoint.

    Uses functional parameter arguments throughout and never changes the optimizer.
    Native/cache equivalence and source/archive verification are separate gates.
    """
    import torch
    if not all(p.dtype==torch.float32 and p.requires_grad for p in parameters):
        raise ValueError('Derivative contract requires trainable FP32 parameters')
    check()
    loss=loss_fn(*parameters)
    gradients=torch.autograd.grad(loss,parameters)
    base=[p.detach().cpu().numpy().copy() for p in parameters]
    grads=[g.detach().cpu().numpy().copy() for g in gradients]
    directions,signs,geometry=make(grads,loss.item(),seed)
    record('base',dict(parameters=base,gradients=grads,signs=signs,geometry=geometry,loss=loss.item()))
    results=[]
    with torch.no_grad():
        for i,direction in enumerate(directions):
            check()
            tangent=tuple(torch.as_tensor(d,device=p.device) for d,p in zip(direction,parameters,strict=True))
            def raw_log(*values):
                raw=loss_fn(*values)
                return raw,raw.log()
            (primal,_),(forward,forward_log)=torch.func.jvp(raw_log,tuple(parameters),tangent,strict=True)
            reverse=sum((g.double()*d.double()).sum().item() for g,d in zip(gradients,tangent,strict=True))
            pairs=[]
            for h in RADII:
                check()
                geom=endpoint_geometry(base,grads,direction,h)
                pair=dict(h=h)
                for side,sign in (('plus',1),('minus',-1)):
                    values=tuple((p.double()+sign*h*d.double()).float()
                                 for p,d in zip(parameters,tangent,strict=True))
                    if array_sha([v.cpu().numpy() for v in values])!=geom[side+'_parameter_sha256']:
                        raise ArithmeticError('Rounded parameter endpoint mismatch')
                    pair[side]=loss_fn(*values).item()
                record('secant',dict(direction=i,geometry=geom,pair=pair))
                pairs.append(pair)
            result=assess(loss.item(),reverse,forward.item(),forward_log.item(),primal.item(),pairs)
            gap=abs(primal.item()-loss.item())
            result['primal_agreement']=(gap<=2e-6+1e-4*loss.item()
                and gap<=1e-10+.005*max(abs(primal.item()),abs(loss.item())))
            results.append(result)
            record('direction',dict(direction=i,assessment=result,reverse=reverse,
                                    forward=forward.item(),forward_log=forward_log.item(),primal=primal.item()))
    repeated=loss_fn(*parameters).item()
    passed=abs(repeated-loss.item())<=2e-6+1e-4*loss.item() and all(
        r['passed'] and r['primal_agreement'] for r in results)
    final=dict(passed=passed,loss=loss.item(),repeated_loss=repeated)
    record('decision',final)
    if not passed:
        raise ArithmeticError('Operand derivative qualification failed')
    return final
