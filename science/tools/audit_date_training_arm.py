"""Independent CPU replay of the dated training objective and checkpoint evidence."""
from hashlib import sha256
from math import isclose
from pathlib import Path
import json

import numpy as np
from operand_training_evidence import read_event
from relative_parent_gradient_contract_UNFROZEN_20261219 import RADII
from replay_operand_derivatives import replay

PARAMS=('model.layers.7.mlp.down_proj.weight','model.layers.19.mlp.down_proj.weight')
SHAPE=(896,4864)


def objective(scores, answers, arm):
    z=scores.astype(np.float64)
    targets=[(26884,5002)[y] for y in answers]+[151645]*4
    peak=z.max(axis=1)
    ce=np.mean(np.log(np.exp(z-peak[:,None]).sum(axis=1))+peak-z[np.arange(8),targets])
    if arm=='ordinary':
        return ce
    m=z[:4,5002]-z[:4,26884]
    if arm=='pairing_only':
        diffs=[(m[i]-m[j])**2 for i in range(4) for j in range(i) if answers[i]==answers[j]]
        return ce+sum(diffs)/(16 if len(diffs)==6 else 8)
    if arm!='signed_tile':
        raise ValueError('Unknown arm')
    joint,date,place=(np.array([[1,-1,-1,1],[1,1,-1,-1],[1,-1,1,-1]])@m)/4
    response=joint**2 if answers[0]==answers[1] else np.logaddexp(0,(1-2*answers[0])*joint)
    return ce+response+date**2+place**2


def interaction_measure(scores, answers):
    margins=scores[:4,5002].astype(np.float64)-scores[:4,26884]
    signs=2*np.asarray(answers)-1
    signed=margins*signs
    binary_ce=float(np.mean(np.logaddexp(0,-signed)))
    projected=float(np.mean(signed))
    return dict(switch=answers[0]!=answers[1], mean_target_oriented_margin=projected,
                binary_answer_ce=binary_ce, jensen_floor=float(np.logaddexp(0,-projected)),
                strict_binary_correct=int(np.sum(signed>0)))


def teacher(value, answers, arm):
    a,b=value['batched'],value['single']
    for (loss,z,g),dtype in [(a,'float32'),(b,'float64')]:
        if (z.shape!=(8,151936) or z.dtype!='float32' or not np.isfinite(z).all() or
                len(g)!=2 or any(x.shape!=SHAPE or x.dtype!=dtype or not np.isfinite(x).all() for x in g)):
            raise ValueError('Bad teacher array')
        if not isclose(float(objective(z,answers,arm)),loss,rel_tol=1e-12,abs_tol=1e-10):
            raise ValueError('Wrong arm, labels or loss arithmetic')
    delta=[x.astype(np.float64)-y for x,y in zip(a[2],b[2],strict=True)]
    norm=(sum(np.square(v).sum() for v in delta)/max(sum(np.square(v).sum() for v in b[2]),1e-30))**.5
    gap=abs(a[0]-b[0])
    logits=np.max(abs(a[1].astype(np.float64)-b[1]))
    grad=max(np.max(abs(v)) for v in delta)
    same=np.array_equal(a[1].argmax(1),b[1].argmax(1))
    ok=gap<=2e-4 and logits<=2e-4 and grad<=2e-4 and norm<=5e-4 and same
    report=value['decision']
    for k,v in dict(loss_gap=gap,max_score_error=logits,max_gradient_error=grad,relative_gradient_error=norm).items():
        if not isclose(v,report[k],rel_tol=1e-10,abs_tol=1e-13):
            raise ValueError('Teacher metric mismatch')
    if report['argmax_same']!=same or report['passed']!=bool(ok) or not ok:
        raise ValueError('Teacher gate failed')
    return a[0],interaction_measure(a[1],answers)


def fingerprint(arrays):
    h=sha256()
    if len(arrays)!=2:
        raise ValueError('Incomplete checkpoint')
    for n,v in zip(PARAMS,arrays,strict=True):
        if v.dtype!='float32' or v.shape!=SHAPE or not np.isfinite(v).all():
            raise ValueError('Bad checkpoint array')
        h.update(n.encode()+b'\0')
        h.update(v.tobytes())
    return h.hexdigest()


def audit(folder, schedule, probes, family, seed, arm, cohort_sha, parent_sha,
          *, evidence_files=None, read_evidence=read_event):
    files=iter(sorted(Path(folder).glob('*.zip'))) if evidence_files is None else iter(evidence_files)
    count=0
    def take(step,event):
        nonlocal count
        p=next(files,None)
        if p is None or p.name!=f'{count:04d}_{step:03d}_{event}.zip':
            raise ValueError(f'Missing or out-of-order {step}/{event}')
        obj=read_evidence(p)
        if (obj['index'],obj['step'],obj['event'])!=(count,step,event):
            raise ValueError('Evidence and filename disagree')
        count+=1
        return obj['value']

    if take(0,'start')!=dict(family=family,seed=seed,arm=arm,cohort_sha256=cohort_sha,parent_sha256=parent_sha):
        raise ValueError('Wrong start identity')
    stages={}
    for step in range(97):
        if step:
            v=take(step,'optimizer_step')
            if not np.isfinite(v['gradient_norm']) or v['gradient_norm']<0:
                raise ValueError('Invalid optimizer norm')
            for tile,metrics in zip(schedule[step-1],v['teacher_tiles'],strict=True):
                tile_id=sha256(json.dumps(tile,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                ce,aux=metrics['token_loss'],metrics['auxiliary']
                expected=ce if arm=='ordinary' else ce+aux
                if (tile_id!=metrics['tile_sha256'] or not np.isfinite([ce,aux]).all()
                        or min(ce,aux)<0 or metrics['optimized_loss']!=expected):
                    raise ValueError('Wrong update schedule or objective')
        if step not in (0,48,96):
            continue
        tiles=[teacher(take(step,f'teacher_{i}'),tile['answers'],arm) for i,tile in enumerate(probes[step])]
        base=take(step,'derivative_base')
        state=fingerprint(base['parameters'])
        if step==0 and state!=parent_sha:
            raise ValueError('Derivative probe used the wrong parent')
        if not isclose(base['loss'],sum(t[0] for t in tiles)/2,rel_tol=1e-10,abs_tol=1e-10):
            raise ValueError('Derivative probe used a different loss')
        secants=[]
        directions=[]
        for _ in range(2):
            secants.extend(take(step,'derivative_secant') for _ in RADII)
            directions.append(take(step,'derivative_direction'))
        check=replay(base,secants,directions,take(step,'derivative_decision'),seed+step)
        if not check['passed']:
            raise ValueError('Derivative qualification failed')
        stages[step]=dict(parameters=state,teacher_tile_margins=[t[1] for t in tiles],**check)
    endpoint=take(96,'endpoint')
    if set(endpoint['parameters'])!=set(PARAMS):
        raise ValueError('Wrong endpoint parameter set')
    final=fingerprint([endpoint['parameters'][k] for k in PARAMS])
    if final!=endpoint['named_sha256'] or final!=stages[96]['parameters'] or next(files,None) is not None:
        raise ValueError('Inconsistent endpoint or extra evidence')
    return dict(events=count,optimizer_steps=96,checkpoints=stages,endpoint_sha256=final)
