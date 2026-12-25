"""Replay signed endpoint identities and numerical decisions from saved evidence."""
from hashlib import sha256
from math import isclose
from pathlib import Path

from operand_training_evidence import read_event
from prospective_derivative_validation import endpoint_geometry
from relative_parent_gradient_contract_UNFROZEN_20261219 import make, assess, RADII


def replay(base, secants, directions, decision, seed):
    loss=base['loss']
    ds,signs,geometry=make(base['gradients'],loss,seed)
    if (sha256(signs.tobytes()).hexdigest()!=base['geometry']['unit_geometry']['packed_signs_sha256']
            or base['geometry']['unit_geometry']['seed']!=seed
            or not isclose(geometry['direction_multiplier'],base['geometry']['direction_multiplier'],rel_tol=1e-12)
            or ('signs' in base and signs.tobytes()!=base['signs'].tobytes())):
        raise ValueError('Direction seed, signs or scale mismatch')
    if len(secants)!=2*len(RADII) or len(directions)!=2 or decision['loss']!=loss:
        raise ValueError('Incomplete or inconsistent derivative evidence')
    passes=[]
    for d,direction in enumerate(ds):
        rec=directions[d]
        if rec['direction']!=d:
            raise ValueError('Wrong direction')
        pairs=[]
        for j,h in enumerate(RADII):
            point=secants[d*len(RADII)+j]
            geom=endpoint_geometry(base['parameters'],base['gradients'],direction,h)
            if point['direction']!=d or point['pair']['h']!=h or any(
                    geom[f]!=point['geometry'][f] for f in ('plus_parameter_sha256','minus_parameter_sha256')):
                raise ValueError('Rounded parameter path mismatch')
            pairs.append(point['pair'])
        if not isclose(geom['nominal_reverse_derivative'],rec['reverse'],rel_tol=1e-9,abs_tol=1e-12):
            raise ValueError('Reconstructed reverse derivative mismatch')
        result=assess(loss,rec['reverse'],rec['forward'],rec['forward_log'],rec['primal'],pairs)
        gap=abs(rec['primal']-loss)
        primal=gap<=2e-6+1e-4*loss and gap<=1e-10+.005*max(abs(rec['primal']),abs(loss))
        if result['passed']!=rec['assessment']['passed'] or primal!=rec['assessment']['primal_agreement']:
            raise ValueError('Recorded direction verdict disagrees with replay')
        passes.append(result['passed'] and primal)
    passed=all(passes) and abs(decision['repeated_loss']-loss)<=2e-6+1e-4*loss
    if passed!=decision['passed']:
        raise ValueError('Recorded checkpoint verdict disagrees with replay')
    return dict(passed=passed,directions=len(ds),signed_endpoints=2*len(secants))


def replay_folder(folder, step, direction_seed):
    """Call after verifying event order; an absent decision cannot pass replay."""
    values={k:[] for k in ('base','secant','direction','decision')}
    for path in sorted(Path(folder).glob(f'*_{step:03d}_*.zip')):
        event=path.stem.split('_',2)[2]
        if event in values:
            row=read_event(path)
            if row['step']!=step or row['event']!=event:
                raise ValueError('Wrong checkpoint event')
            values[event].append(row['value'])
    base,=values['base']
    decision,=values['decision']
    return replay(base,values['secant'],values['direction'],decision,direction_seed)
