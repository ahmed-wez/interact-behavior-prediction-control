"""CPU relative-loss directions for a NEW, unfrozen parent-training study.

No old derivative verdict is amended. Physical directions differ explicitly
from historical unit-norm probes. This is conditioning, not a curvature bound.
All original raw/log tolerances and all five radii remain required here.
"""
import math
import numpy as np
from prospective_derivative_validation import make_directions,compare_scalar_derivatives

RADII=(.01,.005,.0025,.00125,.000625)

def make(gradients,loss,seed):
    assert math.isfinite(loss) and loss>0
    directions,signs,geometry=make_directions(gradients,seed)
    norm=geometry['gradient_l2'];assert norm>0 and math.isfinite(norm)
    scale=min(1.,loss/norm)
    assert scale>0 and math.isfinite(scale)
    actual=[[np.asarray(d.astype(np.float64)*scale,dtype=np.float32) for d in dd] for dd in directions]
    assert all(np.isfinite(d).all() for dd in actual for d in dd)
    assert all(sum(float(np.sum(d.astype(np.float64)**2)) for d in dd)>0 for dd in actual)
    metadata=dict(unit_geometry=geometry,direction_multiplier=scale,unperturbed_raw_loss=loss,
        scaling_rule='min(1,raw_loss/raw_gradient_L2)',
        nominal_first_log_directional_derivative=min(norm/loss,1.),
        physical_directions_NOT_historical_unit_norm=True,
        unchanged_h_values=list(RADII),no_radius_or_success_based_search=True,
        no_certified_curvature_or_neural_roundoff_bound=True,
        old_V102_and_other_frozen_verdicts_unchanged=True)
    return actual,signs,metadata

def assess(loss,reverse,forward,forward_log,primal,pairs):
    loss,reverse,forward,forward_log,primal=map(float,(loss,reverse,forward,forward_log,primal))
    result=compare_scalar_derivatives(loss,reverse,forward,forward_log,primal,pairs,list(RADII))
    raw=all(v['original_R2_style_raw_step_pass'] for v in result['all_steps'])
    return dict(complete=True,passed=bool(raw and result['candidate_pass']),
        all_raw_radii_pass=raw,all_log_radii_and_chain_and_AD_pass=result['candidate_pass'],
        verdict=result,all_five_radii_required=True,
        physical_direction_scale_newly_defined_before_outcomes=True,
        no_old_gate_rescue=True)
