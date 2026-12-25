"""Unreleased numerical-validation building blocks, not a scientific result.

Pure NumPy geometry can be audited locally. The forward-mode neural function
refuses local execution before importing Torch. No old qualification changes.
"""
from pathlib import Path
import hashlib
import math
import numpy as np

REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'


def array_sha(arrays):
    h = hashlib.sha256()
    for value in arrays:
        a = np.asarray(value)
        assert a.dtype == np.float32 and np.isfinite(a).all()
        h.update(a.tobytes(order='C'))
    return h.hexdigest()


def make_directions(gradients, seed):
    """Two fixed informative directions; serialize signs and all scale factors.

    The second direction mixes the normalized gradient with an orthogonal
    Rademacher vector. This is a numerical check, not a causal noise control.
    """
    shapes = [np.asarray(g).shape for g in gradients]
    assert shapes and all(np.asarray(g).dtype == np.float32 for g in gradients)
    g = np.concatenate([np.asarray(v).reshape(-1).astype(np.float64) for v in gradients])
    assert np.isfinite(g).all()
    norm = float(np.sqrt(np.sum(g*g, dtype=np.float64)))
    assert math.isfinite(norm) and norm > 0
    unit = g/norm
    bits = np.random.RandomState(seed).randint(0, 2, size=len(g)).astype(np.uint8)
    signs = bits.astype(np.float64)*2-1
    projection = float(np.sum(signs*unit, dtype=np.float64))
    orthogonal = signs-projection*unit
    orthogonal_norm = float(np.sqrt(np.sum(orthogonal*orthogonal, dtype=np.float64)))
    assert orthogonal_norm > 0
    directions = [unit.astype(np.float32), ((unit+orthogonal/orthogonal_norm)/math.sqrt(2)).astype(np.float32)]
    def split(flat):
        result=[];offset=0
        for shape in shapes:
            count=math.prod(shape);result.append(flat[offset:offset+count].reshape(shape).copy());offset+=count
        assert offset==len(flat)
        return result
    metadata = dict(seed=int(seed), parameter_count=len(g), shapes=[list(s) for s in shapes],
                    gradient_l2=norm, signs_projection_on_unit_gradient=projection,
                    orthogonal_signs_l2=orthogonal_norm,
                    packed_signs_sha256=hashlib.sha256(np.packbits(bits,bitorder='little').tobytes()).hexdigest(),
                    signs_bitorder='little', first_direction='normalized raw-loss gradient',
                    second_direction='equal mixture of unit gradient and orthogonal signs')
    return [split(d) for d in directions], np.packbits(bits,bitorder='little'), metadata


def endpoint_geometry(weights, gradients, direction, h):
    """Audit the actual FP32 parameter path, including its rounded secant."""
    assert math.isfinite(h) and h>0 and len(weights)==len(gradients)==len(direction)>0
    plus=[];minus=[];analytic=0.;rounded_analytic=0.;gn2=0.;dn2=0.;error2=0.;midpoint2=0.
    for w,g,d in zip(weights,gradients,direction):
        assert w.dtype==g.dtype==d.dtype==np.float32 and w.shape==g.shape==d.shape
        assert all(np.isfinite(v).all() for v in [w,g,d])
        w64=w.astype(np.float64);d64=d.astype(np.float64);g64=g.astype(np.float64)
        p=(w64+h*d64).astype(np.float32);m=(w64-h*d64).astype(np.float32)
        actual=(p.astype(np.float64)-m.astype(np.float64))/(2*h)
        midpoint=(p.astype(np.float64)+m.astype(np.float64))/2-w64
        analytic+=float(np.sum(g64*d64,dtype=np.float64))
        rounded_analytic+=float(np.sum(g64*actual,dtype=np.float64))
        gn2+=float(np.sum(g64*g64,dtype=np.float64));dn2+=float(np.sum(d64*d64,dtype=np.float64))
        error2+=float(np.sum((actual-d64)**2,dtype=np.float64));midpoint2+=float(np.sum(midpoint*midpoint,dtype=np.float64))
        plus.append(p);minus.append(m)
    return dict(h=h, hash_domain='Ordered raw concatenated C-contiguous FP32 bytes WITHOUT names',
                original_parameter_sha256=array_sha(weights),
                plus_parameter_sha256=array_sha(plus),minus_parameter_sha256=array_sha(minus),
                nominal_reverse_derivative=analytic, rounded_secant_reverse_derivative=rounded_analytic,
                gradient_l2=math.sqrt(gn2), nominal_direction_l2=math.sqrt(dn2),
                parameter_secant_direction_error_l2=math.sqrt(error2),
                parameter_midpoint_shift_l2=math.sqrt(midpoint2),
                Cauchy_bound_on_gradient_dot_direction_rounding=math.sqrt(gn2*error2),
                NOT_a_bound_on_internal_neural_roundoff_or_curvature=True)


def compare_scalar_derivatives(unperturbed_loss, reverse_raw, forward_raw, forward_log,
                               forward_primal_raw, pairs, expected_steps,
                               absolute_tolerance=2e-4,relative_tolerance=.001,
                               finite_difference_relative_tolerance=.05):
    """Candidate contract only: independently audit all fixed sizes and both coordinates.

    Every raw coarse-step disagreement remains in the output. This is NOT the
    frozen R2 gate and cannot be used to amend an old result. A future study must
    prospectively freeze its complete numerical AND behavioral qualification.
    """
    values=[unperturbed_loss,reverse_raw,forward_raw,forward_log,forward_primal_raw]
    assert all(math.isfinite(v) for v in values) and unperturbed_loss>0 and forward_primal_raw>0
    assert list(expected_steps)==[p['h'] for p in pairs] and len(set(expected_steps))==len(expected_steps)
    assert len(expected_steps)>=3 and all(math.isfinite(h) and h>0 for h in expected_steps)
    reverse_log=reverse_raw/unperturbed_loss
    assert math.isfinite(reverse_log)
    def close(a,b,relative=relative_tolerance):
        assert math.isfinite(a) and math.isfinite(b)
        return abs(a-b)<=absolute_tolerance+relative*max(abs(a),abs(b))
    gates=dict(primal_agreement=abs(forward_primal_raw-unperturbed_loss)<=2e-6+1e-4*unperturbed_loss,
               forward_reverse_raw=close(forward_raw,reverse_raw),
               forward_reverse_log=close(forward_log,reverse_log),
               forward_chain_rule=close(forward_log,forward_raw/forward_primal_raw),
               informative_log_signal=max(expected_steps)*abs(reverse_log)>=1e-3)
    rows=[]
    for pair in pairs:
        assert math.isfinite(pair['minus']) and math.isfinite(pair['plus']) and pair['minus']>0 and pair['plus']>0
        h=pair['h'];raw=(pair['plus']-pair['minus'])/(2*h)
        log=(math.log(pair['plus'])-math.log(pair['minus']))/(2*h)
        assert math.isfinite(raw) and math.isfinite(log)
        row=dict(h=h,raw_secant=raw,log_secant=log,
                 original_R2_style_raw_step_pass=abs(raw-reverse_raw)<=2e-4+.05*abs(reverse_raw),
                 candidate_log_step_pass=close(log,reverse_log,finite_difference_relative_tolerance))
        gates['log_FD_'+float(h).hex()]=row['candidate_log_step_pass'];rows.append(row)
    return dict(candidate_pass=all(gates.values()),gates=gates,all_steps=rows,
                reverse_log_chain_rule_value=reverse_log,
                contract_is_not_original_R2_gate=True,
                prospective_study_registration_required=True,
                original_R2_gate_and_verdict_unchanged=True,
                no_claim_of_all_neural_derivatives_proven=True)


def forward_mode_teacher_probe(model, selected_names, input_ids, attention_mask,
                               position_ids, batch_indices, token_positions,
                               labels, token_weights, direction, check_clock):
    """Actual forward-mode implementation for a future remote-only study.

    Caller must count the primal AND tangent work and verify complete parameter
    locks. Unsupported forward AD must fail; no reverse-mode fallback exists.
    """
    if not Path('/kaggle/input').is_dir():
        raise RuntimeError('Remote own Kaggle execution only; no local neural evaluation')
    import torch
    import torch.nn.functional as F
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
    assert model.config._commit_hash==REVISION and model.config.vocab_size==151936
    assert model.config._attn_implementation=='eager' and not torch.backends.cuda.matmul.allow_tf32
    assert selected_names==['model.layers.7.mlp.down_proj.weight','model.layers.19.mlp.down_proj.weight']
    params=[model.get_parameter(n) for n in selected_names]
    assert all(w.dtype==torch.float32 and list(w.shape)==[896,4864] for w in params)
    assert all(d.dtype==torch.float32 and d.shape==w.shape and d.device==w.device for d,w in zip(direction,params))
    assert len(direction)==len(params)
    base=tuple(w.detach().clone() for w in params)
    pointer_ids=[w.data_ptr() for w in params]
    body_names=[name.removeprefix('model.') for name in selected_names]
    def scalar(*weights):
        hidden=torch.func.functional_call(model.model,dict(zip(body_names,weights)),(),
                    dict(input_ids=input_ids,attention_mask=attention_mask,
                         position_ids=position_ids,use_cache=False),strict=False).last_hidden_state
        loss=(F.cross_entropy(model.lm_head(hidden[batch_indices,token_positions]),labels,
                              reduction='none')*token_weights).sum()
        return loss,loss.log()
    check_clock()
    try:
        with torch.no_grad():
            primal,tangent=torch.func.jvp(scalar,base,tuple(direction),strict=True)
        values=[float(v) for v in (*primal,*tangent)]
        assert all(math.isfinite(v) for v in values) and values[0]>0
        return dict(primal_raw=values[0],primal_log=values[1],forward_raw=values[2],
                    forward_log=values[3],forward_mode_calls=1,
                    tangent_work_must_be_counted_separately=True,
                    reverse_mode_fallback_used=False)
    finally:
        for name,pointer,expected in zip(selected_names,pointer_ids,base):
            actual=model.get_parameter(name)
            assert actual.data_ptr()==pointer and torch.equal(actual.detach(),expected)
        check_clock()
