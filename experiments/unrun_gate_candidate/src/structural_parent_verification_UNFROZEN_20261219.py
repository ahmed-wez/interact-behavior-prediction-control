"""Remote-only numerical/teacher/relative-FD prerequisites for parent training.

All five radii/raw+log criteria retained, no radius selection or fallback.
Only the NEW predeclared relative-loss physical direction differs from V102.
"""
from pathlib import Path
import hashlib,json,math
import numpy as np
from v43_full_selected_overlay_v94 import remote_guard
from task_identity_numerics_UNFROZEN_20261219 import FORCED,export_cell
from structural_parent_runtime_UNFROZEN_20261219 import NAMES
import relative_parent_gradient_contract_UNFROZEN_20261219 as contract
import prospective_derivative_validation as geometry

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,value):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def numerics(rt,ids,folder):
    remote_guard();torch=rt.torch
    assert len(ids)==len(set(ids))==8 and all(rt.rows[k]['group']=='numerical_only' for k in ids)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);results=[];groups=[ids[:4],ids[4:]]
    with torch.no_grad():
        batch={tuple(g):rt.prefill_rows(g,cache=True) for g in groups}
        single={k:rt.prefill_rows([k],cache=True,native_width=True) for k in ids}
        for step in range(4):
            if step:
                for g in groups:
                    old=batch[tuple(g)];top=torch.tensor([FORCED[ids.index(k)][step-1] for k in g],device='cuda')
                    z,cache,mask=rt.advance_rows(g,top,old[1],old[2]);batch[tuple(g)]=(z,cache,mask,None)
                for k in ids:
                    old=single[k];top=torch.tensor([FORCED[ids.index(k)][step-1]],device='cuda')
                    z,cache,mask=rt.advance_rows([k],top,old[1],old[2]);single[k]=(z,cache,mask,None)
            a=np.concatenate([batch[tuple(g)][0].detach().cpu().numpy() for g in groups])
            b=np.concatenate([single[k][0].detach().cpu().numpy() for k in ids]);uncached=None
            if step:
                uncached=np.concatenate([rt.prefill_rows(g,[list(FORCED[ids.index(k)][:step]) for k in g])[0].detach().cpu().numpy() for g in groups])
            cell=export_cell(folder/f'step_{step}.npz',a,b,uncached)
            cell.update(step=step,state=rt.state,case_ids=list(ids),forced_prefixes=[list(s[:step]) for s in FORCED],no_activation_patch=True)
            results.append(cell);result=dict(complete=step==3,passed=all(v['passed'] for v in results),cells=results,expected_model_calls=46)
            put(folder/'checks.json',result)
            if not cell['passed']:return result
    return result

def teacher_check(rt,ids,folder):
    remote_guard();folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    torch=rt.torch;torch.cuda.reset_peak_memory_stats()
    loss,micro,z,records=rt.gradients(ids,native=False)
    native_loss,native,other,single_records=rt.gradients(ids,native=True)
    assert z.shape==other.shape==(32,151936) and z.dtype==other.dtype==np.float32
    assert all(np.isfinite(v).all() for v in [z,other,*micro,*native])
    error=float(np.max(np.abs(z.astype(np.float64)-other)));same=bool(np.array_equal(z.argmax(1),other.argmax(1)))
    difference=sum(float(np.sum((a.astype(np.float64)-b)**2)) for a,b in zip(micro,native))
    norm=sum(float(np.sum(b*b)) for b in native)
    maximum=max(float(np.max(np.abs(a.astype(np.float64)-b))) for a,b in zip(micro,native))
    relative=math.sqrt(difference/max(norm,1e-30))
    arrays=dict(micro_logits=z,native_logits_xor=np.bitwise_xor(z.view(np.uint32),other.view(np.uint32)))
    for i,(a,b) in enumerate(zip(micro,native)):arrays['micro_gradient_'+str(i)]=a;arrays['native_gradient_'+str(i)]=b
    path=folder/'teacher_arrays.npz';np.savez_compressed(path,**arrays)
    peak=int(torch.cuda.max_memory_allocated());total=int(torch.cuda.get_device_properties(0).total_memory)
    result=dict(complete=True,state=rt.state,case_ids=list(ids),loss=loss,native_loss=native_loss,
        maximum_full_vocab_logit_error=error,argmax_same=same,maximum_absolute_gradient_error=maximum,
        relative_L2_gradient_error=relative,native_gradient_L2=math.sqrt(norm),
        micro_records=records,native_records=single_records,global_token_weight=1/16,
        full_batch_rows=16,maximum_physical_batch=4,native_comparison_batch=1,
        loss_pass=abs(loss-native_loss)<=2e-4,gradient_pass=maximum<=2e-4 and relative<=5e-4,
        logits_pass=error<=2e-4 and same,memory_pass=peak<=total-2*1024**3,peak_allocated_bytes=peak,total_device_bytes=total,
        arrays_file=path.name,arrays_bytes=path.stat().st_size,arrays_sha256=sha(path),
        no_updates_during_teacher_verification=True)
    result['passed']=all(result[k] for k in ('loss_pass','gradient_pass','logits_pass','memory_pass'))
    put(folder/'teacher_check.json',result)
    return result,micro,loss

def derivatives(rt,ids,folder,seed,gradients,loss):
    remote_guard();folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    torch=rt.torch;params=[rt.model.get_parameter(n) for n in NAMES]
    assert all(not w.requires_grad and w.grad is None for w in params)
    base=[w.detach().cpu().numpy().copy() for w in params]
    original=geometry.array_sha(base);np.savez(folder/'parameter_state.npz',**dict(zip(NAMES,base)))
    directions,signs,metadata=contract.make(gradients,loss,seed)
    np.save(folder/'direction_signs.npy',signs)
    record=dict(complete=False,passed=False,state=rt.state,case_ids=list(ids),base_parameter_array_sha256=original,
        parameter_state_file='parameter_state.npz',parameter_state_sha256=sha(folder/'parameter_state.npz'),
        direction_signs_sha256=sha(folder/'direction_signs.npy'),relative_direction_metadata=metadata,
        reverse_gradients_from_independent_teacher_check=True,unperturbed_raw_loss=loss,directions=[])
    def restore():
        with torch.no_grad():
            for w,a in zip(params,base):w.copy_(torch.from_numpy(a).to(w.device))
        assert geometry.array_sha([w.detach().cpu().numpy() for w in params])==original
    def objective():
        value=0.
        with torch.no_grad():
            for k in range(0,16,4):value+=float(rt.teacher_micro(ids[k:k+4],ids,'derivative')[0])
        return value
    try:
        for number,direction in enumerate(directions):
            tangent=rt.jvp(ids,direction)
            reverse=sum(float(np.sum(g.astype(np.float64)*d.astype(np.float64))) for g,d in zip(gradients,direction))
            pairs=[];paths=[]
            for h in contract.RADII:
                paths.append(geometry.endpoint_geometry(base,gradients,direction,h));values={}
                for label,sign in [('plus',1),('minus',-1)]:
                    with torch.no_grad():
                        for w,a,d in zip(params,base,direction):w.copy_(torch.from_numpy((a.astype(np.float64)+sign*h*d.astype(np.float64)).astype(np.float32)).to(w.device))
                    expected=paths[-1][label+'_parameter_sha256']
                    assert geometry.array_sha([w.detach().cpu().numpy() for w in params])==expected
                    values[label]=objective()
                restore();pairs.append(dict(h=h,**values))
            result=contract.assess(loss,reverse,tangent['forward_raw'],tangent['forward_log'],tangent['primal_raw'],pairs)
            record['directions'].append(dict(number=number,reverse_raw=reverse,**tangent,pairs=pairs,endpoint_paths=paths,assessment=result))
            put(folder/'derivative_records.json',record)
        repeated=objective();restored=abs(repeated-loss)<=2e-6+1e-4*loss
        record.update(complete=True,passed=bool(restored and all(d['assessment']['passed'] for d in record['directions'])),
            repeated_unperturbed_loss=repeated,restoration_loss_pass=restored)
        return record
    finally:
        restore();put(folder/'derivative_records.json',record)
