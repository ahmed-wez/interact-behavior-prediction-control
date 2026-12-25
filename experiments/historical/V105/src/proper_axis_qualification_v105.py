"""UNFROZEN remote qualifications; no real mixed-weight calls are permitted.

Geometry is measured in output space on separate inputs, never inferred from
weight-space rank. All fixed numerical checks are retained, including failures.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from v43_full_selected_overlay_v94 import remote_guard
from proper_axis_storage_v105 import put,account
from proper_axis_forecast_v105 import BASE,State,direction


def proper_states():
    return [BASE]+[State(s,i,h) for s in ('A','B') for i in range(7) for h in (.5,1.)]


def numerics(rt,ids,out):
    remote_guard()
    torch=rt.torch;out=Path(out);out.mkdir(exist_ok=False,parents=True)
    assert len(ids)==8 and all(rt.rows[k]['group']=='world_numerical' for k in ids)
    seqs=[rt.tokens[k] for k in ids];all_traces=[]
    def compare(a,b,kind):
        a,b=a.detach().double(),b.detach().double()
        ix=torch.cat([a.topk(32,1).indices,b.topk(32,1).indices],1)
        err=float((a-b).abs().max());same=torch.equal(a.argmax(1),b.argmax(1))
        return dict(kind=kind,full_vocab_max_abs_error=err,argmax_same=same,
                    indices=ix.cpu().tolist(),a=a.gather(1,ix).cpu().tolist(),
                    b=b.gather(1,ix).cpu().tolist(),passed=err<=2e-4 and same)
    for index,state in enumerate(proper_states()):
        rt.check();rt.activate(state);rt.ledger.phase=f'numerical_state_{index}'
        traces=[]
        with torch.no_grad():
            batch=rt.prefill(seqs)[0]
            singles=torch.stack([rt.prefill([s])[0][0] for s in seqs])
            traces.append(compare(batch,singles,'batch8_single'))
            for k,seq in enumerate(seqs):
                full=list(seq);z,cache,mask,_=rt.prefill([full],True)
                for step in range(3):
                    top=z.argmax(1);full.append(int(top[0]))
                    z,cache,mask=rt.advance(top,cache,mask)
                    traces.append(compare(z,rt.prefill([full])[0],f'cached_full_{k}_{step}'))
                del cache
        assert len(traces)==25
        record=dict(state=[state.site,state.operator,state.scale],traces=traces,
                    passed=all(t['passed'] for t in traces))
        all_traces.append(record);put(out/'state_checks.json',dict(complete=False,states=all_traces))
        assert record['passed'],'Failed proper-state numerics: stop, retain all observations'
    # Cross-receiver derivatives are checked by reverse AD at the SAME proper
    # anchor. FD is confined to the base single axis to avoid mixed-state leaks.
    cross=[];fds=[];projection=torch.zeros((8,151936),device='cuda',dtype=torch.float32)
    projection[:,26884]=1/8;projection[:,5002]=-1/8
    for s in ('A','B'):
        for i in range(7):
            rt.ledger.phase=f'numerical_single_axis_{s}_{i}'
            d=direction(s,i);primal,tangent=rt.jvp(BASE,d,seqs)
            ad=float((tangent.double()*projection.double()).sum())
            for h in (.005,.0025,.00125):
                minus,plus=rt.base_axis_fd(d,seqs,h)
                fd=float((((plus.double()-minus.double())/(2*h))*projection.double()).sum())
                tolerance=.002+.03*abs(ad)
                fds.append(dict(direction=list(d),h=h,ad=ad,fd=fd,absolute_error=abs(fd-ad),
                                tolerance=tolerance,passed=abs(fd-ad)<=tolerance,
                                real_other_axis_zero=True))
                put(out/'derivative_checks.json',dict(complete=False,finite_differences=fds,cross_receiver=cross))
            del primal,tangent,minus,plus
    # All fixed directed pairs, both receiving sites; never choose a favorable
    # endpoint or direction after numerical outcomes.
    import proper_axis_data_v105 as study
    for i,j in rt.pairs:
        for state,d in ((State('A',i,1.),direction('B',j)),(State('B',j,1.),direction('A',i))):
            rt.ledger.phase=f'numerical_cross_{state.site}_{i}_{j}'
            primal,tangent=rt.jvp(state,d,seqs)
            forward=float((tangent.double()*projection.double()).sum())
            reverse,detail=rt.reverse_direction_check(state,d,seqs,projection)
            tolerance=1e-4+.002*max(abs(forward),abs(reverse))
            cross.append(dict(state=[state.site,state.operator,state.scale],direction=list(d),
                              forward=forward,reverse=reverse,absolute_error=abs(forward-reverse),
                              tolerance=tolerance,passed=abs(forward-reverse)<=tolerance,**detail))
            put(out/'derivative_checks.json',dict(complete=False,finite_differences=fds,cross_receiver=cross))
            del primal,tangent
    result=dict(complete=True,case_ids=ids,states=all_traces,finite_differences=fds,cross_receiver=cross,
                all29_states_required=True,all42_FD_radii_required=True,all4_cohort_cross_receivers_required=True,
                passed=all(v['passed'] for v in all_traces+fds+cross),
                sparse_numerical_exports_not_full_vocabulary_reconstruction=True)
    assert len(fds)==42 and len(cross)==4
    put(out/'complete.json',result);return result


def gram_summary(gram):
    gram=np.asarray(gram,dtype=np.float64)
    assert gram.shape==(7,7) and np.isfinite(gram).all()
    assert np.allclose(gram,gram.T,atol=1e-10,rtol=1e-10)
    eigen=np.linalg.eigvalsh((gram+gram.T)*.5)
    assert eigen.min()>=-1e-9*max(1.,float(eigen.max()))
    trace=float(np.trace(gram));square=float(np.square(gram).sum())
    norm=np.sqrt(np.maximum(np.diag(gram),0))
    unit=gram/np.maximum(norm[:,None]*norm[None,:],1e-300)
    centering=np.eye(7)-np.ones((7,7))/7
    centered=centering@gram@centering
    def pr(g):
        den=float(np.square(g).sum())
        return float(np.trace(g))**2/den if den else 0.
    return dict(gram=gram.tolist(),norms=norm.tolist(),eigenvalues=eigen.tolist(),
                participation_ratio=trace*trace/square if square else 0.,
                unit_gram=unit.tolist(),unit_participation_ratio=pr(unit),
                operator_centered_gram=centered.tolist(),operator_centered_participation_ratio=pr(centered))


def geometry(rt,ids,out):
    remote_guard()
    assert len(ids)==48 and all(rt.rows[k]['group']=='operator_geometry' for k in ids)
    out=Path(out);out.mkdir(exist_ok=False,parents=True)
    seqs=[rt.tokens[k] for k in ids];rt.ledger.phase='geometry_base'
    base=rt.value_callback(BASE,seqs)
    assert base.shape==(48,151936) and base.dtype==np.float32
    np.save(out/'base_logits.npy',base,allow_pickle=False)
    results={};files={}
    for s in ('A','B'):
        columns=[];margins=[]
        for i in range(7):
            rt.check();rt.ledger.phase=f'geometry_{s}_{i}'
            value=rt.value_callback(State(s,i,1.),seqs)
            delta=value.astype(np.float64)-base.astype(np.float64)
            # Vocabulary shift is irrelevant to argmax: remove it separately
            # per prompt. Retain full FP32 logits so CPU can recompute exactly.
            centered=delta-delta.mean(axis=1,keepdims=True)
            columns.append(centered.reshape(-1))
            margins.append(delta[:,26884]-delta[:,5002])
            path=out/f'{s}_{i}_logits.npy';np.save(path,value,allow_pickle=False)
            account()
            files[path.name]=dict(bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        matrix=np.stack(columns);margin=np.stack(margins)
        raw=gram_summary(matrix@matrix.T);decision=gram_summary(margin@margin.T)
        results[s]=dict(full_vocab_shift_centered=raw,canonical_margin=decision,
                        qualified=raw['participation_ratio']>=1.2 and decision['participation_ratio']>=1.2)
        del matrix,margin,columns,margins,delta,centered,value
        rt.check();put(out/'geometry.json',dict(complete=False,sites=results))
    path=out/'base_logits.npy';files[path.name]=dict(bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    result=dict(complete=True,case_ids=ids,sites=results,logit_files=files,
                qualified=all(r['qualified'] for r in results.values()),
                output_geometry_not_weight_geometry=True,full_logits_for_independent_CPU_Gram_reconstruction=True,
                two_training_seed_units_not7_independent_models=True)
    put(out/'geometry.json',result);return result
