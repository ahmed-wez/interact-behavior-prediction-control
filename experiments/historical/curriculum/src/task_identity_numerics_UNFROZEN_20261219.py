"""All-condition full-vocabulary/cache qualification; no local neural use.

Comparison exports are lossless reference-plus-XOR. No top-coordinate-only
numerical qualification, favorable condition selection or derivative test.
"""
from pathlib import Path
import hashlib, json
import numpy as np
from v43_full_selected_overlay_v94 import remote_guard

FORCED=((26884,151645,198),(5002,151645,198),(26884,198,151645),
        (5002,198,151645),(26884,151645,271),(5002,151645,271),
        (26884,271,151645),(5002,271,151645))


def comparison(reference, other):
    assert reference.shape==other.shape==(8,151936)
    assert reference.dtype==other.dtype and reference.dtype in (np.dtype('<f4'),np.dtype('<f8'))
    assert np.isfinite(reference).all() and np.isfinite(other).all()
    error=float(np.max(np.abs(reference.astype(np.float64)-other)))
    same=bool(np.array_equal(reference.argmax(1),other.argmax(1)))
    return dict(max_abs=error,argmax_same=same,passed=bool(error<=2e-4 and same))


def export_cell(path, reference, single, uncached=None):
    arrays=dict(reference=reference)
    integer=np.dtype('<u4') if reference.dtype==np.dtype('<f4') else np.dtype('<u8')
    arrays['single_xor']=np.bitwise_xor(reference.view(integer),single.view(integer))
    checks=dict(batch4_vs_native_single=comparison(reference,single))
    if uncached is not None:
        arrays['uncached_xor']=np.bitwise_xor(reference.view(integer),uncached.view(integer))
        checks['cached_vs_uncached_batch4']=comparison(reference,uncached)
    path=Path(path);assert not path.exists()
    np.savez_compressed(path,**arrays)
    return dict(file=path.name,bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                reference_dtype=reference.dtype.str,shape=list(reference.shape),checks=checks,
                passed=all(v['passed'] for v in checks.values()))


def run(rt, ids, folder):
    remote_guard()
    assert len(ids)==len(set(ids))==8
    assert all(rt.rows[k]['group']=='numerical_only' for k in ids)
    folder=Path(folder);assert not folder.exists();folder.mkdir(parents=True)
    torch=rt.torch;results=[]
    if rt._bundle is None:
        assert rt._condition=='unchanged'
    else:
        assert rt._condition in rt._bundle['conditions']
    groups=[ids[:4],ids[4:]]
    batch={};single={}
    with torch.no_grad():
        for group in groups:
            batch[tuple(group)]=rt.prefill_rows(group,cache=True)
        for key in ids:
            single[key]=rt.prefill_rows([key],cache=True,native_width=True)
        for step in range(4):
            rt.check()
            if step:
                for group in groups:
                    old=batch[tuple(group)];positions=[ids.index(k) for k in group]
                    tokens=torch.tensor([FORCED[i][step-1] for i in positions],device='cuda')
                    logits,cache,mask=rt.advance_rows(group,tokens,old[1],old[2])
                    batch[tuple(group)]=(logits,cache,mask,None)
                for i,key in enumerate(ids):
                    old=single[key];tokens=torch.tensor([FORCED[i][step-1]],device='cuda')
                    logits,cache,mask=rt.advance_rows([key],tokens,old[1],old[2])
                    single[key]=(logits,cache,mask,None)
            reference=np.concatenate([batch[tuple(g)][0].detach().cpu().numpy() for g in groups])
            other=np.concatenate([single[k][0].detach().cpu().numpy() for k in ids])
            # Only the first head-bias decision uses float64 postprocessing.
            # Cached continuations are raw FP32; match replay dtype explicitly.
            uncached=None
            if step:
                buffers=[]
                for group in groups:
                    prefix=[list(FORCED[ids.index(k)][:step]) for k in group]
                    logits,_,_,_=rt.prefill_rows(group,prefix,cache=False)
                    if rt._condition=='calibration_only_head_bias':
                        assert np.array_equal(logits.detach().cpu().numpy(),logits.float().double().detach().cpu().numpy())
                        logits=logits.float()
                    buffers.append(logits.detach().cpu().numpy())
                uncached=np.concatenate(buffers)
            cell=export_cell(folder/f'step_{step}.npz',reference,other,uncached)
            cell.update(step=step,case_ids=list(ids),condition=rt._condition,
                        forced_prefixes=[list(v[:step]) for v in FORCED],
                        no_outcome_conditioned_prefix=True,original_prompt_patch_once=True)
            results.append(cell)
            (folder/'checks.json').write_text(json.dumps(dict(complete=step==3,passed=all(v['passed'] for v in results),cells=results),indent=2)+'\n')
            if not cell['passed']:
                return dict(complete=False,passed=False,cells=results)
    return dict(complete=True,passed=True,cells=results,expected_model_calls=46,
                eight_fresh_probes=True,three_cached_steps=True,no_backward_or_training=True)
