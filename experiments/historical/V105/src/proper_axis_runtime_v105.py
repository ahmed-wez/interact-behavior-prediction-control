"""Unfrozen remote-only proper-state oracle; no neural work on import.

All actual public parameters remain fixed. Functional selected-weight arguments
implement the proper axes; real mixed endpoint arguments require a durable
forecast lock. Numerical reverse gradients are checks, never learning updates.
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,math
import numpy as np
from continued_learning_runtime_v96 import Runtime
from v43_full_selected_overlay_v94 import remote_guard
from proper_axis_forecast_v105 import State,BASE,direction,prefix_hash,METHODS
import proper_axis_data_v105 as study
from proper_axis_parents_v105 import NAMES


class AxisRuntime(Runtime):
    def __init__(self,model,tokenizer,data,reference,endpoints,check,ledger,cohort):
        remote_guard()
        assert Path('/kaggle/input').is_dir()
        import torch
        assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
        assert not model.training and all(not p.requires_grad and p.dtype==torch.float32 for p in model.parameters())
        assert model.config._attn_implementation=='eager' and not torch.backends.cuda.matmul.allow_tf32
        assert model.config._commit_hash=='7ae557604adf67be50417f59c2c2f167def9a775'
        study.validate(data);assert len(endpoints)==7
        assert type(cohort) is int and cohort in study.COHORTS
        self.cohort=cohort;self.pairs=study.COHORTS[cohort]
        self.torch,self.actual_model,self.tok=torch,model,tokenizer
        self.check,self.ledger,self.batch_size=check,ledger,8
        self.rows={r['case_id']:r for rr in data['groups'].values() for r in rr}
        self.tokens={k:tokenizer.encode(r['prompt'],add_special_tokens=False) for k,r in self.rows.items()}
        self.targets={k:tokenizer.encode(r['target'],add_special_tokens=False)+[151645] for k,r in self.rows.items()}
        assert len(self.rows)==120 and len({tuple(v) for v in self.tokens.values()})==120
        assert all(len(v)==2 and v[0] in (26884,5002) for v in self.targets.values())
        self.eos,self.pad={151643,151645},tokenizer.pad_token_id
        assert self.pad is not None
        self.reference=tuple(torch.from_numpy(reference[n]).to('cuda').detach() for n in NAMES)
        self.endpoints=[tuple(torch.from_numpy(e[n]).to('cuda').detach() for n in NAMES) for e in endpoints]
        self.deltas=[tuple((e.double()-r.double()).float() for e,r in zip(pair,self.reference)) for pair in self.endpoints]
        self.zeros=tuple(torch.zeros_like(w) for w in self.reference)
        self.halves={}
        self.active_state=BASE;self.active_weights=self.reference
        self.locked=False;self.forecast_lock=None;self.joint_forward_calls=0
        self.primitive_trace=[]
        self.model=SimpleNamespace(model=self.body,lm_head=model.lm_head,
            config=model.config,generation_config=model.generation_config)
        self.body_names=[n.removeprefix('model.') for n in NAMES]

    def tensor_integrity(self):
        """Hash fixed oracle arguments independently of the public parameters."""
        def hashed(values):
            h=hashlib.sha256()
            for name,value in zip(NAMES,values):
                assert value.dtype==self.torch.float32 and not value.requires_grad
                assert self.torch.isfinite(value).all()
                h.update(name.encode()+b'\0');h.update(value.detach().cpu().numpy().tobytes())
            return h.hexdigest()
        # Materialize all declared midpoints before the first integrity lock.
        for s in ('A','B'):
            for i in range(7):self.weights(State(s,i,.5))
        return dict(reference=hashed(self.reference),endpoints=[hashed(v) for v in self.endpoints],
                    directions=[hashed(v) for v in self.deltas],
                    half_axes={f'{s}_{i}':hashed(self.weights(State(s,i,.5))) for s in ('A','B') for i in range(7)},
                    endpoint_exact_midpoint_FP64_mean_rounded_once=True,
                    JVP_directions_FP64_endpoint_minus_reference_rounded_once=True,
                    no_actual_model_parameter_gradients=all(p.grad is None for p in self.actual_model.parameters()))

    def weights(self,state):
        assert isinstance(state,State)
        if state==BASE:return self.reference
        assert state.operator in range(7)
        site=0 if state.site=='A' else 1
        values=list(self.reference)
        if state.scale==1.:values[site]=self.endpoints[state.operator][site]
        else:
            key=state.site,state.operator
            if key not in self.halves:
                self.halves[key]=((self.reference[site].double()+self.endpoints[state.operator][site].double())*.5).float()
            values[site]=self.halves[key]
        return tuple(values)

    def tangent_weights(self,d):
        assert direction(*d)==d and d[1] in range(7)
        values=list(self.zeros);site=0 if d[0]=='A' else 1
        values[site]=self.deltas[d[1]][site]
        return tuple(values)

    def activate(self,state):
        assert not self.locked, 'No new proper-outcome acquisition after forecast lock'
        self.active_weights=self.weights(state);self.active_state=state

    def body(self,*args,**kwargs):
        if not isinstance(self.active_state,State):
            assert self.locked and self.forecast_lock is not None
            self.joint_forward_calls+=1
        return self.torch.func.functional_call(self.actual_model.model,
            dict(zip(self.body_names,self.active_weights)),args,kwargs,strict=False)

    def _direct(self,weights,seqs,tangent=False):
        self.check();x,mask,pos=self.encode(seqs)
        self.ledger.forward(len(seqs),x.shape[1],sum(map(len,seqs)),len(seqs),tangent=tangent)
        h=self.torch.func.functional_call(self.actual_model.model,dict(zip(self.body_names,weights)),(),
            dict(input_ids=x,attention_mask=mask,position_ids=pos,use_cache=False),strict=False).last_hidden_state
        return self.actual_model.lm_head(h[:,-1])

    def _trace(self,kind,state,d,seqs):
        self.primitive_trace.append(dict(kind=kind,phase=self.ledger.phase,
            state=[state.site,state.operator,state.scale],direction=list(d) if d else None,
            prefix_sha256=[prefix_hash(p) for p in seqs],prefix_lengths=list(map(len,seqs)),
            real_weight_state_is_proper=True))

    def value_callback(self,state,prefixes):
        assert not self.locked
        self.activate(state);result=[]
        with self.torch.no_grad():
            for offset in range(0,len(prefixes),8):
                pp=prefixes[offset:offset+8]
                self._trace('value',state,None,pp)
                result.append(self.prefill(pp,False)[0].detach().cpu().numpy())
                self.check()
        return np.concatenate(result)

    def jvp(self,state,d,seqs):
        assert not self.locked and 1<=len(seqs)<=8
        weights=self.weights(state);tangents=self.tangent_weights(d)
        self._trace('JVP',state,d,seqs)
        with self.torch.no_grad():
            primal,tangent=self.torch.func.jvp(lambda *w:self._direct(w,seqs,True),
                tuple(w.detach() for w in weights),tangents,strict=True)
        self.check()
        assert primal.shape==tangent.shape==(len(seqs),151936)
        assert self.torch.isfinite(primal).all() and self.torch.isfinite(tangent).all()
        return primal,tangent

    def jvp_callback(self,state,d,prefixes):
        values=[];derivatives=[]
        for offset in range(0,len(prefixes),8):
            primal,tangent=self.jvp(state,d,prefixes[offset:offset+8])
            values.append(primal.detach().cpu().numpy());derivatives.append(tangent.detach().cpu().numpy())
        return np.concatenate(values),np.concatenate(derivatives)

    def reverse_direction_check(self,state,d,seqs,projection):
        assert not self.locked and 1<=len(seqs)<=8
        torch=self.torch;w=tuple(v.detach().clone().requires_grad_(True) for v in self.weights(state))
        tangents=self.tangent_weights(d)
        assert projection.shape==(len(seqs),151936) and projection.dtype==torch.float32
        self._trace('reverse_numeric_only',state,d,seqs)
        with torch.enable_grad():
            z=self._direct(w,seqs)
            scalar=(z*projection).sum()
            gradients=torch.autograd.grad(scalar,w,allow_unused=False)
        self.ledger.record(backward_calls=1)
        raw=sum(float((g.double()*v.double()).sum()) for g,v in zip(gradients,tangents))
        self.check();assert math.isfinite(raw)
        assert all(p.grad is None for p in self.actual_model.parameters())
        return raw,dict(reverse_dot=raw,gradient_l2=math.sqrt(sum(float(g.double().square().sum()) for g in gradients)),
            no_actual_parameter_grads_or_updates=True)

    def base_axis_fd(self,d,seqs,h):
        """FD endpoints stay on ONE proper axis, never cross a receiver anchor."""
        assert not self.locked and h in (.005,.0025,.00125)
        torch=self.torch;site=0 if d[0]=='A' else 1
        tangent=self.tangent_weights(d)[site]
        pair=[]
        with torch.no_grad():
            for sign in (-1,1):
                params=list(self.reference)
                params[site]=(params[site].double()+sign*h*tangent.double()).float()
                assert params[1-site] is self.reference[1-site]
                self.primitive_trace.append(dict(kind='single_axis_FD_numeric_only',direction=list(d),
                    coefficient=sign*h,other_real_axis_coefficient=0.,phase=self.ledger.phase,
                    prefix_sha256=[prefix_hash(p) for p in seqs],prefix_lengths=list(map(len,seqs))))
                pair.append(self._direct(tuple(params),seqs).detach())
        self.check();return pair[0],pair[1]

    def lock(self,path):
        assert not self.locked and self.joint_forward_calls==0
        path=Path(path);manifest=json.loads(path.read_text())
        assert manifest['complete'] and manifest['methods']==list(METHODS)
        assert manifest['cohort']==self.cohort and manifest['pairs']==[list(p) for p in self.pairs]
        assert manifest['case_ids']==[k for k,r in self.rows.items() if r['group']=='confirmation']
        assert manifest['full_answer_forecasts']==len(METHODS)*len(self.pairs)*64
        assert manifest['real_mixed_weight_queries_before_lock']==0
        relative=Path(manifest['forecast_file'])
        assert not relative.is_absolute() and '..' not in relative.parts
        forecast_file=path.parent/relative
        assert not forecast_file.is_symlink() and forecast_file.resolve().is_relative_to(path.parent.resolve())
        assert 0<forecast_file.stat().st_size<=256*1024**2
        with forecast_file.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==manifest['forecast_file_sha256']
        forecasts=json.loads(forecast_file.read_text())
        assert set(forecasts)==set(manifest['methods'])
        pair_labels={f'{i}_{j}' for i,j in self.pairs}
        for method,pairs in forecasts.items():
            assert set(pairs)==pair_labels
            for label,records in pairs.items():
                assert [r['case_id'] for r in records]==manifest['case_ids']
                for r in records:
                    tokens=r['tokens'];trace=r['mathematical_traces']
                    assert 1<=len(tokens)<=32 and len(trace)==len(tokens)
                    assert all(type(t) is int and 0<=t<151936 for t in tokens)
                    done=tokens[-1] in self.eos
                    assert r['ended_with_eos']==done and r['capped_without_eos']==(not done)
                    assert done or len(tokens)==32
                    assert not any(t in self.eos for t in tokens[:-1])
                    prefix=list(self.tokens[r['case_id']])
                    for step,(token,t) in enumerate(zip(tokens,trace)):
                        assert t['step']==step and t['top_token']==token and t['prefix_sha256']==prefix_hash(prefix)
                        prefix.append(token)
        self.forecast_lock=hashlib.sha256(path.read_bytes()).hexdigest();self.locked=True
        return self.forecast_lock

    def activate_joint(self,i,j):
        assert self.locked and self.forecast_lock and (i,j) in self.pairs
        self.active_state=('joint',i,j)
        self.active_weights=(self.endpoints[i][0],self.endpoints[j][1])
