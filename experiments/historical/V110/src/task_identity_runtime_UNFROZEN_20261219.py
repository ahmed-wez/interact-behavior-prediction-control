"""Remote-only fixed-weight causal runtime; NOT a qualified neural study.

No training, gradients or local model operations. The patch is applied exactly
once at the original prompt boundary, including during uncached replay of a
fixed continuation. Cached advances are never patched again.
"""
from contextlib import contextmanager
import hashlib, json
from v43_full_selected_overlay_v94 import remote_guard, REVISION
from continued_learning_runtime_v96 import Runtime as Generation, Ledger
from task_identity_controls_UNFROZEN_20261219 import PrefillContract, operation
import task_identity_factorial_UNFROZEN_20261219 as design


def token_sha(sequences):
    return hashlib.sha256(json.dumps(sequences,separators=(',',':')).encode()).hexdigest()


class Runtime(Generation):
    def __init__(self, model, tokenizer, data, check, ledger):
        remote_guard()  # BEFORE importing a backend or inspecting a model.
        import torch
        assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
        assert not model.training and all(p.dtype==torch.float32 and not p.requires_grad for p in model.parameters())
        c=model.config
        assert c._commit_hash==REVISION and c.model_type=='qwen2' and c._attn_implementation=='eager'
        assert (c.hidden_size,c.intermediate_size,c.num_hidden_layers,c.num_attention_heads,c.num_key_value_heads,c.vocab_size)==(896,4864,24,14,2,151936)
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        design.validate(data)
        self.torch=torch;self.model=model;self.tok=tokenizer;self.check=check;self.ledger=ledger
        self.batch_size=4;self.eos={151643,151645};self.pad=tokenizer.pad_token_id
        assert self.pad is not None
        self.rows={r['case_id']:dict(r,group=group) for group,rr in data['groups'].items() for r in rr}
        assert len(self.rows)==456
        self.tokens={k:tokenizer.encode(r['prompt'],add_special_tokens=False) for k,r in self.rows.items()}
        self.targets={k:tokenizer.encode(r['target'],add_special_tokens=False)+[151645] for k,r in self.rows.items()}
        assert all(len(t)==2 and t[0] in (26884,5002) for t in self.targets.values())
        assert tokenizer.encode('Closed',add_special_tokens=False)==[26884]
        assert tokenizer.encode('Open',add_special_tokens=False)==[5002]
        self.lookup={tuple(v):k for k,v in self.tokens.items()}
        assert len(self.lookup)==len(self.tokens)
        self.width=max(map(len,self.tokens.values()))
        self._encode_width=None;self._condition='unchanged';self._bundle=None
        self.contract=PrefillContract();self._capturing=False;self._last_capture=None
        self.trace=[];self.patch_trace=[];self.patch_arrays={};self._ids=[]
        self.current_state='public';self.fit_lock_sha256=None
        self.hook=model.model.layers[19].register_forward_hook(self._hook)

    @contextmanager
    def condition(self, name, bundle=None):
        assert name in design.CONDITIONS and not self.contract.active
        assert self._condition=='unchanged' and self._bundle is None
        assert (name=='unchanged') or (bundle is not None and bundle['conditions']==list(design.CONDITIONS))
        self._condition=name;self._bundle=bundle
        try:
            yield
        finally:
            assert not self.contract.active
            self._condition='unchanged';self._bundle=None

    def encode(self, seqs):
        torch=self.torch
        width=max(map(len,seqs)) if self._encode_width is None else self._encode_width
        assert len(seqs)<=4 and width>=max(map(len,seqs))
        x=torch.full((len(seqs),width),self.pad,device='cuda',dtype=torch.long)
        mask=torch.zeros_like(x)
        for i,seq in enumerate(seqs):
            x[i,-len(seq):]=torch.tensor(seq,device='cuda');mask[i,-len(seq):]=1
        return x,mask,(mask.cumsum(1)-1).clamp_min(0)

    def _hook(self, module, args, output):
        torch=self.torch
        if not self.contract.active:
            # Every cached advance passes here unmodified; no reapplication.
            assert output.ndim==3 and output.shape[1]==1
            return output
        assert torch.is_tensor(output) and output.dtype==torch.float32
        positions=self.contract.invoke(output.shape)
        batch=torch.arange(len(self._ids),device=output.device)
        columns=torch.tensor(positions,device=output.device)
        before=output[batch,columns]
        if self._capturing:
            assert self._condition=='unchanged' and self._bundle is None
            assert all(self.rows[k]['group'].startswith('donor_') for k in self._ids)
            self._last_capture=before.detach().cpu().numpy()
        changed=None;norms=[]
        for i,key in enumerate(self._ids):
            if self._condition in ('unchanged','calibration_only_head_bias'):
                mode,vector='none',None
            else:
                mode,vector=operation(self._bundle,self._condition,self.rows[key]['task'])
            if mode=='none':
                norms.append(dict(case_id=key,mode=mode,applied_norm=0.))
                continue
            if changed is None:
                changed=output.clone()
            v=torch.tensor(vector,device=output.device,dtype=torch.float32)
            target=before[i]+v if mode=='add' else v
            changed[i,columns[i]]=target
            delta=(target.double()-before[i].double())
            applied=float(torch.linalg.vector_norm(delta).cpu())
            spec=dict(case_id=key,mode=mode,applied_norm=applied,
                      before_norm=float(torch.linalg.vector_norm(before[i].double()).cpu()))
            if mode=='add':
                nominal=float(torch.linalg.vector_norm(v.double()).cpu())
                spec.update(nominal_norm=nominal,norm_error=abs(applied-nominal))
                assert abs(applied-nominal)<=2e-5+1e-4*nominal
            norms.append(spec)
        array_key=f'b{len(self.patch_trace):04d}'
        after=before if changed is None else changed[batch,columns]
        self.patch_arrays[array_key+'_before']=before.detach().cpu().numpy()
        self.patch_arrays[array_key+'_after']=after.detach().cpu().numpy()
        self.patch_trace.append(dict(condition=self._condition,case_ids=list(self._ids),positions=positions,
            width=output.shape[1],prefill_only=True,norms=norms,array_key=array_key,
            state=self.current_state,phase=self.ledger.phase,fit_lock_sha256=self.fit_lock_sha256))
        return output if changed is None else changed

    def prefill_rows(self, ids, prefixes=None, cache=False, native_width=False):
        self.check();torch=self.torch
        assert ids and len(ids)<=4 and len(set(ids))==len(ids) and set(ids)<=set(self.rows)
        prefixes=[[] for _ in ids] if prefixes is None else prefixes
        assert len(prefixes)==len(ids) and all(all(type(t) is int and 0<=t<151936 for t in p) for p in prefixes)
        seqs=[self.tokens[k]+p for k,p in zip(ids,prefixes)]
        width=max(map(len,seqs)) if native_width else self.width+max(map(len,prefixes))
        self._ids=list(ids);self._encode_width=width
        self.contract.arm(ids,[len(self.tokens[k]) for k in ids],list(map(len,prefixes)),width)
        try:
            x,mask,pos=self.encode(seqs)
            self.ledger.forward(len(ids),width,sum(map(len,seqs)),len(ids))
            result=self.model.model(x,attention_mask=mask,position_ids=pos,use_cache=cache)
            self.contract.finish()
            hidden=result.last_hidden_state[:,-1]
            logits=self.model.lm_head(hidden)
            assert logits.dtype==torch.float32 and logits.shape==(len(ids),151936)
            # The output-calibration baseline is explicitly float64 score
            # postprocessing of an FP32 neural forward; no extra model call.
            if self._condition=='calibration_only_head_bias':
                logits=logits.double()
                first_rows=[i for i,p in enumerate(prefixes) if not p]
                for i in first_rows:
                    task=self.rows[ids[i]]['task']
                    bias=0. if task=='world' else self._bundle['head_bias']['by_task'][task]['bias']
                    logits[i,26884]+=bias/2;logits[i,5002]-=bias/2
            self.trace.append(dict(kind='prefill',phase=self.ledger.phase,condition=self._condition,
                case_ids=list(ids),suffixes=prefixes,width=width,native_width=native_width,
                tokens_sha256=token_sha(seqs),cache=cache,patch_positions=list(self.contract.positions),
                state=self.current_state,fit_lock_sha256=self.fit_lock_sha256,
                first_decision_bias_applied=[self._condition=='calibration_only_head_bias' and not p for p in prefixes],
                calibration_postprocessing_float64=self._condition=='calibration_only_head_bias'))
            return logits,result.past_key_values,mask,hidden
        except BaseException:
            self.contract.abort()
            raise
        finally:
            self._encode_width=None

    def prefill(self, seqs, cache=False):
        ids=[self.lookup[tuple(v)] for v in seqs]
        return self.prefill_rows(ids,cache=cache)

    def advance(self, top, cache, mask):
        assert not self.contract.active
        assert len(top)==len(self._ids)
        before=len(self.patch_trace)
        result=super().advance(top,cache,mask)
        assert len(self.patch_trace)==before
        self.trace.append(dict(kind='cached_advance',phase=self.ledger.phase,condition=self._condition,
            case_ids=list(self._ids),input_tokens=top.detach().cpu().tolist(),mask_before=mask.sum(1).cpu().tolist(),
            state=self.current_state,fit_lock_sha256=self.fit_lock_sha256,
            width=1,patch_reapplied=False,head_bias_applied=False))
        return result

    def advance_rows(self, ids, top, cache, mask):
        assert len(ids)==len(top) and len(set(ids))==len(ids) and set(ids)<=set(self.rows)
        self._ids=list(ids)
        return self.advance(top,cache,mask)

    def capture_donors(self, ids):
        import numpy as np
        assert self._condition=='unchanged' and self._bundle is None and not self._capturing
        assert all(self.rows[k]['group'].startswith('donor_') for k in ids)
        x=[];z=[]
        self._capturing=True
        try:
            with self.torch.no_grad():
                for start in range(0,len(ids),4):
                    batch=ids[start:start+4];self._last_capture=None
                    logits,_,_,_=self.prefill_rows(batch,cache=False)
                    assert self._last_capture is not None and self._last_capture.shape==(len(batch),896)
                    x.append(self._last_capture);z.append(logits.detach().cpu().numpy())
            return np.concatenate(x),np.concatenate(z)
        finally:
            self._capturing=False;self._last_capture=None

    def generate(self, ids, capture=None):
        assert capture is None
        assert all(self.rows[k]['group'].startswith('recipient_') for k in ids)
        records,batches,features=super().generate(ids,capture=None)
        for batch in batches:
            batch['maximum_unpadded_prompt_width']=batch['prompt_width']
            batch['prompt_width']=self.width
            batch['whole_panel_padding']=True
        return records,batches,features

    def close(self):
        assert not self.contract.active and not self._capturing
        self.hook.remove()
