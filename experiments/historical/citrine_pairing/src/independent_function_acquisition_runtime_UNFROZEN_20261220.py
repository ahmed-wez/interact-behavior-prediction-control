"""UNFROZEN remote-only acquisition primitives; not a runnable study.

No local model/backend. F64 CE, task-balanced GLOBAL weights, 16 teachers in
physical B4 microbatches. Fixed full-prefix instrumentation precedes JVP.
Collector/auditor/fixtures/budget/freeze are still required.
"""
from pathlib import Path
from contextlib import contextmanager
import hashlib,json
import numpy as np
from v43_full_selected_overlay_v94 import remote_guard,REVISION
from continued_learning_runtime_v96 import Ledger,Runtime as GenerationRuntime
import independent_function_acquisition_UNFROZEN_20261220 as study

NAMES=('model.layers.7.mlp.down_proj.weight','model.layers.19.mlp.down_proj.weight')

def array_sha(a):return hashlib.sha256(a.tobytes()).hexdigest()

class Runtime:
    def __init__(self,model,tokenizer,data,check,ledger):
        remote_guard()
        assert Path('/kaggle/input').is_dir()
        import torch
        assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
        assert not model.training and all(w.dtype==torch.float32 and not w.requires_grad for w in model.parameters())
        c=model.config
        assert c._commit_hash==REVISION and c._attn_implementation=='eager'
        assert c.model_type=='qwen2' and (c.hidden_size,c.intermediate_size,c.num_hidden_layers,c.num_attention_heads,c.num_key_value_heads,c.vocab_size)==(896,4864,24,14,2,151936)
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        study.validate(data)
        self.model,self.tok,self.data,self.check,self.ledger=model,tokenizer,data,check,ledger
        self.torch=torch;self.pad=tokenizer.pad_token_id;assert self.pad==151643
        self.eos={151643,151645};self.batch_size=4
        eos=model.generation_config.eos_token_id
        assert set(eos if isinstance(eos,list) else [eos])|{tokenizer.eos_token_id}==self.eos
        self.rows={r['case_id']:r for rr in data['groups'].values() for r in rr}
        self.tokens={k:tokenizer.encode(r['prompt'],add_special_tokens=False) for k,r in self.rows.items()}
        self.targets={k:tokenizer.encode(r['target'],add_special_tokens=False)+[151645] for k,r in self.rows.items()}
        assert all(v in ([26884,151645],[5002,151645]) for v in self.targets.values())
        self.width=max(map(len,self.tokens.values()));self.trace=[];self.state=0;self.purpose=None;self._decode_ids=None
        self.prompt_lookup={tuple(v):k for k,v in self.tokens.items()};assert len(self.prompt_lookup)==len(self.rows)

    @contextmanager
    def operation(self,purpose):
        assert self.purpose is None and purpose
        self.purpose=purpose
        try:yield
        finally:self.purpose=None;self._decode_ids=None

    def encode(self,seqs,width):
        torch=self.torch
        assert 1<=len(seqs)<=4 and width>=max(map(len,seqs))
        x=torch.full((len(seqs),width),self.pad,device='cuda',dtype=torch.long);mask=torch.zeros_like(x)
        for i,seq in enumerate(seqs):
            x[i,-len(seq):]=torch.tensor(seq,device='cuda');mask[i,-len(seq):]=1
        return x,mask,(mask.cumsum(1)-1).clamp_min(0)

    def description(self,kind,ids,seqs,encoded,positions,tangent=False,metadata=None):
        self.check();assert self.purpose and 1<=len(ids)<=4 and set(ids)<=set(self.rows)
        x,mask,pos=encoded
        # All storage access happens BEFORE a forward-mode transformation.
        return dict(kind=kind,state=self.state,purpose=self.purpose,phase=self.ledger.phase,
            case_ids=list(ids),width=x.shape[1],prefix_lengths=list(map(len,seqs)),head_positions=positions,tangent=tangent,
            input_tensor_sha256=[array_sha(t.detach().cpu().numpy()) for t in encoded],metadata=metadata)

    def commit(self,record):
        self.check()
        self.ledger.forward(len(record['case_ids']),record['width'],sum(record['prefix_lengths']),record['head_positions'],tangent=record['tangent'])
        self.trace.append(record)

    def record(self,kind,ids,seqs,encoded,positions,tangent=False,metadata=None):
        self.commit(self.description(kind,ids,seqs,encoded,positions,tangent,metadata))

    def prefill_rows(self,ids,suffixes=None,cache=False,native_width=False):
        assert len(ids)==len(set(ids)) and 1<=len(ids)<=4
        suffixes=[[] for _ in ids] if suffixes is None else suffixes
        assert len(suffixes)==len(ids) and len({len(s) for s in suffixes})==1
        seqs=[self.tokens[k]+list(s) for k,s in zip(ids,suffixes)]
        width=max(map(len,seqs)) if native_width else self.width+len(suffixes[0])
        encoded=self.encode(seqs,width);x,mask,pos=encoded
        self.record('prefill',ids,seqs,encoded,len(ids),metadata=dict(native_width=native_width,suffixes=suffixes,cache=cache))
        value=self.model.model(x,attention_mask=mask,position_ids=pos,use_cache=cache)
        h=value.last_hidden_state[:,-1];self._decode_ids=list(ids)
        return self.model.lm_head(h),value.past_key_values,mask,h

    def prefill(self,seqs,cache=False):
        ids=[self.prompt_lookup[tuple(s)] for s in seqs]
        return self.prefill_rows(ids,cache=cache)

    def advance_rows(self,ids,top,cache,mask):
        torch=self.torch;assert 1<=len(ids)<=4 and len(top)==len(ids)
        x=top[:,None];pos=mask.sum(1)[:,None]
        oldwidth=mask.shape[1];mask=torch.cat([mask,torch.ones((len(top),1),device='cuda',dtype=mask.dtype)],1)
        self.record('cached_advance',ids,[[int(t)] for t in top.detach().cpu().tolist()],(x,mask,pos),len(ids),metadata=dict(previous_mask_width=oldwidth))
        value=self.model.model(x,attention_mask=mask,position_ids=pos,past_key_values=cache,use_cache=True)
        self._decode_ids=list(ids)
        return self.model.lm_head(value.last_hidden_state[:,-1]),value.past_key_values,mask

    def advance(self,top,cache,mask):
        assert self._decode_ids is not None
        return self.advance_rows(self._decode_ids,top,cache,mask)

    def generate(self,ids,capture=None):
        assert capture is None and self.purpose and all(self.rows[k]['group'] in ('proper_confirmation',) for k in ids)
        records,batches,features=GenerationRuntime.generate(self,ids)
        for batch in batches:
            batch['maximum_unpadded_prompt_width']=batch['prompt_width']
            batch['prompt_width']=self.width;batch['fixed_whole_panel_padding']=True
        return records,batches,features

    def teacher_prepare(self,ids,full_ids,purpose,native=False):
        full_weights=study.teacher_ids(self.rows,full_ids,purpose)
        assert ids and len(ids)<=4 and len(ids)==len(set(ids)) and set(ids)<=set(full_ids)
        torch=self.torch;seqs=[self.tokens[k]+self.targets[k][:-1] for k in ids]
        width=max(map(len,seqs)) if native else self.width+1
        encoded=self.encode(seqs,width);bi=[];pi=[];labels=[]
        for i,k in enumerate(ids):
            end=width-1
            for offset,token in enumerate(self.targets[k]):bi.append(i);pi.append(end-1+offset);labels.append(token)
        return dict(ids=list(ids),full_ids=list(full_ids),purpose=purpose,native=native,seqs=seqs,encoded=encoded,
            batch_indices=torch.tensor(bi,device='cuda'),positions=torch.tensor(pi,device='cuda'),
            labels=torch.tensor(labels,device='cuda'),weight=torch.tensor([full_weights[2*full_ids.index(k)+j] for k in ids for j in (0,1)],device='cuda',dtype=torch.float64))

    def teacher_compute(self,prepared,weights=None):
        torch=self.torch;x,mask,pos=prepared['encoded']
        if weights is None:
            hidden=self.model.model(x,attention_mask=mask,position_ids=pos,use_cache=False).last_hidden_state
        else:
            body=dict(zip((n.removeprefix('model.') for n in NAMES),weights))
            hidden=torch.func.functional_call(self.model.model,body,(),dict(input_ids=x,attention_mask=mask,position_ids=pos,use_cache=False),strict=False).last_hidden_state
        logits=self.model.lm_head(hidden[prepared['batch_indices'],prepared['positions']])
        ce=torch.nn.functional.cross_entropy(logits.double(),prepared['labels'],reduction='none')
        return (ce*prepared['weight']).sum(),logits,ce

    def teacher_micro(self,ids,full_ids,purpose='optimization',native=False,export_logits=False):
        p=self.teacher_prepare(ids,full_ids,purpose,native)
        self.record('teacher',ids,p['seqs'],p['encoded'],2*len(ids),metadata=dict(full_ids=list(full_ids),objective=purpose,native=native,global_task_mean_weights=p['weight'].detach().cpu().tolist()))
        loss,z,ce=self.teacher_compute(p)
        with self.torch.no_grad():
            labels=p['labels'];target=z.gather(1,labels[:,None]).detach().cpu().flatten().tolist()
            observations=dict(case_ids=list(ids),target_logits=target,CE=ce.detach().cpu().tolist(),
                canonical_decision_logits=z[::2][:,[26884,5002]].detach().cpu().tolist(),
                loss=float(loss.detach()),token_weights=p['weight'].detach().cpu().tolist(),full_objective_case_ids=list(full_ids),
                full_vocab_training_computations_remain_source_attested=True)
            if export_logits:observations['full_logits']=z.detach().cpu().numpy()
        return loss,observations

    def gradients(self,ids,purpose='derivative',native=False):
        study.teacher_ids(self.rows,ids,purpose);torch=self.torch
        params=[self.model.get_parameter(n) for n in NAMES]
        assert all(w.grad is None and not w.requires_grad for w in params)
        flags=[w.requires_grad for w in params]
        dtype=torch.float64 if native else torch.float32
        sums=[torch.zeros_like(w,dtype=dtype) for w in params];logits=[];loss=0.;records=[]
        try:
            for w in params:w.requires_grad_(True)
            size=1 if native else 4
            for start in range(0,16,size):
                value,obs=self.teacher_micro(ids[start:start+size],ids,purpose,native,True)
                gradients=torch.autograd.grad(value,params);self.ledger.record(backward_calls=1)
                with torch.no_grad():
                    for target,g in zip(sums,gradients):target.add_(g.detach().to(dtype))
                logits.append(obs.pop('full_logits'));loss+=float(value.detach());records.append(obs)
        finally:
            for w,flag in zip(params,flags):w.requires_grad_(flag)
        assert all(w.grad is None for w in self.model.parameters())
        return loss,[g.detach().cpu().numpy() for g in sums],np.concatenate(logits),records

    def jvp(self,ids,direction):
        study.teacher_ids(self.rows,ids,'derivative');torch=self.torch
        prepared=[self.teacher_prepare(ids[k:k+4],ids,'derivative') for k in range(0,16,4)]
        descriptions=[self.description('teacher_jvp',p['ids'],p['seqs'],p['encoded'],2*len(p['ids']),True,
                metadata=dict(full_ids=list(ids),global_task_mean_weights=p['weight'].detach().cpu().tolist(),storage_and_hashing_prepared_outside_transform=True)) for p in prepared]
        values=tuple(self.model.get_parameter(n).detach().clone() for n in NAMES)
        tangents=tuple(torch.from_numpy(d).to(v.device) for d,v in zip(direction,values))
        def scalar(*weights):
            losses=[]
            for p,record in zip(prepared,descriptions):
                self.commit(record)  # Plain prepared metadata only; no storage access.
                losses.append(self.teacher_compute(p,weights)[0])
            value=losses[0]
            for term in losses[1:]:value=value+term
            return value,value.log()
        with torch.no_grad():primal,tangent=torch.func.jvp(scalar,values,tangents,strict=True)
        return dict(primal_raw=float(primal[0]),forward_raw=float(tangent[0]),forward_log=float(tangent[1]))
