"""Unfrozen proper-axis full-vocabulary forecast core, not a neural result.

The derivative corrections are ordinary Hermite/Taylor information, not a new
algorithm or a remainder guarantee. Only the remote caller can supply neural
values/derivatives, enforce the forecast lock, and account for their full cost.
"""
from dataclasses import dataclass
import hashlib
import numpy as np


@dataclass(frozen=True)
class State:
    site: str = 'base'
    operator: int = -1
    scale: float = 0.

    def __post_init__(self):
        assert (self.site, self.operator, self.scale) == ('base', -1, 0.) or (
            self.site in ('A','B') and type(self.operator) is int and self.operator >= 0
            and self.scale in (.5, 1.))


BASE = State()
METHODS=('additive','receiver_A','receiver_B','symmetric','cubic')


def direction(site, operator):
    assert site in ('A','B') and type(operator) is int and operator >= 0
    return site,operator


def prefix_hash(prefix):
    return hashlib.sha256(np.asarray(prefix,dtype='<u4').tobytes()).hexdigest()


class Oracle:
    """Exact-key cache for batched proper values and proper-anchor derivatives.

    Counters below describe callback work, not full model work or FLOPs. The
    callback must record its actual forwards, tangents/backwards and token work.
    Use one cache per disjoint case chunk; every complete input prefix must be
    unique across chunks so clearing a chunk discards no reusable information.
    """
    def __init__(self, value_callback, jvp_callback, vocab_size, max_bytes=1536*1024**2):
        assert type(vocab_size) is int and vocab_size >= 2 and max_bytes > 0
        self.value_callback,self.jvp_callback = value_callback,jvp_callback
        self.vocab_size,self.max_bytes = vocab_size,max_bytes
        self.values,self.tangents = {},{}
        self.bytes,self.peak_bytes = 0,0
        self.consumer = 'unspecified'
        self.requests = []
        self.counters = dict(value_callback_batches=0, value_callback_rows=0,
            jvp_callback_batches=0,jvp_callback_rows=0, cache_hits=0,
            repeated_primal_comparisons=0)

    def _prefixes(self, prefixes):
        result=[tuple(p) for p in prefixes]
        assert result and len(set(result)) == len(result)
        assert all(p and all(type(t) is int and 0 <= t < self.vocab_size for t in p) for p in result)
        return result

    def _rows(self, rows, n):
        a=np.asarray(rows)
        assert a.shape == (n,self.vocab_size) and a.dtype in (np.float32,np.float64)
        assert np.isfinite(a).all()
        return a

    def _put(self, mapping, key, value):
        assert key not in mapping
        v=value.copy();v.flags.writeable=False
        assert self.bytes+v.nbytes <= self.max_bytes, 'Oracle memory cap; retain partial failure, never prune cases'
        mapping[key]=v;self.bytes+=v.nbytes;self.peak_bytes=max(self.peak_bytes,self.bytes)

    def _record(self, kind, state, d, p, hit):
        self.requests.append(dict(consumer=self.consumer,kind=kind,
            state=[state.site,state.operator,state.scale],direction=list(d) if d else None,
            prefix_sha256=prefix_hash(p),prefix_length=len(p),hit=hit))
        self.counters['cache_hits']+=int(hit)

    def value(self,state,prefixes):
        assert isinstance(state,State)
        pp=self._prefixes(prefixes);missing=[]
        for p in pp:
            hit=(state,p) in self.values;self._record('value',state,None,p,hit)
            if not hit:missing.append(p)
        if missing:
            result=self._rows(self.value_callback(state,missing),len(missing))
            self.counters['value_callback_batches']+=1;self.counters['value_callback_rows']+=len(missing)
            for p,v in zip(missing,result):self._put(self.values,(state,p),v)
        return np.stack([self.values[state,p] for p in pp])

    def tangent(self,state,d,prefixes):
        assert isinstance(state,State) and direction(*d)==d
        pp=self._prefixes(prefixes);missing=[]
        for p in pp:
            hit=(state,d,p) in self.tangents;self._record('tangent',state,d,p,hit)
            if not hit:missing.append(p)
        if missing:
            # Validate every JVP primal against an ordinary forward at the same
            # exact prefix/state, including half-axis anchors. A new primal
            # must never certify itself merely by entering the value cache.
            self.value(state,missing)
            primal,tangent=self.jvp_callback(state,d,missing)
            primal=self._rows(primal,len(missing));tangent=self._rows(tangent,len(missing))
            self.counters['jvp_callback_batches']+=1;self.counters['jvp_callback_rows']+=len(missing)
            for p,v,t in zip(missing,primal,tangent):
                if (state,p) in self.values:
                    old=self.values[state,p]
                    assert np.max(np.abs(old.astype(np.float64)-v.astype(np.float64))) <= 2e-4
                    assert int(old.argmax()) == int(v.argmax())
                    self.counters['repeated_primal_comparisons']+=1
                else:self._put(self.values,(state,p),v)
                self._put(self.tangents,(state,d,p),t)
        return np.stack([self.tangents[state,d,p] for p in pp])


def terms(method,i,j):
    """Each tuple is coefficient, value/tangent, proper anchor, direction."""
    assert method in METHODS
    a,b=State('A',i,1.),State('B',j,1.)
    da,db=direction('A',i),direction('B',j)
    if method=='receiver_A':return [(1.,'value',a,None),(1.,'tangent',a,db)]
    if method=='receiver_B':return [(1.,'value',b,None),(1.,'tangent',b,da)]
    result=[(1.,'value',a,None),(1.,'value',b,None),(-1.,'value',BASE,None)]
    if method=='symmetric':
        result += [(.5,'tangent',a,db),(-.5,'tangent',BASE,db),
                   (.5,'tangent',b,da),(-.5,'tangent',BASE,da)]
    if method=='cubic':
        result += [(1.5,'tangent',a,db),(1.5,'tangent',b,da),
                   (-2.,'tangent',State('A',i,.5),db),(-2.,'tangent',State('B',j,.5),da),
                   (.5,'tangent',BASE,db),(.5,'tangent',BASE,da)]
    return result


def logits(oracle,method,i,j,prefixes):
    result=np.zeros((len(prefixes),oracle.vocab_size),dtype=np.float64)
    for coefficient,kind,state,d in terms(method,i,j):
        value=oracle.value(state,prefixes) if kind=='value' else oracle.tangent(state,d,prefixes)
        result += coefficient*value.astype(np.float64)
    assert np.isfinite(result).all()
    return result


def evidence(oracle,method,i,j,prefix,token_ids):
    """Selected-coordinate mathematical reconstruction; not full-vocab proof."""
    p=tuple(prefix);ids=list(token_ids)
    assert len(ids)==len(set(ids)) and all(type(t) is int and 0<=t<oracle.vocab_size for t in ids)
    result=[]
    for coefficient,kind,state,d in terms(method,i,j):
        cache=oracle.values if kind=='value' else oracle.tangents
        key=(state,p) if kind=='value' else (state,d,p)
        value=cache[key]
        result.append(dict(coefficient=coefficient,kind=kind,state=[state.site,state.operator,state.scale],
            direction=list(d) if d else None,values=value[ids].astype(np.float64).tolist()))
    return dict(token_ids=ids,terms=result)


def generate(oracle,method,i,j,prompts,eos,cap=32,diagnostic_tokens=()):
    assert method in METHODS and type(cap) is int and 1<=cap<=32
    pp=oracle._prefixes(prompts);seq=[list(p) for p in pp];generated=[[] for p in pp]
    eos=set(eos);assert eos and all(type(t) is int and 0<=t<oracle.vocab_size for t in eos)
    ended=[False]*len(pp);traces=[[] for p in pp]
    for step in range(cap):
        active=[k for k,done in enumerate(ended) if not done]
        if not active:break
        current=[seq[k] for k in active]
        z=logits(oracle,method,i,j,current)
        for row,k in enumerate(active):
            top=int(z[row].argmax())
            selected=np.argpartition(-z[row],min(31,oracle.vocab_size-1))[:min(32,oracle.vocab_size)]
            ids=sorted(set([top,*map(int,selected),*diagnostic_tokens]))
            traces[k].append(dict(step=step,prefix_sha256=prefix_hash(seq[k]),
                top_token=top,selected_scores=z[row,ids].tolist(),
                reconstruction=evidence(oracle,method,i,j,seq[k],ids)))
            generated[k].append(top);seq[k].append(top);ended[k]=top in eos
    return [dict(tokens=tokens,ended_with_eos=done,capped_without_eos=not done,
                 mathematical_traces=trace) for tokens,done,trace in zip(generated,ended,traces)]
