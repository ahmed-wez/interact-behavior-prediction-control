"""Software and exact-polynomial checks only; no neural validation or novelty."""
from pathlib import Path
from datetime import datetime,timezone
from fractions import Fraction
import hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from proper_axis_forecast_v105 import State,BASE,Oracle,logits,generate,METHODS


def callback_pair(coefficients):
    coefficients=np.asarray(coefficients,dtype=np.float64)
    vocab=coefficients.shape[2]
    def evaluate(x,y,d=None):
        result=np.zeros(vocab)
        for u in range(coefficients.shape[0]):
            for v in range(coefficients.shape[1]):
                factor=x**u*y**v
                if d=='A':factor=u*x**(u-1)*y**v if u else 0.
                if d=='B':factor=v*x**u*y**(v-1) if v else 0.
                result+=factor*coefficients[u,v]
        return result
    def point(state):return (state.scale,0.) if state.site=='A' else (0.,state.scale) if state.site=='B' else (0.,0.)
    def value(state,prefixes):return np.stack([evaluate(*point(state)) for p in prefixes])
    def jvp(state,d,prefixes):
        return value(state,prefixes),np.stack([evaluate(*point(state),d[0]) for p in prefixes])
    return value,jvp,evaluate


def main():
    assert not {'torch','transformers'}&set(sys.modules)
    checked=0;exact_counts={k:0 for k in METHODS}
    for u in range(7):
        for v in range(7-u):
            c=np.zeros((7,7,3));c[u,v,0]=1.
            value,jvp,truth=callback_pair(c);oracle=Oracle(value,jvp,3)
            for method in exact_counts:
                actual=logits(oracle,method,0,1,[(0,)])[0]
                exact=(v<=1) if method=='receiver_A' else (u<=1) if method=='receiver_B' else (
                    (u==0 or v==0) or (method=='symmetric' and u+v<=2) or (method=='cubic' and u+v<=3))
                if exact:assert np.array_equal(actual,truth(1.,1.));exact_counts[method]+=1
                checked+=1
    rng=np.random.RandomState(105107)
    random_exact=0
    for trial in range(384):
        c=rng.randint(-7,8,size=(4,4,3)).astype(np.float64)
        for u in range(4):
            for v in range(4):
                if u+v>3:c[u,v]=0.
        value,jvp,truth=callback_pair(c);oracle=Oracle(value,jvp,3)
        actual=logits(oracle,'cubic',0,1,[(0,),(1,)])
        # Independent exact Fraction sum at the full point, outside oracle.
        expected=np.array([float(sum(Fraction(int(c[u,v,k])) for u in range(4) for v in range(4))) for k in range(3)])
        assert np.array_equal(actual,np.stack([expected,expected]));random_exact+=1
    failures=[]
    for sign in (-1,1):
        c=np.zeros((5,5,3));c[0,0,0]=.01;c[2,2,0]=sign*.03
        value,jvp,truth=callback_pair(c);oracle=Oracle(value,jvp,3)
        forecasts={m:int(logits(oracle,m,0,1,[(0,)])[0].argmax()) for m in exact_counts}
        observed=int(truth(1.,1.).argmax())
        failures.append(dict(sign=sign,forecasts=forecasts,actual_argmax=observed))
    assert failures[0]['forecasts']==failures[1]['forecasts'] and failures[0]['actual_argmax']!=failures[1]['actual_argmax']
    # Full-answer software fixture: a true degree-three target, then EOS.
    c=np.zeros((4,4,3));c[1,1,0]=1.;c[2,1,1]=2.
    raw_value,raw_jvp,truth=callback_pair(c)
    def value(state,prefixes):
        return np.stack([raw_value(state,[p])[0] if len(p)==1 else np.array([0.,0.,10.]) for p in prefixes])
    def jvp(state,d,prefixes):
        return value(state,prefixes),np.stack([raw_jvp(state,d,[p])[1][0] if len(p)==1 else np.zeros(3) for p in prefixes])
    oracle=Oracle(value,jvp,3)
    records=generate(oracle,'cubic',0,1,[(0,),(1,)],{2},cap=32)
    assert all(r['tokens']==[1,2] and r['ended_with_eos'] and not r['capped_without_eos'] for r in records)
    for record in records:
        for trace in record['mathematical_traces']:
            evidence=trace['reconstruction'];rebuilt=np.zeros(len(evidence['token_ids']))
            for term in evidence['terms']:rebuilt+=term['coefficient']*np.array(term['values'])
            assert np.array_equal(rebuilt,np.array(trace['selected_scores']))
    old=dict(oracle.counters)
    assert records==generate(oracle,'cubic',0,1,[(0,),(1,)],{2},cap=32)
    assert all(oracle.counters[k]==old[k] for k in ['value_callback_batches','jvp_callback_batches'])
    refusals=[]
    for name,fn in [
        ('mixed_state',lambda:State('joint',0,1.)),
        ('unregistered_scale',lambda:State('A',0,.75)),
        ('duplicate_prefix',lambda:oracle.value(BASE,[(0,),(0,)])),
        ('invalid_token',lambda:oracle.value(BASE,[(3,)])),
        ('memory_budget',lambda:Oracle(value,jvp,3,max_bytes=1).value(BASE,[(0,)])),
        ('nonfinite_value',lambda:Oracle(lambda s,p:np.full((len(p),3),np.nan),jvp,3).value(BASE,[(0,)])),
    ]:
        try:fn()
        except AssertionError:refusals.append(name)
        else:raise AssertionError('Missing refusal '+name)
    # A different JVP primal cannot silently replace cached proper values.
    bad=Oracle(lambda s,p:np.zeros((len(p),3)),lambda s,d,p:(np.ones((len(p),3)),np.ones((len(p),3))),3)
    try:bad.tangent(BASE,('A',0),[(0,)])
    except AssertionError:refusals.append('JVP_primal_mismatch')
    else:raise AssertionError('Bad primal accepted')
    result=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),passed=True,
        source_sha256=hashlib.sha256((ROOT/'src/proper_axis_forecast_v105.py').read_bytes()).hexdigest(),
        checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        all28_monomials_five_methods_checked=checked==140,exact_polynomial_cells=exact_counts,
        all384_integer_cubics_exact=random_exact==384,whole_answer_EOS_and_sparse_math_reconstruction=True,
        exact_cache_reuse=True,refusals=refusals,quartic_blindspot_retained=failures,
        no_neural_execution_validation_or_novel_math_claim=True,
        limitations='Component checks only. No neural oracle, functional diversity qualification, runtime budget validation, neural forecast or independent learning confirmation has occurred.')
    out=ROOT/'results/proper_axis_forecast_v105_UNFROZEN_primal_checked_20261210.json'
    with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
