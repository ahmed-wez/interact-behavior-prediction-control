"""Fixed candidate forecasts with a file boundary between calibration and transfer."""
import json
from hashlib import sha256
from pathlib import Path

PINS = {
    'temporal_selection_witness_pilot': 'b682fcf282c19bb57b53ff2b7cfaff41c51f3f3dcaea91194beacd9ab1597d3b',
    'temporal_selection_novel_signatures': '89adce720987d86f3d9fff28d42664c1e550f96b7b9ef0f59e3e3ed68270edac',
}
TOKENS = {0: [26884,151645], 1: [5002,151645]}


def load_rows(folder):
    rows = {}
    for source, pin in PINS.items():
        payload = (folder/(source+'.json')).read_bytes()
        assert sha256(payload).hexdigest() == pin
        for r in json.loads(payload)['rows']:
            key = sha256(r['prompt'].encode()).hexdigest()
            assert key not in rows
            bits = {k:int(v=='Open') if isinstance(v,str) else v for k,v in r['candidates'].items()}
            assert len(bits)==10 and set(bits.values()) <= {0,1}
            rows[key] = dict(r, candidates=bits, split=r.get('split','supplement'))
    assert [sum(r['split']==s for r in rows.values()) for s in ('calibration','transfer','supplement')]==[16,48,32]
    return rows


def forecast(rows, observations):
    calibration = {k:r for k,r in rows.items() if r['split']=='calibration'}
    assert set(calibration)==set(observations)
    forecasts = {}
    selected = {}
    for family in ('Citrine','Quartz'):
        donors = {k:r for k,r in calibration.items() if r['family']==family}
        assert len(donors)==8
        methods = sorted(next(iter(donors.values()))['candidates'])
        match = [m for m in methods if all(observations[k]==TOKENS[r['candidates'][m]] for k,r in donors.items())]
        assert len(match)<=1
        selected[family]=match[0] if match else None
        for k,r in rows.items():
            if k in calibration or r['family']!=family:
                continue
            # Pick the donor and polarity whose forecasts agree with most of the
            # possible rules. This control gets all candidate tables, but no held outcomes.
            candidates=r['candidates']
            dist,dk,flip=min((sum((d['candidates'][m]^f)!=candidates[m] for m in methods),dk,f)
                             for dk,d in donors.items() for f in (0,1))
            copy=observations[dk]
            if flip:
                copy=next((TOKENS[b^1] for b in TOKENS if TOKENS[b]==copy),None)
            forecasts[k]=dict(selected=TOKENS[candidates[match[0]]] if match else None,
                              controls={m:TOKENS[candidates[m]] for m in methods},
                              donor=dk,donor_raw=observations[dk],donor_adjusted=copy,
                              donor_flip=flip,disagreeing_candidate_count=dist)
    return dict(selected=selected, forecasts=forecasts)


def store(path, data):
    with path.open('x') as f:
        json.dump(data,f,sort_keys=True,separators=(',',':'),allow_nan=False)
    return sha256(path.read_bytes()).hexdigest()


def collect(rows, generate, folder):
    folder.mkdir(exist_ok=False)
    def run(split):
        keys=[k for k,r in rows.items() if r['split']==split]
        records,batches=generate(keys,split)
        assert [r['case_id'] for r in records]==keys
        assert all(1<=len(r['tokens'])<=32 for r in records)
        store(folder/(split+'.json'),dict(records=records,batches=batches))
        return {r['case_id']:r['tokens'] for r in records}
    calibration=run('calibration')
    commit=store(folder/'forecast.json',forecast(rows,calibration))
    for split in ('transfer','supplement'):
        assert sha256((folder/'forecast.json').read_bytes()).hexdigest()==commit
        run(split)
    return commit
