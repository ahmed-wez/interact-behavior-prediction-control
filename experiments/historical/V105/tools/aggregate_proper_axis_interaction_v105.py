"""UNFROZEN all-four-cohort assessment. No partial or favorable-pair primary."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from proper_axis_assessment_v105 import assess
from proper_axis_data_v105 import PAIRS,COHORTS,validate
from proper_axis_forecast_v105 import METHODS


def aggregate_reports(reports):
    assert len(reports)==4
    by_cohort={r['cohort']:r for r in reports};assert set(by_cohort)==set(COHORTS)
    ordered=[by_cohort[k] for k in (1,2,3,4)]
    assert all(r['technical_gates_pass'] and r['generation_records_verified']==1088 for r in ordered)
    data=ordered[0]['dataset'];validate(data)
    assert all(r['dataset']==data and r['special_ids']==ordered[0]['special_ids'] and
               r['protocol_sha256']==ordered[0]['protocol_sha256'] for r in ordered)
    proper={};forecasts={m:{} for m in METHODS};actual={};selection={}
    for r in ordered:
        b=r['assessment_inputs'];labels={f'{i}_{j}' for i,j in COHORTS[r['cohort']]}
        assert set(b['actual'])==set(b['most_changed'])==labels
        for name,records in b['proper'].items():
            if name in proper:assert records==proper[name],'Repeated proper answers differ: no favorable copy selection'
            else:proper[name]=records
        for label,records in b['actual'].items():
            assert label not in actual;actual[label]=records;selection[label]=b['most_changed'][label]
        for m in METHODS:
            assert set(b['forecasts'][m])==labels
            for label,records in b['forecasts'][m].items():
                assert label not in forecasts[m];forecasts[m][label]=records
    names=['base']+[f'{s}_{i}' for s in ('A','B') for i in range(7)]
    assert set(proper)==set(names);proper={k:proper[k] for k in names}
    assert set(actual)=={f'{i}_{j}' for i,j in PAIRS}
    result=assess(data,proper,forecasts,actual,selection,ordered[0]['special_ids'],True)
    fields=ordered[0]['cost_ledger']['totals']
    cost={k:sum(r['cost_ledger']['totals'][k] for r in ordered) for k in fields}
    return dict(recorded_utc=datetime.now(timezone.utc).isoformat(),all_four_preassigned_cohorts_audited=True,
             physical_generation_records_verified=4352,unique_proper_answers=960,
             duplicate_proper_generations_320_still_charged=True,full_forecasts=2560,actual_combination_answers=512,
             assessment=result,total_neural_work_all_four_jobs=cost,
             no_independent_model_replication_or_efficiency_claim=True)


def main(paths):
    assert len(paths)==4 and len(set(paths))==4
    reports=[json.loads(Path(p).read_text()) for p in paths]
    out=aggregate_reports(reports)
    out['cohort_analysis_sha256']={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
    path=ROOT/'results/qwen_proper_axis_interaction_v105_analysis.json'
    with path.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    assert not {'torch','transformers'}&set(sys.modules)
    print(json.dumps({'primary_status':out['assessment']['primary_status'],'all_four_cohorts':True}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('analyses',nargs=4);args=parser.parse_args();main(args.analyses)
