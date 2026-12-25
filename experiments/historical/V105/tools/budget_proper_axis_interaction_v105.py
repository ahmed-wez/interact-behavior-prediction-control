"""Freeze resource dimensions, conditional runtime and hard failure behavior."""
from pathlib import Path
from datetime import datetime,timezone
import ast,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
from proper_axis_forecast_v105 import METHODS,terms
from proper_axis_data_v105 import COHORTS
from proper_axis_storage_v105 import OUTPUT_CAP,FAILURE_RESERVE,cap_for


def main():
    old_path=ROOT/'results/proper_axis_interaction_v105_UNFROZEN_cohort_conditional_budget_20261210.json'
    old=json.loads(old_path.read_text());assert old['UNFROZEN']
    fixture=json.loads((ROOT/'results/proper_axis_interaction_v105_UNFROZEN_bounded_IO_checks_20261210.json').read_text())
    assert fixture['passed'] and fixture['zero_large_array_extraction'] and fixture['failure_record_headroom_works']
    for name,h in fixture['source_sha256'].items():
        # The audit may have received later source-only checks. The actual I/O
        # implementation and its fixture must still match the executed test.
        if name in ('src/proper_axis_storage_v105.py','tools/proper_axis_zip_evidence_v105.py','tools/check_proper_axis_storage_v105.py'):
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    closed=[]
    for cohort,pairs in COHORTS.items():
        values=set();jets=set()
        for m in METHODS:
            for i,j in pairs:
                for _,kind,s,d in terms(m,i,j):
                    values.add(s)
                    if kind=='tangent':jets.add((s,d))
        assert len(values)==9 and len(jets)==12
        counts=old['cohorts'][str(cohort)]['counts']
        assert counts['conditional_two_token_value_batches']==9*3*8
        assert counts['conditional_two_token_JVP_batches']==12*3*8
        assert counts['numerical_state_calls']==29*65 and counts['reverse_checks']==4
        closed.append(dict(cohort=cohort,conditional_seconds=old['cohorts'][str(cohort)]['conditional_seconds'],
            value_states=9,JVP_anchor_directions=12,full_forecasts=640,actual_answers=128,proper_answers=320))
    assert all(c['conditional_seconds']<660 for c in closed)
    # JSON caps are enforced incrementally and count the old+temporary copy,
    # not just a claimed final file size. Full array geometry has known shape.
    geometry_bytes=15*(128+48*151936*4)
    assert geometry_bytes<OUTPUT_CAP//2
    wrapper=ast.parse((ROOT/'notebooks/kaggle_proper_axis_interaction_v105_wrapper.py').read_text())
    assert sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and
               n.func.value.id=='subprocess' and n.func.attr=='run' for n in ast.walk(wrapper))==1
    result=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),conditional_estimate_below_self660=True,
        not_a_neural_runtime_result_or_hard_upper_bound=True,all_four_cohorts_required=True,cohorts=closed,
        all4352_physical_generations_counted=True,all2560_forecasts_and512_actuals_retained=True,
        full_logit_geometry_NPY_bytes=geometry_bytes,geometry_CPU_audit_streams_without_extraction=True,
        scientific_output_hard_cap_bytes=OUTPUT_CAP,reserved_failure_record_bytes=FAILURE_RESERVE,
        per_file_hard_caps={n:cap_for(n) for n in ('forecasts.json','oracle_requests.json','primitive_trace.json','other.json')},
        native_uncompressed_cap_bytes=512*1024**2,full_uncompressed_cap_bytes=1280*1024**2,
        native_omits_ONLY_full_archive_arrays_and_two_cost_traces=True,all_omitted_evidence_still_required_from_full_ZIP_for_audit=True,
        oracle_cache_hard_cap_bytes=1536*1024**2,cache_cap_is_not_total_process_RSS=True,
        peak_memory='Remote host exact cache<=1.5GiB plus bounded working logits/math/JSON; GPU FP32 public model plus fixed selected tensors/cache. Not a measured GPU allocation guarantee. OOM preserves partial/UNEVALUABLE, no rerun.',
        worst_cap32_paths_not_assumed_to_fit660=True,UNMEASURED_JVP_and_reverse_factor3_retained=True,
        all_output_IO_uses_same_global_deadline_except_reserved_failure_exports=True,
        child720_and_platform1200_never_reset=True,partial_run_UNEVALUABLE_no_extension_restart_or_case_drop=True,
        exact_artifact_recovery_storage_check_required_from_provider_sizes=True,
        source_conditional_budget_sha256=hashlib.sha256(old_path.read_bytes()).hexdigest(),
        bounded_IO_fixture_sha256=hashlib.sha256((ROOT/'results/proper_axis_interaction_v105_UNFROZEN_bounded_IO_checks_20261210.json').read_bytes()).hexdigest(),
        no_neural_or_provider_calls=True)
    out=ROOT/'results/proper_axis_interaction_v105_resource_budget_20261210.json'
    with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(conditional_seconds=[c['conditional_seconds'] for c in closed],bounded_artifacts=True,NO_ALLOCATION=True)))


if __name__=='__main__':main()
