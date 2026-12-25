"""Freeze the complete four-cohort prediction family before ANY V105 NN output."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from proper_axis_source_closure_v105 import closure
from proper_axis_data_v105 import make_data,validate,COHORTS,PAIRS,SEED
from proper_axis_forecast_v105 import METHODS
from proper_axis_parents_v105 import PARENTS


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(path,value):
    with (ROOT/path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def main():
    assert not {'torch','transformers'}&set(sys.modules)
    # Shallow known-prefix discovery avoids triggering old cloud-backed results.
    assert not any(p.name.startswith('qwen_proper_axis_interaction_v105') for p in (ROOT/'results/raw').iterdir())
    assert not any(p.name.startswith('kaggle_v105_c') and ('submission' in p.name or 'intent' in p.name) for p in (ROOT/'results').iterdir())
    ff=ROOT/'results/proper_axis_interaction_v105_freeze.json';assert not ff.exists()
    check_path='results/proper_axis_interaction_v105_UNFROZEN_integration_checks_v7_20261210.json'
    checks=json.loads((ROOT/check_path).read_text());assert checks['passed'] and checks['UNFROZEN']
    for name,h in checks['source_sha256'].items():assert sha(ROOT/name)==h
    io_path='results/proper_axis_interaction_v105_UNFROZEN_bounded_IO_checks_20261210.json'
    io_check=json.loads((ROOT/io_path).read_text());assert io_check['passed']
    for name in ('src/proper_axis_storage_v105.py','tools/proper_axis_zip_evidence_v105.py','tools/check_proper_axis_storage_v105.py'):
        assert sha(ROOT/name)==io_check['source_sha256'][name]
    preflight_path='results/proper_axis_interaction_v105_UNFROZEN_token_and_work_preflight_20261210.json'
    preflight=json.loads((ROOT/preflight_path).read_text());assert preflight['passed'] and preflight['all120_unique_token_prompts']
    budget_path='results/proper_axis_interaction_v105_resource_budget_20261210.json'
    budget=json.loads((ROOT/budget_path).read_text());assert budget['conditional_estimate_below_self660']
    assert budget['partial_run_UNEVALUABLE_no_extension_restart_or_case_drop']
    data=make_data();validate(data)
    source_data=ROOT/'protocols/proper_axis_interaction_v105_UNFROZEN_source_data_20261207.json'
    assert json.loads(source_data.read_text())==data and sha(source_data)==preflight['data_sha256']
    dp='protocols/proper_axis_interaction_v105_data.json'
    with (ROOT/dp).open('xb') as f:f.write(source_data.read_bytes())
    plan=dict(frozen=True,frozen_before_any_V105_neural_output=True,
        question='Does additional proper-state derivative information improve complete-answer forecasts for unseen cross-training site combinations, after functional and decision-margin diversity qualification?',
        model_and_lineage='Same pinned Qwen2.5-0.5B-Instruct/public weights and V43 selected reference; seven consumed V100 endpoints from TWO data/order seeds, not seven independent models.',
        operators='A_i=reference except exact endpoint i layer7; B_j=reference except exact endpoint j layer19. These are site slices of jointly trained endpoints, not independently trained single-site updates.',
        pool=PARENTS,pairs=[list(v) for v in PAIRS],cohorts={str(k):[list(v) for v in vv] for k,vv in COHORTS.items()},
        pool_limit='NF1 full archive is cold/missing locally and was not imputed. RV2 historical technical failure retained; no healthy-parent promotion.',
        data=dict(confirmation=64,scene_units=2,world=32,old_game=16,new_game=16,
                  separate_geometry=48,geometry_scene_units=8,separate_numerical=8,numerical_scene_units=8,
                  same_inputs_all_operators=True,known_canonical_structure=True,not_full16_profile_factorial=True),
        numerical_contract='ALL29 proper base/endpoint/half states: batch8-v-single plus3cachedsteps EACH8 probes, full-vocab error<=2e-4 and argmaxsame. ALL14base directions×3FD radii .005/.0025/.00125; ALL4assigned crossreceivers forward/reverse. No real mixed FD endpoints before lock. JVP primal independently ordinary-forward checked at every queried prefix/anchor.',
        FD_projection='Mean(Closed-logit minus Open-logit) over8 disjoint probes. Base FD error<=.002+.03absAD ALL radii; cross receiver AD difference<=1e-4+.002maxabs. No post-result radius exclusion.',
        functional_qualification='ALL7operator columns on48common separate probes. Full-vocabulary per-prompt shift-centered delta PR>=1.2 AND raw Closed-minus-Open-margin delta PR>=1.2 at BOTH sites. Raw/unit/operator-centered diagnostics retained. No favorable normalization/site/endpoint selection; weight rank cannot substitute.',
        methods=list(METHODS),mathematics='Known Taylor/Hermite summaries, not a new algorithm or error certificate. u²v² blindspot retained. No neural uniform remainder bound claimed.',
        strong_baselines=['assume-correct target+EOS','base','proper A','proper B','most changed proper canonical margin; ties choose A','additive','receiver_A','receiver_B','symmetric'],
        primary_candidate='cubic, never promote another favorable method',
        forecast_order='In EACH cohort ALL5methods×2assignedpairs×64inputs (640whole answers) durably hashed BEFORE first real mixed-weight evaluation of EITHER assigned pair. No pair occurs in more than one cohort. All four carriers/protocols/sources/schedule frozen before first NN output.',
        complete_family='ALL4cohorts required:2560forecasts,512actualanswers,4352physicalgeneration records. Repeated proper outputs MUST be token-identical; keep and charge320duplicate generations. No favorable copy selection.',
        family_prerequisites=['all4technical/source/parent/token/locks/numerical/geometry/execution audits pass','base WORLD32/32 complete correct','actual valid>=95% and EOS>=95% across512','EACH5forecast valid>=95% and EOS>=95% across512','at least4 actual cooperative valid-wrong WORLD answers after BOTH proper answers complete correct in EACH seed direction'],
        primary_gates=['cubic exact entire token+EOS match>=90% across512','cubic exact advantage>=10pp over EACH strong baseline across512','EACH seed direction cubic exact>=85% and advantage>=5pp over EACH baseline','cubic risk sensitivity>=80% and FPR<=10% among jointly semantic-scored cases; all unknowns/coverage retained'],
        scoring='Frozen canonical Closed/Open parser; literal truth independently checked from prompt. Invalid/explanatory output unscored semantically, never automatically wrong physical state. Exact-token accuracy includes every case; all negative flips and factors retained.',
        decision='Missing cohort/failed technical or diversity or behavioral prerequisites=>UNEVALUABLE, not FALSE. Otherwise any failed primary gate=>FAIL. No case/layout/operator/method/radius/seed removal or threshold change.',
        execution_schedule='Submit cohorts1,2,3,4 in that fixed order only after each audit and fresh resource admission. No repeat/continuation of failed cohort. If a shared technical/diversity prerequisite fails, stop unsubmitted family cohorts and retain family UNEVALUABLE; do not cancel accepted jobs. Never stop for favorable/unfavorable primary accuracy while prerequisites pass.',
        full_costs='All four jobs including repeated qualification/loading/proper answers, ordinary/JVP primal+tangent/reverse/FD/modelcalls/paddedtokens/LM-head positions, cache/CPUmath/serialization/archive/audit costs. Model calls are not FLOPs; no efficiency advantage claimed from hits or missing full hardware cost measurement.',
        resource_caps=dict(global_science_per_separately_admitted_cohort=660,child=720,platform=1200,generation=32,
                           cache_bytes=1536*1024**2,output_bytes=1024*1024**2,native_uncompressed_bytes=512*1024**2,full_uncompressed_bytes=1280*1024**2),
        artifact_contract='NPY full-logit geometry and two large cost traces remain in full ZIP, not discarded. CPU audit streams full geometry from verified ZIP, no bulk extraction. Incremental JSON caps preserve partial evidence and reserved failure records; caps cause UNEVALUABLE, never a reduced successful benchmark.',
        conditional_runtime='585.13s/cohort is old empirical anchoring plus unmeasured3x AD factor/two-token assumption, NOT guarantee. Long cap32 answers/OOM/resource errors preserve partial UNEVALUABLE; no clock reset, extension or restart.',
        limitations=['Two consumed paired seed units/common pretrained model, dependent treatments and inputs. New weight combinations and scene tokens, not independent pretrained replication or unfamiliar task structures.',
                     'Prediction of proposed model composition is not forecasting later learned feature emergence, validated prevention, early warning, meaningful learning preservation or real-world safety efficacy.',
                     'Sparse numerical/forecast coordinates cannot independently reconstruct every full-vocabulary neural computation. Full geometry Grams are independently reconstructed.',
                     'A successful development pilot still requires fresh independently optimized cohorts, unfamiliar structures and consequential safety mechanisms. No substantial contribution or full-goal completion from this study alone.'],
        Track1_2_active=True,standalone_Track3_paused=True)
    plan_path='protocols/qwen_proper_axis_interaction_v105_analysis_plan.json';put(plan_path,plan)
    starts=['experiments/qwen_proper_axis_interaction_v105.py','tools/analyze_proper_axis_interaction_v105.py',
        'tools/aggregate_proper_axis_interaction_v105.py','tools/check_proper_axis_forecast_v105.py','tools/check_proper_axis_integration_v105.py',
        'tools/check_proper_axis_storage_v105.py','tools/budget_proper_axis_interaction_v105.py','tools/prepare_proper_axis_interaction_v105.py',
        'tools/build_kaggle_proper_axis_interaction_v105.py','tools/check_proper_axis_release_v105.py',
        'notebooks/kaggle_proper_axis_interaction_v105_wrapper.py']
    sources=closure(starts)+[dp,plan_path,check_path,io_path,preflight_path,budget_path,
        'results/proper_axis_forecast_v105_UNFROZEN_primal_checked_20261210.json',
        'results/proper_axis_interaction_v105_UNFROZEN_cohort_conditional_budget_20261210.json']
    assert len(sources)==len(set(sources))
    manifest={n:sha(ROOT/n) for n in sources}
    previous=json.loads((ROOT/'protocols/qwen_task_role_reversion_v104.json').read_text())
    protocol=dict(protocol='qwen_proper_axis_interaction_v105',frozen=True,seed=SEED,
        **{k:previous[k] for k in ('model','revision','required_runtime_versions','whole_public_named_sha256','tokenizer_files_sha256','all_special_token_ids')},
        no_training=True,numerical_gradients_only=True,maximum_seconds=660,hard_timeout_seconds=720,platform_timeout_seconds=1200,generation_cap=32,
        methods=list(METHODS),pairs=[list(v) for v in PAIRS],cohorts=plan['cohorts'],all_four_cohorts_required=True,
        cohort_provider_refs={str(k):f'PRIVATE_PARENT_c77e830e813f{k}' for k in (1,2,3,4)},
        parents=PARENTS,data_file=dp,data_sha256=sha(ROOT/dp),input_ids_sha256=preflight['input_ids_sha256'],target_ids_sha256=preflight['target_ids_sha256'],
        analysis_plan_file=plan_path,analysis_plan_sha256=sha(ROOT/plan_path),runtime_budget_file=budget_path,runtime_budget_sha256=sha(ROOT/budget_path),
        native_uncompressed_cap_bytes=512*1024**2,full_uncompressed_cap_bytes=1280*1024**2,scientific_sources=manifest)
    pf='protocols/qwen_proper_axis_interaction_v105.json';put(pf,protocol)
    put('results/proper_axis_interaction_v105_freeze.json',dict(recorded_utc=datetime.now(timezone.utc).isoformat(),
        freeze_revision=2,pre_execution_v1_preservation='results/proper_axis_interaction_v105_pre_execution_v1_preservation_20261210.json',
        frozen_before_any_V105_neural_output=True,all_sources=manifest|{pf:sha(ROOT/pf)},core_source_manifest=manifest,
        protocols=[pf],all_four_cohorts_frozen_together=True,actual_resource_admission_still_required=True,NO_ALLOCATION=True))
    assert not {'torch','transformers'}&set(sys.modules)
    print(json.dumps(dict(frozen=True,scientific_files=len(manifest),all_four_cohorts=True,NO_ALLOCATION=True)))


if __name__=='__main__':main()
