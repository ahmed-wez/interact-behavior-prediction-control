"""Prospective V110 source/data/analysis freeze; CPU only, no provider calls."""
from pathlib import Path
from datetime import datetime,timezone
import ast,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from proper_axis_source_closure_v105 import closure
import task_identity_factorial_UNFROZEN_20261219 as design
from task_identity_numerics_UNFROZEN_20261219 import FORCED
from task_identity_parent_UNFROZEN_20261219 import REF,SPECS,ARCHIVE_SHA,ARCHIVE_BYTES

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(n):return json.loads((ROOT/n).read_text())
def put(n,v):
    with (ROOT/n).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')

def main():
    assert not {'torch','transformers'}&set(sys.modules)
    outputs=['protocols/qwen_task_identity_causal_v110.json','protocols/qwen_task_identity_causal_v110_data.json',
        'protocols/qwen_task_identity_causal_v110_analysis_plan.json','results/task_identity_v110_freeze.json',
        'results/task_identity_v110_final_integration.json','results/kaggle_v110_submission_intent.json','results/kaggle_v110_submission.json']
    assert not any((ROOT/n).exists() for n in outputs)
    assert not (ROOT/'build/qwen-task-identity-causal-20261219-v110').exists()
    assert not list((ROOT/'results/raw').glob('qwen_task_identity_causal_v110*'))
    progress=read('results/task_identity_independent_auditor_cycle_UNFROZEN_20261219.json')
    wrapper='notebooks/kaggle_task_identity_wrapper_UNFROZEN_20261219.py'
    assert all(sha(ROOT/n)==h for n,h in progress['source_sha256'].items() if n!=wrapper)
    # Final static integration found the child must enter the embedded source
    # root before the collector's relative-path hash checks. No outcome exists.
    tree=ast.parse((ROOT/wrapper).read_text())
    runs=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
          and isinstance(n.func.value,ast.Name) and n.func.value.id=='subprocess' and n.func.attr=='run']
    assert len(runs)==1
    keywords={k.arg:k.value for k in runs[0].keywords}
    assert isinstance(keywords['cwd'],ast.Name) and keywords['cwd'].id=='source_root'
    assert ast.literal_eval(keywords['timeout'])==720
    complete='results/task_identity_complete_synthetic_auditor_fixture_v4_UNFROZEN_20261219.json'
    proof=read(complete);assert proof['passed'] and proof['synthetic_only'] and proof['no_provider_or_allocation']
    assert sha(ROOT/complete)==progress['synthetic_fixture_receipt_sha256']
    assert [r['positive_contract'] for r in proof['positive_and_negative_complete_archives_verified']]==[True,False]
    assert all((r['generations'],r['numeric_rows'],r['model_calls'])==(4608,1008,3184) for r in proof['positive_and_negative_complete_archives_verified'])
    assert len(proof['deep_corruptions_refused'])==5
    partial='results/task_identity_partial_auditor_CPU_fixture_UNFROZEN_20261219.json'
    pp=read(partial);assert pp['passed'] and pp['synthetic_only'] and pp['no_neural_or_provider_calls']
    assert pp['source_sha256']==sha(ROOT/'tools/analyze_task_identity_partial_UNFROZEN_20261219.py')
    assert all(r['primary']=='UNEVALUABLE' for r in pp['cases'])
    guards='results/task_identity_array_header_and_path_CPU_guards_UNFROZEN_20261219.json'
    gg=read(guards);assert gg['passed'] and gg['large_shape_not_allocated']
    assert gg['auditor_source_sha256']==sha(ROOT/'tools/analyze_task_identity_UNFROZEN_20261219.py')
    prior=read('results/fixed_batch_dense_v109_freeze.json')
    assert all(sha(ROOT/n)==h for n,h in prior['all_sources'].items())
    data=design.make_data();counts=design.validate(data)
    # Keep generator bytes unchanged; UNFROZEN in this data object is an
    # immutable generator-era label. THIS protocol and source manifest freeze
    # its exact full bytes, with no scientific selection after outcomes.
    datafile='protocols/qwen_task_identity_causal_v110_data.json';put(datafile,data)
    raw_payload=1209010408
    # Conservative, explicit conditional estimate. Actual hooked runtime is
    # unmeasured; long outputs can exhaust the unchanged cap and become partial.
    budget=dict(numerical_calls=828,donor_calls=48,public_zero_calls=4,pre_generation_calls=880,
        generation_batches=1152,min_total_calls=2032,two_token_total_calls=3184,max32_token_total_calls=37744,
        ASSUMED_fullprefix_call_seconds=.14,ASSUMED_cached_call_seconds=.02,
        ASSUMED_mean_generated_tokens=4,ASSUMED_load_parent_seconds=60,
        ASSUMED_export_and_archive_prep_seconds=90,ASSUMED_variation_reserve_seconds=60,
        conditional_scientific_seconds=(880+1152)*.14+1152*3*.02+60+90+60,
        raw_array_and_checkpoint_payload_bytes=raw_payload,full_uncompressed_cap_bytes=2*1024**3,
        local_and_remote_reserve_bytes=8*1024**3,
        measured_comparator='V109 full-prefix proxy .1336167s/call; V102 paired 4128generations+96updates 404.351s',
        estimate_NOT_measured_runtime=True,timeout_risk_retained=True,no_clock_reset_or_partial_resume=True)
    assert budget['conditional_scientific_seconds']<660 and raw_payload<2*1024**3
    plan=dict(frozen=True,frozen_before_any_V110_neural_output=True,primary='conjunctive_task_conditioning_signature',
        baseline_eligibility='Zero WORLD errors both layouts; familiar OLD/NEW>=.90; query-first disagreement headroom>=.25 EACHtask. Ineligible baseline stops other interventions; no alternate parent/data.',
        primary_gates='All146 conjunctive gates in exact qualifier AND independent auditor; no p-values or independent-case/model assumption.',
        effect='All4 donoranswer/layout requested vectors, EACHtask: query-first disagreement>=.75, gain>=.25, requested-minus-opposite>=.25, advantage>=.125 vs EACH answer±/random2/task-conditioned calibrated head.',
        utility='Requested vectors: WORLD zeroerrors both layouts; familiar OLD/NEW>=.90; query-first nondisagreement>=.90; previouslycorrect familiar/neutral retention>=.95. All17 conditions EOS>=.95 eachlayout.',
        complete_requirement='All4608generations/all17conditions/all18numericstates/finalhashes. Any missing/failing prerequisite primaryUNEVALUABLE; complete negative remains valid negative.',
        donor_fit='Only192donors, no recipient results; four truthanswer/layout pools matchedOLDNEW; no correctness-based selection. Literal request sign only.',
        established_control_limit='Pooled residual contrast is NOT published causal-head function-vector. Mean task replacement is related task-vector/patch control. Full published FV benchmark remains missing.',
        outcome_interpretation=[
            dict(outcome='all primary gates pass',establishes='Finite-panel answer-crossed task-conditioning causal signature at fixedsite19',rules_out='Simple fixed-answer/random/calibrated-head accounts at declared margins',unresolved='Semantic purity, independent training/context replication, prevention and published-FV superiority',next='Independent seed and unfamiliar structures, then diagnosis-to-intervention validation'),
            dict(outcome='donor-answer dependent or answercontrol equally effective',establishes='Task-label contrast insufficiently distinguishes task identity from answer transfer',rules_out='Strong answer-independent signature',unresolved='Other sites/distributed representations',next='Use crossed rawpatch/fact effects to diagnose contamination, not tune strength'),
            dict(outcome='headcontrol or random/wrong-task comparable',establishes='Output calibration/generic perturbation remains sufficient competing explanation',rules_out='Selective causal signature',unresolved='Task representation elsewhere',next='Investigate decision computation with smallest controlled test'),
            dict(outcome='mean replacement works but additive vectors fail',establishes='Vector-difference transport insufficient at thissite; replacement may transfer larger contextual state',rules_out='Simple universal additive task-vector account',unresolved='Answer/context contamination in replacement',next='Dissect recipient facts and task-conditioned replacement effects'),
            dict(outcome='all selective interventions null',establishes='This predeclaredsite19/vector intervention failed',rules_out='This local candidate at fixednorm',unresolved='Distributed/different-site task computation, availability of intended function',next='No site sweep; compare causal-path alternatives and competence evidence'),
            dict(outcome='utility loss/EOS failure',establishes='Intervention is not selective under explicit utility constraints',rules_out='Capability-preserving repair on panel',unresolved='Specificity versus disruption',next='Diagnose factual/termination damage rather than promote accuracy gain'),
            dict(outcome='baseline ineligible',establishes='Fixed parent does not qualify this causal test on newpanel',rules_out='This run as selective repair evidence',unresolved='Why competence/headroom differs',next='Analyze baseline structure; no parent/data substitution or neural resume'),
            dict(outcome='numerical/timeout/technical partial',establishes='Technical incomplete study only',rules_out='Any primary conclusion',unresolved='Scientific hypotheses',next='Preserve partial and first refusal, diagnose concrete defect before distinct followup')],
        budget=budget,independent_audit='Complete independent truth/control/gate/numeric/call/patch/hash audit; partial path alwaysUNEVALUABLE',
        claims_excluded=['prevention during learning','new capability acquisition','independent model replication','general predictor','semantic purity proof','major novel contribution'],
        earlier_failed_verdicts_unchanged=True)
    planfile='protocols/qwen_task_identity_causal_v110_analysis_plan.json';put(planfile,plan)
    starts=['experiments/task_identity_causal_UNFROZEN_20261219.py','tools/analyze_task_identity_UNFROZEN_20261219.py',
        'tools/analyze_task_identity_partial_UNFROZEN_20261219.py','tools/check_task_identity_auditor_fixture_UNFROZEN_20261219.py',
        'tools/prepare_task_identity_v110.py','tools/build_kaggle_task_identity_UNFROZEN_20261219.py',
        'notebooks/kaggle_task_identity_wrapper_UNFROZEN_20261219.py']
    sources=sorted(set(closure(starts)+[datafile,planfile,complete,partial,guards,
        'results/task_identity_independent_auditor_cycle_UNFROZEN_20261219.json',
        'results/task_identity_primary_literature_and_control_revision_20261219.json']))
    manifest={n:sha(ROOT/n) for n in sources}
    for n in sources:
        assert Path(n).suffix in ('.json','.py') and '.secrets' not in Path(n).parts
        if n.endswith('.py'):ast.parse((ROOT/n).read_text(),filename=n)
    old=read('protocols/qwen_fixed_batch_dense_diagnostic_v109.json')
    p=dict(protocol='qwen_task_identity_causal_v110',frozen=True,UNFROZEN=False,experiment_kind='actual_neural_research',synthetic_fixture=False,
        **{k:old[k] for k in ('model','revision','required_runtime_versions','whole_public_named_sha256','tokenizer_files_sha256','all_special_token_ids')},
        seed=110110,no_training=True,one_global_seconds=660,child_seconds=720,platform_seconds=1200,
        maximum_batch=4,generation_cap=32,pad_token_id=151643,conditions=list(design.CONDITIONS),
        forced_numerical_prefixes=[list(v) for v in FORCED],data_file=datafile,data_sha256=sha(ROOT/datafile),
        data_generator_UNFROZEN_label_is_immutable_historical_byte=True,
        analysis_plan_file=planfile,analysis_plan_sha256=sha(ROOT/planfile),
        requested_kernel='PRIVATE_PARENT_716e16a85858',submission_receipt='results/kaggle_v110_submission.json',
        parents=[dict(kernel=REF.rsplit('/',1)[0],exact_ref=REF,exact_version=1,archive_bytes=ARCHIVE_BYTES,archive_sha256=ARCHIVE_SHA,states=SPECS)],
        native_uncompressed_cap_bytes=128*1024**2,full_uncompressed_cap_bytes=2*1024**3,scientific_sources=manifest)
    pf='protocols/qwen_task_identity_causal_v110.json';put(pf,p)
    put('results/task_identity_v110_final_integration.json',dict(recorded_utc=datetime.now(timezone.utc).isoformat(),passed=True,
        no_neural_or_provider_execution=True,counts=counts,budget=budget,source_closure_count=len(sources),
        full_and_partial_CPU_fixtures_pass=True,source_sha256=manifest,old_V109_all39_sources_unchanged=True,
        actual_hooked_neural_runtime_still_unvalidated=True,fresh_resource_admission_still_required=True))
    put('results/task_identity_v110_freeze.json',dict(recorded_utc=datetime.now(timezone.utc).isoformat(),
        frozen_before_any_V110_neural_output=True,all_sources=manifest|{pf:sha(ROOT/pf)},core_source_manifest=manifest,
        scientific_source_count=len(manifest),complete_and_partial_CPU_fixtures_pass=True,NO_ALLOCATION=True))
    assert not {'torch','transformers'}&set(sys.modules)
    print(json.dumps(dict(frozen=True,scientific_files=len(manifest),generation_count=4608,conditional_seconds=budget['conditional_scientific_seconds'],NO_ALLOCATION=True)))

if __name__=='__main__':main()
