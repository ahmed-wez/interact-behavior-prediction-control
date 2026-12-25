"""Independently audit staged training, all four measured checkpoints and behavior."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from tokenizers import Tokenizer
from audit_date_training_arm import audit as audit_training
from audit_date_endpoint_numerics import replay_cells
from audit_date_endpoint_generations import read_stage as generation_stage
from date_acquisition_arm import load_training_data
from staged_rule_measurement import load_panels
from date_acquisition_retention import panel as retention
from date_tile_structural_transfer import panel as named
from audit_date_training_arm import fingerprint, PARAMS
from operand_training_evidence import read_event
from io import BytesIO
from audit_staged_rule_data import answer as independent_answer
from date_acquisition_retention import transitions
from task_identity_numerics_UNFROZEN_20261219 import FORCED


def read(path):
    return json.loads(path.read_bytes())


def audit(raw):
    native=raw/'native'
    spec=read(native/'protocol.json')
    name=spec['protocol']
    assert name in ('staged_rule_curriculum_251225','staged_rule_shuffled_251225')
    assert spec['order']==('curriculum' if name=='staged_rule_curriculum_251225' else 'shuffled')
    source=ROOT/'protocols'/f'{name}.json'
    done=read(native/'complete.json')
    assert spec==read(source) and done['protocol_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    summary=read(raw/'execution_summary.json')
    assert summary['returncode']==0 and not summary['child_timed_out'] and 0<done['elapsed_seconds']<=660
    base=read(ROOT/'protocols/operand_v113_common_dec23.json')
    env=read(native/'environment.json')
    parent=base['qualified_parent']
    assert env['parent']=={k:parent[k] for k in ('ref','named_sha256','checkpoint_sha256')}
    assert env['environment']['whole_public_named_sha256']==base['cache_identity']['public_sha256']
    tokpath=ROOT/'cache/interface_tokenizers/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots'/base['revision']/'tokenizer.json'
    assert hashlib.sha256(tokpath.read_bytes()).hexdigest()==base['tokenizer_files_sha256']['tokenizer.json']
    tok=Tokenizer.from_file(str(tokpath))
    family,seed,arm=spec['family'],spec['training_seed'],spec['arm']
    assert (family,seed,arm)==('Citrine',251225,'ordinary')
    cohort=spec['training_cohort']
    panel=spec['confirmation_panel']
    pins=spec['scientific_sources']
    schedule,probes=load_training_data(ROOT/cohort,pins[cohort],family,seed)
    panels=load_panels(ROOT/panel,pins[panel])
    label_path='protocols/staged_rule_acquisition_251225/confirmation_labels.json'
    assert hashlib.sha256((ROOT/label_path).read_bytes()).hexdigest()==spec['analysis_inputs'][label_path]
    labels=read(ROOT/label_path)
    old=retention()
    for group,rows in [('named',labels['named']),('component',labels['component']),('retention',old)]:
        assert panels[group]==[{k:r[k] for k in ('case_id','prompt')} for r in rows]
        if group!='retention':
            assert all(independent_answer(r['prompt'])==r['answer'] for r in rows)
    from stream_date_training_audit import audit_archive
    train=audit_archive(raw/'pilot_results.zip',schedule,probes,family,seed,arm,pins[cohort],parent['named_sha256'])
    arm_done=read(native/'arm_complete.json')
    expected=dict(family=family,seed=seed,arm=arm,updates=96,cohort_sha256=pins[cohort],
                  confirmation_sha256=pins[panel],before_sha256=parent['named_sha256'],
                  after_sha256=train['endpoint_sha256'])
    assert all(arm_done[k]==v for k,v in expected.items()) and done['updates']==96
    ends={}
    stages={}
    fixture=read(ROOT/base['fixture'])
    stage_weights={'before':expected['before_sha256'],'after':expected['after_sha256']}
    with ZipFile(raw/'pilot_results.zip') as archive:
        for step in (24,56):
            prefix=f'output/checkpoint_weights_{step}/'
            members=[n for n in archive.namelist() if n.startswith(prefix)]
            assert members==[prefix+f'0000_{step:03d}_checkpoint.zip']
            event=read_event(BytesIO(archive.read(members[0])))
            assert (event['index'],event['step'],event['event'])==(0,step,'checkpoint')
            state=event['value']
            assert set(state['parameters'])==set(PARAMS)
            digest=fingerprint([state['parameters'][k] for k in PARAMS])
            assert digest==state['named_sha256']
            stage_weights['step'+str(step)]=digest
        for stage,state in [('before',0),('step24',24),('step56',56),('after',96)]:
            selected=panels if stage in ('before','after') else {'component':panels['component']}
            report=read(native/stage/'numerics/checks.json')
            numbers=replay_cells(archive,f'output/{stage}/numerics',report,state,fixture['ids'],FORCED)
            ends[stage],inputs=generation_stage(native/stage,stage,selected,tok,stage_weights[stage],
                                               expected_count=sum(map(len,selected.values())),expected_state=state)
            stages[stage]=dict(numerics=numbers,inputs=inputs)
    scores={}
    for stage,groups in ends.items():
        scores[stage]={}
        for group,rows in labels.items():
            if group not in groups:
                continue
            buckets={}
            for row in rows:
                seq=groups[group][row['case_id']]
                if isinstance(seq,dict):
                    seq=seq['tokens']
                bucket=buckets.setdefault(row['group'],dict(n=0,correct=0))
                bucket['n']+=1
                bucket['correct']+=seq==list(((26884,151645),(5002,151645))[row['answer']])
            scores[stage][group]=buckets
    kept=transitions(old,ends['before']['retention'],ends['after']['retention'])
    regressions=sum(v['regressed'] for v in kept.values())
    preserved=sum(v['preserved'] for v in kept.values())
    named_scores=scores['after']['named']
    changes={}
    for group,rows in labels.items():
        table=dict(repaired=0,regressed=0,preserved=0,persistent_error=0)
        for row in rows:
            target=list(((26884,151645),(5002,151645))[row['answer']])
            def tokens(stage):
                seq=ends[stage][group][row['case_id']]
                return seq['tokens'] if isinstance(seq,dict) else seq
            before,after=tokens('before')==target,tokens('after')==target
            key=('preserved' if after else 'regressed') if before else ('repaired' if after else 'persistent_error')
            table[key]+=1
        changes[group]=table
    active_repairs=sum(ends['before']['named'][r['case_id']]!=list(((26884,151645),(5002,151645))[r['answer']])
                       and ends['after']['named'][r['case_id']]==list(((26884,151645),(5002,151645))[r['answer']])
                       for r in labels['named'] if r['group']=='active')
    gates=dict(active_exact=named_scores['active']['correct']==64,
               original_exact=named_scores['original']['correct']==64,
               all_components_exact=all(v['correct']==8 for v in scores['after']['component'].values()),
               genuinely_new_active_repair=active_repairs>0,
               all_80_starting_retention_preserved=preserved==80)
    assert sum(len(rows) for groups in ends.values() for rows in groups.values())==512
    return dict(complete=True,scientific_seconds=done['elapsed_seconds'],training=train,stages=stages,
                scores=scores,changes=changes,active_repairs=active_repairs,retention=kept,regressions=regressions,gates=gates,
                candidate_complete_panel=all(gates.values()),arm_identity=expected)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),allow_nan=False))
