"""UNFROZEN remote-only gate-projection acquisition candidate. Not submitted."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main(protocol, output):
    from v43_full_selected_overlay_v94 import remote_guard, attach
    remote_guard()
    started=time.monotonic()
    def check():
        if time.monotonic()-started>=660:
            raise TimeoutError('Global date-acquisition deadline')
    from acquisition_parent_mount_UNFROZEN import load_endpoint,NAMES
    from continued_learning_model_v96 import load_public
    from feature_generator_measurement_UNFROZEN import run_comparison_arm
    from feature_generator_contract import verify_parameters
    from continued_learning_model_v96 import named_sha
    from independent_function_acquisition_runtime_UNFROZEN_20261220 import Runtime,Ledger
    from serial_counterbalanced_training import counterbalance
    from temporal_selection_trial import store

    spec=json.loads(protocol.read_bytes())
    if (not spec['frozen'] or spec['updates']!=96 or
            [spec[k] for k in ('one_global_seconds','child_seconds','platform_seconds')]!=[660,720,1200]):
        raise ValueError('Invalid execution contract')
    if not output.resolve().is_relative_to('/kaggle/working') or shutil.disk_usage('/kaggle/working').free<8*1024**3:
        raise ValueError('Output location or disk reserve failed')
    pins=spec['scientific_sources']
    for name,digest in pins.items():
        source=(ROOT/name).resolve()
        if not source.is_relative_to(ROOT):
            raise ValueError('Source path outside package')
        with source.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError('Source identity mismatch')
    base='protocols/operand_v113_common_dec23.json'
    if pins[base]!='95f8fe95c8256a4e96a1c1109a51a173a3b9afc7df29ea44392b272d97823922':
        raise ValueError('Wrong V113 initialization specification')
    p=json.loads((ROOT/base).read_bytes())
    if any(pins.get(k)!=v for k,v in p['scientific_sources'].items()):
        raise ValueError('Inherited source identity mismatch')
    output.mkdir(parents=True,exist_ok=False)
    store(output/'protocol.json',spec)
    if spec.get('training_parameterization')!='gate_proj':
        raise ValueError('Explicit gate-projection study required')
    model,tok,env=load_public(p,check)
    public_gate_sha=named_sha(verify_parameters(model))
    if tuple(attach(model))!=NAMES:
        raise ValueError('Wrong selected layers')
    parent=load_endpoint(model,p['qualified_parent'],p['seed'],check)
    if named_sha(verify_parameters(model))!=public_gate_sha:
        raise ValueError('Private Down overlay changed public gate projections')
    store(output/'environment.json',dict(environment=env,parent=parent,
          initial_gate_named_sha256=public_gate_sha,
          initial_gates_unchanged_by_parent_overlay=True))
    rt=Runtime(model,tok,counterbalance(json.loads((ROOT/p['data_file']).read_bytes())),check,Ledger())
    fixture=json.loads((ROOT/p['fixture']).read_bytes())
    ids=fixture['ids']
    if rt.width!=fixture['width'] or [rt.tokens[k] for k in ids]!=fixture['inputs']:
        raise ValueError('Numerical probe identity mismatch')
    family,seed,arm=spec['family'],spec['training_seed'],spec['arm']
    if spec['order'] not in ('curriculum','shuffled') or seed != 251225 or arm != 'ordinary':
        raise ValueError('Wrong staged-rule comparison arm')
    schedule=spec['training_cohort']
    panel=spec['confirmation_panel']
    expected='protocols/staged_rule_acquisition_251225/'+spec['order']+'.json.gz'
    if schedule!=expected or not panel.startswith('protocols/'):
        raise ValueError('Unexpected data path')
    run_comparison_arm(rt,family,seed,arm,ROOT/schedule,pins[schedule],ROOT/panel,pins[panel],
                       ids,public_gate_sha,output)
    check()
    store(output/'complete.json',dict(elapsed_seconds=time.monotonic()-started,updates=96,
                                      protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    main(args.protocol,args.output)
