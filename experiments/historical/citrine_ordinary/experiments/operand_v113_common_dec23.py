"""Export only the pinned V113 operand histories after numerical qualification."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main(protocol, output):
    from v43_full_selected_overlay_v94 import remote_guard, attach
    remote_guard()
    started = time.monotonic()
    def check():
        if time.monotonic()-started >= 660:
            raise TimeoutError("global scientific deadline")

    from acquisition_parent_mount_UNFROZEN import load_endpoint, NAMES
    from continued_learning_model_v96 import load_public, named_sha
    from independent_function_acquisition_runtime_UNFROZEN_20261220 import Runtime, Ledger
    from independent_site_learning_data_UNFROZEN_20261218 import row
    from independent_operator_foundation_v83 import scene
    from serial_counterbalanced_training import counterbalance
    from serial_state_archive import write_cache, ordered_histories
    from serial_tree_qualification import build_qualified_tree_store as build_qualified_store
    from serial_precision_trunk import PrecisionTrunk as FrozenTrunk
    from structural_parent_verification_UNFROZEN_20261219 import put
    from task_identity_numerics_UNFROZEN_20261219 import FORCED

    p = json.loads(protocol.read_text())
    assert p['updates']==0 and p['seed']==181110 and p['frozen']
    assert [p[k] for k in ('one_global_seconds','child_seconds','platform_seconds')]==[660,720,1200]
    assert output.resolve().is_relative_to(Path('/kaggle/working'))
    assert shutil.disk_usage('/kaggle/working').free>=8*1024**3
    for name, digest in p['scientific_sources'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    output.mkdir(parents=True,exist_ok=False)
    put(output/'protocol.json',p)
    model,tok,env = load_public(p,check)
    assert tuple(attach(model))==NAMES
    parent = load_endpoint(model,p['qualified_parent'],p['seed'],check)
    put(output/'environment.json',dict(environment=env,parent=parent))
    data = json.loads((ROOT/p['data_file']).read_text())
    data = counterbalance(data)
    rt = Runtime(model,tok,data,check,Ledger())
    fixture = json.loads((ROOT/p['fixture']).read_text())
    ids = fixture['ids']
    assert rt.width==fixture['width'] and [rt.tokens[k] for k in ids]==fixture['inputs']
    assert fixture['prefixes']==list(map(list,FORCED))
    panels = [('historical',ids,rt.width)]
    for label,seed,partition in [('fresh',p['numerical_scene_seed'],'serial_numeric_dec22'),
                                 ('holdout',p['holdout_seed'],'serial_precision_holdout_dec22'),
                                 ('untouched',p['operand_witness_seed'],'operand_cache_dec23')]:
        fresh = []
        for i in range(8):
            r = row(scene(seed,i,partition),'world',
                    i%2,(i//2)%2,i%4,i%2,'query_first',i%2)
            k = r['case_id']
            sequence = tok.encode(r['prompt'],add_special_tokens=False)
            assert k not in rt.rows and tuple(sequence) not in rt.prompt_lookup
            rt.rows[k] = dict(r,group='numerical_only')
            rt.tokens[k] = sequence
            rt.prompt_lookup[tuple(sequence)] = k
            fresh.append(k)
        panels.append((label,fresh,max(rt.width,max(len(rt.tokens[k]) for k in fresh))))
    put(output/'input_token_ids.json',rt.tokens)
    put(output/'target_token_ids.json',rt.targets)

    keys, history_sha = ordered_histories(tuple(row) for row in p['requested_histories'])
    assert history_sha == p['ordered_history_sha256'] and len(keys) == 6624
    assert all(len(key) <= 512 for key in keys)
    requested = set(keys)
    assert all(tuple(rt.tokens[k]) not in requested for k in panels[-1][1])
    identity = p['cache_identity']
    selected = {n: model.get_parameter(n) for n in NAMES}
    assert named_sha(selected) == parent['named_sha256'] == identity['parent_sha256']
    assert env['whole_public_named_sha256'] == identity['public_sha256']
    assert p['revision'] == identity['public_revision']
    assert all(p['scientific_sources'][f] == h for f,h in identity['precision_sources'].items())
    trunk = FrozenTrunk(model)
    with trunk.convention():
        states = build_qualified_store(rt, panels, requested, output/'numerical')
    check()
    assert named_sha(selected) == identity['parent_sha256']
    manifest = write_cache(output/'frozen_cache', {k: states[k] for k in keys}, identity)
    assert manifest['history_sha256'] == history_sha
    check()
    put(output/'complete.json', dict(cache_manifest=manifest, elapsed_seconds=time.monotonic()-started))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    main(args.protocol,args.output)
