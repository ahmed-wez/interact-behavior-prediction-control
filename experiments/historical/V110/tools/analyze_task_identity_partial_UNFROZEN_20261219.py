"""Bounded partial forensics; primary is ALWAYS UNEVALUABLE.

Never substitute this report for the complete auditor or resume neural work.
No model/backend/provider operations. Preserve missing final identity explicitly.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,sys,zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tools')]
from analyze_task_identity_UNFROZEN_20261219 import Evidence
import task_identity_audit_math_UNFROZEN_20261219 as math


def verify(native,full_zip,protocol_path,tokenizer_path,synthetic=False):
    assert not {'torch','transformers'}&set(sys.modules)
    e=Evidence(native,full_zip);p=json.loads(Path(protocol_path).read_text())
    assert p==e.json('protocol.json') and p['frozen'] and p['UNFROZEN'] is False
    assert p.get('synthetic_fixture',False)==synthetic
    execution_missing=not (Path(native)/'execution.json').exists()
    if execution_missing:
        summary=json.loads((Path(native).parent/'execution_summary.json').read_text())
        assert summary['child_timed_out'] or summary['returncode'] not in (0,None)
        ex=None
    else:
        ex=e.json('execution.json');assert ex['complete'] is False
        assert ex.get('synthetic_fixture',False)==synthetic
        assert ex['no_training'] and ex['no_partial_neural_resume']
    if not synthetic:
        assert p['experiment_kind']=='actual_neural_research'
        receipt=json.loads((ROOT/p['submission_receipt']).read_text())
        retrieval=json.loads((Path(native).parent/'retrieval_receipt.json').read_text())
        assert receipt['accepted'] and not receipt['acceptance_uncertain']
        assert receipt['requested_ref']==p['requested_kernel'] and retrieval['ref']==receipt['exact_ref']
        assert retrieval['complete'] and retrieval['finished']
    for name,h in p['scientific_sources'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==hashlib.sha256(e.z.read(name)).hexdigest()==h
    data=e.json('dataset.json');assert data==json.loads((ROOT/p['data_file']).read_text())
    assert hashlib.sha256((ROOT/p['data_file']).read_bytes()).hexdigest()==p['data_sha256']
    rows={r['case_id']:r for rr in data['groups'].values() for r in rr}
    from tokenizers import Tokenizer
    assert hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest()==p['tokenizer_files_sha256']['tokenizer.json']
    tok=Tokenizer.from_file(str(tokenizer_path));available={};count=0
    for state,conditions in [('initial',['unchanged']),('endpoint',math.CONDITIONS)]:
        for condition in conditions:
            for layout in math.LAYOUTS:
                name='generation_'+state+'_'+condition+'_'+layout+'.json'
                if not (Path(native)/name).exists():continue
                item=e.json(name);expected=[r['case_id'] for r in data['groups']['recipient_'+layout]]
                assert [r['case_id'] for r in item['records']]==expected
                grades=[math.grade(rows[r['case_id']],r,tok,set(p['all_special_token_ids'])) for r in item['records']]
                available[state+'/'+condition+'/'+layout]=math.summary(grades);count+=len(grades)
    numeric=[];read_errors=[]
    if (Path(native)/'numerical_all.json').exists():
        for key,value in e.json('numerical_all.json').items():
            state,condition=key.split('/');assert state in ('initial','endpoint') and condition in math.CONDITIONS
            folder='numerical_initial' if state=='initial' else 'numerical_endpoint_'+condition
            for cell in value['cells']:
                step=cell['step'];assert step in range(4) and cell['file']==f'step_{step}.npz'
                name=folder+'/'+cell['file']
                try:
                    raw=e.binary(name,32*1024**2)
                    assert len(raw)==cell['bytes'] and hashlib.sha256(raw).hexdigest()==cell['sha256']
                    arrays=e.arrays(name,32*1024**2)
                except (ValueError,EOFError,KeyError,zipfile.BadZipFile) as exc:
                    read_errors.append(dict(file=name,error_type=type(exc).__name__));continue
                ref=arrays['reference'];assert ref.shape==(8,151936) and ref.dtype in (np.float32,np.float64)
                uint=np.dtype('<u8') if ref.dtype==np.float64 else np.dtype('<u4')
                checks={}
                for field,reported in [('single_xor','batch4_vs_native_single'),('uncached_xor','cached_vs_uncached_batch4')]:
                    if field not in arrays:continue
                    other=np.bitwise_xor(ref.view(uint),arrays[field]).view(ref.dtype)
                    error=float(np.max(np.abs(ref.astype(np.float64)-other)));same=bool(np.array_equal(ref.argmax(1),other.argmax(1)))
                    actual=dict(max_abs=error,argmax_same=same,passed=bool(error<=2e-4 and same))
                    assert actual==cell['checks'][reported];checks[reported]=actual
                numeric.append(dict(state=state,condition=condition,step=step,checks=checks))
    final_missing=not (Path(native)/'parameter_integrity.json').exists()
    from task_identity_parent_UNFROZEN_20261219 import SPECS
    parent_binaries={}
    for state,spec in SPECS.items():
        name='output/checkpoints/'+state+'.npz'
        if name not in e.z.namelist():parent_binaries[state]=dict(available=False);continue
        body=e.binary('checkpoints/'+state+'.npz',40*1024**2)
        assert len(body)==spec['bytes'] and hashlib.sha256(body).hexdigest()==spec['sha256']
        parent_binaries[state]=dict(available=True,binary_sha256=spec['sha256'])
    if not final_missing:
        from task_identity_parent_UNFROZEN_20261219 import SPECS
        identity=e.json('parameter_integrity.json')
        assert identity['final_selected_named_sha256']==SPECS['endpoint']['named_sha256']
        assert identity['whole_public_named_sha256']==p['whole_public_named_sha256']
    result=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),partial_forensic_verification_complete=not bool(read_errors),
        synthetic_fixture=synthetic,scientific_execution_complete=False,primary_status='UNEVALUABLE',
        available_generation_records_redecoded=count,available_generation_tables=available,
        available_numeric_cells_reconstructed=numeric,numeric_read_errors=read_errors,
        final_parameter_hash_missing=final_missing,missing_conditions_NOT_imputed=True,
        parent_checkpoint_binaries=parent_binaries,execution_record_missing=execution_missing,
        no_neural_resume_or_regrading=True,execution=ex,
        scope='Available committed records only; no claim that all operations, costs or final parameter identity are verified.')
    e.z.close();return result


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--native',required=True);a.add_argument('--full-zip',required=True)
    a.add_argument('--protocol',required=True);a.add_argument('--tokenizer-json',required=True);a.add_argument('--output',required=True)
    a.add_argument('--synthetic-fixture',action='store_true');x=a.parse_args();out=Path(x.output);assert not out.exists()
    result=verify(x.native,x.full_zip,x.protocol,x.tokenizer_json,x.synthetic_fixture)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('partial_forensic_verification_complete','primary_status','available_generation_records_redecoded','final_parameter_hash_missing')}))
