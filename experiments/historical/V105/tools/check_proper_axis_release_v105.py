"""Read-only four-carrier/source/identity/cap audit; no provider or NN work."""
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone
import ast,base64,hashlib,io,json,stat,sys,zipfile
from proper_axis_source_closure_v105 import closure
ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(cohort):
    assert type(cohort) is int and cohort in (1,2,3,4)
    rp=ROOT/f'results/proper_axis_interaction_v105_cohort{cohort}_kaggle_release.json';r=json.loads(rp.read_text())
    freeze=json.loads((ROOT/r['freeze_file']).read_text());assert sha(ROOT/r['freeze_file'])==r['freeze_sha256']
    assert freeze['frozen_before_any_V105_neural_output'] and freeze['all_four_cohorts_frozen_together']
    for n,h in freeze['all_sources'].items():assert sha(ROOT/n)==h
    pf=ROOT/'protocols/qwen_proper_axis_interaction_v105.json';p=json.loads(pf.read_text())
    assert p['frozen'] and p['no_training'] and p['numerical_gradients_only']
    assert p['scientific_sources']==r['scientific_sources'] and sha(pf)==r['protocol_sha256']
    assert p['model']=='Qwen/Qwen2.5-0.5B-Instruct' and p['revision']=='7ae557604adf67be50417f59c2c2f167def9a775'
    assert p['methods']==['additive','receiver_A','receiver_B','symmetric','cubic'] and len(p['pairs'])==8
    assert p['cohorts']=={'1':[[0,3],[3,0]],'2':[[1,4],[4,1]],'3':[[2,5],[5,2]],'4':[[0,6],[6,0]]}
    assert [p[k] for k in ('maximum_seconds','hard_timeout_seconds','platform_timeout_seconds')]==[660,720,1200]
    assert p['generation_cap']==32 and p['all_four_cohorts_required']
    assert len(p['parents'])==7 and len({v['kernel'] for v in p['parents']})==7
    assert all(v['kernel'].startswith('PRIVATE_PARENT_cee4cfcdb857') and v['exact_version']==1 for v in p['parents'])
    assert sha(ROOT/p['data_file'])==p['data_sha256']
    assert sha(ROOT/p['analysis_plan_file'])==p['analysis_plan_sha256']
    assert sha(ROOT/p['runtime_budget_file'])==p['runtime_budget_sha256']
    folder=ROOT/r['folder'];assert folder.parent==ROOT/'build'
    assert sha(folder/'experiment.ipynb')==r['notebook_sha256'] and sha(folder/'kernel-metadata.json')==r['metadata_sha256']
    metadata=json.loads((folder/'kernel-metadata.json').read_text())
    assert metadata['id']==r['requested_ref']==p['cohort_provider_refs'][str(cohort)]
    assert metadata['title']==metadata['id'].split('/')[1]
    assert metadata['is_private'] is True and metadata['enable_gpu'] is True and metadata['enable_internet'] is True
    assert metadata['machine_shape']=='NvidiaTeslaT4' and metadata['kernel_sources']==[v['kernel'] for v in p['parents']]
    assert all(not metadata[k] for k in ('dataset_sources','model_sources','competition_sources'))
    nb=json.loads((folder/'experiment.ipynb').read_text());assert len(nb['cells'])==5;assignments={}
    for cell in nb['cells']:
        assert cell['cell_type']=='code' and cell['execution_count'] is None and not cell['outputs']
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
                name=node.targets[0].id
                if name in ('source_zip_b64','source_manifest','embedded_manifest','protocol_name','protocol_sha256','cohort'):
                    assert name not in assignments;assignments[name]=ast.literal_eval(node.value)
    assert assignments['cohort']==r['cohort']==cohort
    assert assignments['protocol_name']==p['protocol'] and assignments['protocol_sha256']==r['protocol_sha256']
    assert assignments['source_manifest']==p['scientific_sources'] and assignments['embedded_manifest']==r['all_embedded_files']
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(assignments['source_zip_b64'],validate=True))) as z:
        entries=z.infolist();assert len(entries)==len(r['all_embedded_files'])==len(set(z.namelist()))<256
        assert sum(v.file_size for v in entries)<32*1024**2 and z.testzip() is None
        assert set(z.namelist())==set(r['all_embedded_files'])
        for v in entries:
            n=PurePosixPath(v.filename)
            assert not n.is_absolute() and '..' not in n.parts and '.secrets' not in n.parts
            assert '\\' not in v.filename and n.suffix in ('.py','.json') and not stat.S_ISLNK(v.external_attr>>16)
            body=z.read(v);assert hashlib.sha256(body).hexdigest()==r['all_embedded_files'][v.filename] and body==(ROOT/v.filename).read_bytes()
        transitive=closure([n for n in r['all_embedded_files'] if n.endswith('.py')])
        assert set(transitive)<=set(r['all_embedded_files'])
    wrapper=(ROOT/'notebooks/kaggle_proper_axis_interaction_v105_wrapper.py').read_text()
    assert ''.join(nb['cells'][-1]['source'])==wrapper and wrapper.count('subprocess.run(')==1
    assert 'timeout=720' in wrapper and 'assert not marker.exists()' in wrapper
    assert 'scientific_global_self_cap_seconds=660' in wrapper and '1280*1024**2' in wrapper and '512*1024**2' in wrapper
    tree=ast.parse(wrapper)
    call=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='subprocess' and n.func.attr=='run')
    flags={n.value for n in call.args[0].elts if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value.startswith('--')}
    collector=ast.parse((ROOT/'experiments/qwen_proper_axis_interaction_v105.py').read_text())
    parser={n.args[0].value for n in ast.walk(collector) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument' and n.args and isinstance(n.args[0],ast.Constant)}
    assert flags==parser=={'--output','--protocol-sha256','--cohort'}
    fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='native_member')
    scope={};exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'native_fixture','exec'),scope)
    keep=scope['native_member'];assert keep(Path('output/forecasts.json')) and keep(Path('output/geometry/geometry.json'))
    assert not keep(Path('output/geometry/A_0_logits.npy')) and not keep(Path('output/primitive_trace.json')) and not keep(Path('output/oracle_requests.json'))
    assert sha(ROOT/'tools/build_kaggle_proper_axis_interaction_v105.py')==r['builder_sha256']
    assert not {'torch','transformers'}&set(sys.modules)
    return dict(cohort=cohort,passed=True,scientific_files=len(r['scientific_sources']),embedded_files=len(r['all_embedded_files']),
        source_only=True,all_frozen_hashes_embedded_bytes_import_closure_CLI_verified=True,
        private_T4_seven_exact_private_parent_archives=True,no_binary_or_credentials_uploaded=True,
        all_five_methods_all_four_cohorts_unchanged=True,global660_child720_platform1200=True,
        no_provider_RPC_allocation_or_neural_backend=True,release_sha256=sha(rp))


if __name__=='__main__':
    result=dict(observed_utc=datetime.now(timezone.utc).isoformat(),cohorts=[verify(c) for c in (1,2,3,4)],passed=True)
    out=ROOT/'results/proper_axis_interaction_v105_release_checks_20261210.json'
    with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))
