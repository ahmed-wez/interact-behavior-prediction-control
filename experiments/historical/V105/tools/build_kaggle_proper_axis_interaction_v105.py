"""Build four source-only private T4 carriers; never allocate or submit."""
from pathlib import Path
from datetime import datetime,timezone
import ast,base64,hashlib,io,json,zipfile
ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ff='results/proper_axis_interaction_v105_freeze.json';freeze=json.loads((ROOT/ff).read_text())
    assert freeze['frozen_before_any_V105_neural_output']
    for n,h in freeze['all_sources'].items():assert sha(ROOT/n)==h
    pf='protocols/qwen_proper_axis_interaction_v105.json';p=json.loads((ROOT/pf).read_text())
    assert p['frozen'] and p['no_training'] and p['numerical_gradients_only']
    assert [p[k] for k in ('maximum_seconds','hard_timeout_seconds','platform_timeout_seconds')]==[660,720,1200]
    assert len(p['parents'])==7 and all(x['exact_version']==1 for x in p['parents'])
    files={n:(ROOT/n).read_bytes() for n in freeze['all_sources']};files[ff]=(ROOT/ff).read_bytes()
    assert len(files)<256 and sum(map(len,files.values()))<32*1024**2
    for n,b in files.items():
        path=Path(n);assert not path.is_absolute() and '..' not in path.parts and '.secrets' not in path.parts
        assert path.suffix in ('.py','.json')
        if path.suffix=='.py':ast.parse(b)
    payload=io.BytesIO()
    with zipfile.ZipFile(payload,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n,b in files.items():z.writestr(n,b)
    embedded={n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
    encoded=base64.b64encode(payload.getvalue()).decode();releases=[]
    for cohort in (1,2,3,4):
        ref=p['cohort_provider_refs'][str(cohort)];cells=[]
        def cell(source):
            ast.parse(source);cells.append(dict(cell_type='code',execution_count=None,metadata={},outputs=[],id='cell'+str(len(cells)),source=source.splitlines(keepends=True)))
        cell("import time,os,sys,subprocess\nSESSION_START=time.monotonic()\nos.environ.update(HF_HUB_DISABLE_TELEMETRY='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')\nsubprocess.run([sys.executable,'-m','pip','install','-q','numpy==2.1.3','transformers==4.57.1','huggingface-hub==0.36.0','safetensors==0.6.2'],check=True,timeout=120)\n")
        cell("from pathlib import Path\nimport hashlib,json,zipfile,shutil\nsource_root=Path('/kaggle/working/pilot_source')\nassert not source_root.exists(),'Fresh carrier; NEVER reexecute'\nsource_root.mkdir()\n")
        cell('import base64,io,stat\nsource_zip_b64='+repr(encoded)+f"\nwith zipfile.ZipFile(io.BytesIO(base64.b64decode(source_zip_b64,validate=True))) as z:\n    entries=z.infolist()\n    assert len(entries)=={len(files)} and sum(e.file_size for e in entries)<32*1024**2\n    assert len({{e.filename for e in entries}})==len(entries)\n    for e in entries:\n        path=Path(e.filename)\n        assert not path.is_absolute() and '..' not in path.parts and '.secrets' not in path.parts and path.suffix in ('.py','.json') and not stat.S_ISLNK(e.external_attr>>16)\n        target=source_root/path;target.parent.mkdir(parents=True,exist_ok=True)\n        with target.open('xb') as f:f.write(z.read(e))\ndel source_zip_b64\n")
        cell('embedded_manifest='+repr(embedded)+'\nsource_manifest='+repr(p['scientific_sources'])+'\nprotocol_name='+repr(p['protocol'])+'\nprotocol_sha256='+repr(sha(ROOT/pf))+'\ncohort='+repr(cohort)+"\nfor n,h in embedded_manifest.items():assert hashlib.sha256((source_root/n).read_bytes()).hexdigest()==h\nPath('submission_sources.json').write_text(json.dumps(source_manifest,indent=2)+'\\n')\n(source_root/'submission_sources.json').write_text(json.dumps(source_manifest,indent=2)+'\\n')\n")
        cell((ROOT/'notebooks/kaggle_proper_axis_interaction_v105_wrapper.py').read_text())
        folder=ROOT/'build'/ref.split('/')[1];folder.mkdir(exist_ok=False)
        notebook=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python3')),cells=cells)
        metadata=dict(id=ref,title=ref.split('/')[1],code_file='experiment.ipynb',language='python',kernel_type='notebook',is_private=True,
            enable_gpu=True,enable_internet=True,machine_shape='NvidiaTeslaT4',dataset_sources=[],kernel_sources=[x['kernel'] for x in p['parents']],model_sources=[],competition_sources=[])
        for name,v in [('experiment.ipynb',notebook),('kernel-metadata.json',metadata),('source-manifest.json',p['scientific_sources']),('embedded-file-manifest.json',embedded)]:
            (folder/name).write_text(json.dumps(v,indent=2)+'\n')
        release=dict(prepared_utc=datetime.now(timezone.utc).isoformat(),source_only=True,unsubmitted=True,cohort=cohort,requested_ref=ref,
            protocol_name=p['protocol'],protocol_sha256=sha(ROOT/pf),folder=str(folder.relative_to(ROOT)),notebook_sha256=sha(folder/'experiment.ipynb'),
            metadata_sha256=sha(folder/'kernel-metadata.json'),scientific_sources=p['scientific_sources'],all_embedded_files=embedded,
            private_T4=True,exact_own_private_parents=p['parents'],no_credentials_or_checkpoint_binary_upload=True,
            one_global_self660_child720_platform1200=True,all_four_cohorts_required=True,freeze_file=ff,freeze_sha256=sha(ROOT/ff),
            builder_sha256=sha(Path(__file__)),actual_resource_admission_still_required=True)
        dest=ROOT/f'results/proper_axis_interaction_v105_cohort{cohort}_kaggle_release.json'
        with dest.open('x') as f:json.dump(release,f,indent=2);f.write('\n')
        releases.append(dict(cohort=cohort,requested_ref=ref,notebook_bytes=(folder/'experiment.ipynb').stat().st_size))
    print(json.dumps(dict(source_only=True,cohorts=releases,scientific_files=len(p['scientific_sources']),embedded_files=len(embedded),NO_ALLOCATION=True)))


if __name__=='__main__':main()
