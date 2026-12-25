"""Remote notebook cell only; never execute locally. One child, no retry."""
import hashlib,json,os,shutil,subprocess,sys,time,zipfile
from pathlib import Path
import torch
assert Path('/kaggle/input').is_dir() and torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
assert time.monotonic()-SESSION_START<250
assert protocol_name=='qwen_task_identity_causal_v110'
protocol_path=source_root/'protocols'/f'{protocol_name}.json'
assert hashlib.sha256(protocol_path.read_bytes()).hexdigest()==protocol_sha256
marker=Path('SCIENTIFIC_STARTED.json');assert not marker.exists(),'Never reexecute a scientific child'
marker.write_text(json.dumps(dict(one_child_only=True,session_seconds=time.monotonic()-SESSION_START)))
started=time.monotonic();returncode=None;timed_out=False;output=source_root/'output'
try:
    with Path('execution.log').open('w') as log:
        result=subprocess.run([sys.executable,'-u',str(source_root/'experiments/task_identity_causal_UNFROZEN_20261219.py'),
            '--output',str(output),'--protocol',str(protocol_path)],stdout=log,stderr=subprocess.STDOUT,
            timeout=720,cwd=source_root,env=os.environ.copy())
    returncode=result.returncode
except subprocess.TimeoutExpired:timed_out=True
finally:
    summary=dict(child_wall_seconds=time.monotonic()-started,session_seconds=time.monotonic()-SESSION_START,
        returncode=returncode,child_timed_out=timed_out,scientific_global_self_cap_seconds=660,child_cap_seconds=720,
        native_platform_timeout_requested_seconds=1200,provider='Kaggle',scientific_source_hashes=source_manifest,
        embedded_file_hashes=embedded_manifest,all_phases_share_one_scientific_clock=True,protocol=protocol_name,
        protocol_sha256=protocol_sha256,all17_conditions_required=True)
    Path('execution_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    native_files=[p for p in output.rglob('*') if p.is_file() and p.suffix=='.json'] if output.exists() else []
    full_files=[p for p in source_root.rglob('*') if p.is_file() and p!=source_root/'submission_sources.json']
    extras=['execution.log','execution_summary.json','submission_sources.json','SCIENTIFIC_STARTED.json']
    assert not any(p.is_symlink() for p in full_files)
    assert sum(p.stat().st_size for p in native_files)<=128*1024**2
    assert sum(p.stat().st_size for p in full_files)+sum(Path(n).stat().st_size for n in extras)<=2048*1024**2
    def archive(name,entries):
        with zipfile.ZipFile(name,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for path,relative in entries:
                info=zipfile.ZipInfo.from_file(path,relative);info.compress_type=zipfile.ZIP_DEFLATED;info._compresslevel=1
                with path.open('rb') as source,z.open(info,'w',force_zip64=True) as target:shutil.copyfileobj(source,target,1024**2)
    # Native contains only output JSONs, exactly as the complete CPU fixture.
    # Root logs/summary/source receipts remain official extras and in full ZIP.
    archive('native_records.zip',[(p,'native/'+str(p.relative_to(output))) for p in native_files])
    archive('pilot_results.zip',[(p,str(p.relative_to(source_root))) for p in full_files]+[(Path(n),n) for n in extras])
    manifest={}
    for name in ('native_records.zip','pilot_results.zip'):
        with Path(name).open('rb') as f:checksum=hashlib.file_digest(f,'sha256').hexdigest()
        manifest[name]=dict(bytes=Path(name).stat().st_size,sha256=checksum)
    Path('archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(child_returncode=returncode,child_timed_out=timed_out,archive_manifest=manifest)))
