"""Remote notebook cell ONLY. AST-check locally; NEVER execute locally."""
import hashlib,json,os,shutil,subprocess,sys,time,zipfile
from pathlib import Path
import torch

assert Path('/kaggle/input').is_dir() and torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
assert time.monotonic()-SESSION_START<250
assert protocol_name=='qwen_proper_axis_interaction_v105' and cohort in (1,2,3,4)
assert hashlib.sha256((source_root/'protocols'/f'{protocol_name}.json').read_bytes()).hexdigest()==protocol_sha256
marker=Path('SCIENTIFIC_STARTED.json');assert not marker.exists(),'Never reexecute a cohort'
marker.write_text(json.dumps(dict(one_child_only=True,cohort=cohort,session_seconds=time.monotonic()-SESSION_START)))
started=time.monotonic();returncode=None;timed_out=False;output=source_root/'output'
try:
    with Path('execution.log').open('w') as log:
        result=subprocess.run([sys.executable,'-u',str(source_root/'experiments/qwen_proper_axis_interaction_v105.py'),
            '--output',str(output),'--protocol-sha256',protocol_sha256,'--cohort',str(cohort)],
            stdout=log,stderr=subprocess.STDOUT,timeout=720,env=os.environ.copy())
    returncode=result.returncode
except subprocess.TimeoutExpired:
    timed_out=True
finally:
    summary=dict(child_wall_seconds=time.monotonic()-started,session_seconds=time.monotonic()-SESSION_START,
        returncode=returncode,child_timed_out=timed_out,scientific_global_self_cap_seconds=660,
        child_cap_seconds=720,native_platform_timeout_requested_seconds=1200,provider='Kaggle',cohort=cohort,
        scientific_source_hashes=source_manifest,embedded_file_hashes=embedded_manifest,
        all_phases_share_one_scientific_clock=True,protocol=protocol_name,protocol_sha256=protocol_sha256,
        all_four_cohorts_required_no_failed_cohort_retry_or_drop=True)
    Path('execution_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    def native_member(path):
        return path.suffix not in ('.pt','.safetensors','.tmp','.npy','.npz','.bin') and path.name not in ('primitive_trace.json','oracle_requests.json')
    native_files=[p for p in output.rglob('*') if p.is_file() and native_member(p)] if output.exists() else []
    full_files=[p for p in source_root.rglob('*') if p.is_file() and p.suffix!='.tmp' and p!=source_root/'submission_sources.json']
    extras=['execution.log','execution_summary.json','submission_sources.json','SCIENTIFIC_STARTED.json']
    assert not any(p.is_symlink() for p in full_files)
    assert sum(p.stat().st_size for p in native_files)+sum(Path(n).stat().st_size for n in extras)<=512*1024**2,'Native cap; retain unpacked partial evidence'
    assert sum(p.stat().st_size for p in full_files)+sum(Path(n).stat().st_size for n in extras)<=1280*1024**2,'Full cap; retain unpacked partial evidence'
    def archive(name,entries):
        with zipfile.ZipFile(name,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p,name in entries:
                info=zipfile.ZipInfo.from_file(p,name);info.compress_type=zipfile.ZIP_DEFLATED;info._compresslevel=1
                with p.open('rb') as source,z.open(info,'w',force_zip64=True) as target:shutil.copyfileobj(source,target,1024**2)
    archive('native_records.zip',[(p,'native/'+str(p.relative_to(output))) for p in native_files]+[(Path(n),n) for n in extras])
    archive('pilot_results.zip',[(p,str(p.relative_to(source_root))) for p in full_files]+[(Path(n),n) for n in extras])
    manifest={}
    for name in ('native_records.zip','pilot_results.zip'):
        with Path(name).open('rb') as f:checksum=hashlib.file_digest(f,'sha256').hexdigest()
        manifest[name]=dict(bytes=Path(name).stat().st_size,sha256=checksum)
    Path('archive_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(cohort=cohort,child_returncode=returncode,child_timed_out=timed_out,archive_manifest=manifest)))
