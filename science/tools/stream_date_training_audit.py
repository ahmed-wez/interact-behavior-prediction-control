"""Apply the unchanged training verifier with one bounded temporary event at a time."""
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from audit_date_training_arm import audit
from operand_training_evidence import read_event

MAX_EVENT_BYTES=128*1024**2


def audit_archive(archive_path, schedule, probes, family, seed, arm, cohort_sha, parent_sha):
    with ZipFile(archive_path) as archive,TemporaryDirectory(dir=Path(archive_path).parent) as temp:
        prefix='output/training/'
        entries=[i for i in archive.infolist() if i.filename.startswith(prefix)]
        assert 0<len(entries)<256 and sum(i.file_size for i in entries)<2*1024**3
        names={}
        for entry in entries:
            basename=entry.filename[len(prefix):]
            assert re.fullmatch(r'[0-9]{4}_[0-9]{3}_[a-z0-9_]+\.zip',basename)
            assert basename not in names and 0<entry.file_size<=MAX_EVENT_BYTES
            names[basename]=entry
        def read_one(path):
            info=names[path.name]
            scratch=Path(temp)/'one_event.zip'
            assert not scratch.exists()
            try:
                with archive.open(info) as source,scratch.open('xb') as target:
                    shutil.copyfileobj(source,target,1024**2)
                assert scratch.stat().st_size==info.file_size
                return read_event(scratch)
            finally:
                scratch.unlink(missing_ok=True)
        return audit(None,schedule,probes,family,seed,arm,cohort_sha,parent_sha,
                     evidence_files=[Path(n) for n in sorted(names)],read_evidence=read_one)
