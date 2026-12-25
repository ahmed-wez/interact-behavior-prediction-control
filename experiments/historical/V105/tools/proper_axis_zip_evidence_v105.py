"""CPU-only bounded ZIP/NPY streaming; no large extraction or model loading."""
from pathlib import Path,PurePosixPath
import contextlib,hashlib,json,re,stat,zipfile
import numpy as np

FULL_CAP=1280*1024**2


class FullArchive:
    def __init__(self,path,expected_sha256):
        path=Path(path)
        assert path.is_file() and not path.is_symlink() and not path.stat().st_flags&0x40000000
        assert 0<path.stat().st_size<=FULL_CAP
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected_sha256
        self.z=zipfile.ZipFile(path);infos=self.z.infolist()
        assert len(infos)<5000 and len({v.filename for v in infos})==len(infos)
        assert sum(v.file_size for v in infos)<=FULL_CAP
        for entry in infos:
            p=PurePosixPath(entry.filename)
            assert p.parts and not p.is_absolute() and '..' not in p.parts
            assert '\\' not in entry.filename and '\x00' not in entry.filename
            assert not re.match(r'^[A-Za-z]:',entry.filename)
            assert p.as_posix()==entry.filename.rstrip('/') and not stat.S_ISLNK(entry.external_attr>>16)

    def close(self):self.z.close()

    def member_sha(self,relative):
        h=hashlib.sha256()
        with self.z.open('output/'+relative) as f:
            while chunk:=f.read(1024**2):h.update(chunk)
        return h.hexdigest()

    def json(self,relative,cap):
        name='output/'+relative;info=self.z.getinfo(name);assert info.file_size<=cap
        return json.loads(self.z.read(name))

    @contextlib.contextmanager
    def rows(self,relative):
        """Read all rows in order with a small streaming decompressor buffer."""
        with self.z.open('output/'+relative) as f:
            version=np.lib.format.read_magic(f)
            if version==(1,0):shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
            elif version==(2,0):shape,fortran,dtype=np.lib.format.read_array_header_2_0(f)
            else:raise AssertionError('Unsupported bounded NPY header')
            assert shape==(48,151936) and dtype==np.dtype('<f4') and not fortran
            count=0
            def read_row():
                nonlocal count
                assert count<48
                body=f.read(151936*4);assert len(body)==151936*4
                count+=1;return np.frombuffer(body,dtype='<f4')
            yield read_row
            assert count==48 and not f.read(1),'Every full-vocabulary geometry row required'
