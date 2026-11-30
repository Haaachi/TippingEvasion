"""Read the preserved project through stable source identities, independent of location.

Examples:
    python code/data_access.py list --contains organizer
    python code/data_access.py extract SOURCE_PATH --to local-file.json
Archives are ordinary ZIP files; the catalogue is ordinary SQLite.
"""
from pathlib import Path, PurePosixPath
import argparse, hashlib, io, json, shutil, sqlite3, zipfile

PACKAGE = Path(__file__).resolve().parents[1]

class Archive:
    def __init__(self, package=PACKAGE):
        self.package=Path(package).resolve(); self.data=self.package/'data'
        self.db=sqlite3.connect(f'file:{self.data / "catalog.sqlite"}?mode=ro',uri=True)
        self.db.row_factory=sqlite3.Row
        self._zips={}
        self.original_root=self.db.execute('SELECT value FROM metadata WHERE key="original_root"').fetchone()[0]
        self.aliases=dict(self.db.execute('SELECT source_path,target FROM aliases WHERE status="internal"'))
    def _zip(self,bundle):
        if bundle not in self._zips:self._zips[bundle]=zipfile.ZipFile(self.data/bundle)
        return self._zips[bundle]
    def close(self):
        for z in self._zips.values():z.close()
        self.db.close()
    def resolve(self,path):
        path=str(path).replace('\\','/')
        if path.startswith(self.original_root+'/'):path=path[len(self.original_root)+1:]
        path=path.strip('/')
        for _ in range(30):
            changed=False
            pieces=path.split('/')
            for i in range(len(pieces),0,-1):
                a='/'.join(pieces[:i])
                if a in self.aliases:
                    path=self.aliases[a]+path[len(a):];changed=True;break
            if not changed:return path
        raise ValueError('Alias cycle')
    def record(self,path):
        path=self.resolve(path)
        row=self.db.execute('SELECT f.*,o.bundle,o.member FROM files f JOIN objects o USING(sha256) WHERE source_path=?',(path,)).fetchone()
        # The old scientific registry stores paths relative to Computation/.
        if row is None and not path.startswith('Computation/'):
            candidate=self.resolve('Computation/'+path)
            row=self.db.execute('SELECT f.*,o.bundle,o.member FROM files f JOIN objects o USING(sha256) WHERE source_path=?',(candidate,)).fetchone()
        if row is None:raise FileNotFoundError(path)
        return dict(row)
    def read(self,path,verify=True):
        r=self.record(path)
        b=self._zip(r['bundle']).read(r['member'])
        if verify and hashlib.sha256(b).hexdigest()!=r['sha256']:raise ValueError(f'Checksum mismatch: {path}')
        return b
    def json(self,path):return json.loads(self.read(path))
    def numpy(self,path,**kwargs):
        import numpy as np
        return np.load(io.BytesIO(self.read(path)),allow_pickle=False,**kwargs)
    def extract(self,path,target):
        r=self.record(path); target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
        h=hashlib.sha256()
        with self._zip(r['bundle']).open(r['member']) as src, target.open('wb') as dst:
            while b:=src.read(4*1024*1024):h.update(b);dst.write(b)
        if h.hexdigest()!=r['sha256']:raise ValueError(f'Checksum mismatch: {path}')
        return target
    def list(self,contains='',prefix=''):
        return [dict(r) for r in self.db.execute('SELECT * FROM files WHERE source_path LIKE ? AND source_path LIKE ? ORDER BY source_path',(self.resolve(prefix)+'%','%'+contains+'%'))]

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('list');q.add_argument('--contains',default='');q.add_argument('--prefix',default='')
    q=sub.add_parser('extract');q.add_argument('source');q.add_argument('--to',required=True)
    a=p.parse_args();store=Archive()
    if a.command=='list':
        for r in store.list(a.contains,a.prefix): print(r['source_path'],r['bytes'],r['sha256'][:12])
    else:print(store.extract(a.source,a.to))

if __name__=='__main__':main()
