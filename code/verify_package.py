"""Verify the files in this distribution using only Python's standard library."""
from pathlib import Path
import hashlib,json,sqlite3,zipfile,sys
ROOT=Path(__file__).resolve().parents[1]
def main():
 manifest=json.loads((ROOT/'MANIFEST.json').read_text());errors=[]
 for item in manifest['files']:
  p=ROOT/item['path']
  if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=item['sha256']:errors.append(item['path'])
 db=sqlite3.connect(f'file:{ROOT}/data/catalog.sqlite?mode=ro',uri=True)
 with zipfile.ZipFile(ROOT/'data/archives/selected_inputs.zip') as z:
  for sha,member in db.execute('SELECT sha256,member FROM objects'):
   if hashlib.sha256(z.read(member)).hexdigest()!=sha:errors.append(member)
 db.close()
 if errors:print('FAILED:',errors);sys.exit(1)
 print('PASS:',len(manifest['files']),'files and every archived input verified.')
if __name__=='__main__':main()
