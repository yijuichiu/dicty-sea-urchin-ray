from pathlib import Path
import hashlib,json
r=Path(__file__).resolve().parent
m=json.loads((r/'MANIFEST.json').read_text(encoding='utf-8'))
for n,e in enumerate(m['files'],1):
 p=(r/e['path']).resolve()
 assert p.is_relative_to(r.resolve()) and p.is_file(),e['path']
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 assert p.stat().st_size==e['bytes'] and h.hexdigest()==e['sha256'],e['path']
 if n%20==0:print('VERIFIED',n,'/',len(m['files']))
print('ALL_PACKAGE_FILES_VERIFIED',len(m['files']))
