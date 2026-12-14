from pathlib import Path
import json,time
import psutil
R=Path(__file__).resolve().parent
def read(p):
    for n in range(100):
        try:return json.loads(p.read_text(encoding='utf-8'))
        except (PermissionError,FileNotFoundError):
            if n==99:raise
            time.sleep(.05)
s=read(R/'segmentation_status.json');e=read(R/'export_status.json')
print(f"Volumes {s['completed']}/{s['target_volumes']}; TIFF blocks {e['completed_blocks']}/14; failed {len(s['failed'])}/{len(e['failed'])}; available RAM {psutil.virtual_memory().available/1e9:.1f} GB")
for a in s['active']:
    p=R/f"_work/ch{a['channel']}_tp{a['frame']:02d}/status.json"
    if p.exists():
        v=read(p);print(f"Ch{a['channel']} frame{a['frame']}: {v['stage']} Z{v.get('z_done','-')}/{v.get('z_total','-')}, {v['elapsed_seconds']:.0f}s")
    else:print(f"Ch{a['channel']} frame{a['frame']}: loading/filtering first native Z block")
if e['active']:print('Writing',e['active'])
if s['failed'] or e['failed']:print('FAILURES',s['failed'],e['failed'])
if (R/'memory_storage_equivalence.json').exists():print('RAM/storage equivalence passed')
