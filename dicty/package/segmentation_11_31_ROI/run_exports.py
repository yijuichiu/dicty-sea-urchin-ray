"""Package verified native segmentation outputs as3-frame ImageJ TIFF blocks."""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parent;WORK=ROOT/'_work'
def read(p):
    for attempt in range(100):
        try:return json.loads(p.read_text(encoding='utf-8'))
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
jobs=[(c,t) for t in range(11,31,3) for c in (3,2)]
active=None;done=[];failed=[];started=time.time()
env={**os.environ,'TEMP':str(WORK),'TMP':str(WORK),'PYTHONDONTWRITEBYTECODE':'1','PYTHONIOENCODING':'utf-8','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
while jobs or active:
    if active:
        c,t,p,out,err=active
        if p.poll() is not None:
            out.close();err.close()
            if p.returncode==0:done.append({'channel':c,'first_frame':t});print('TIFF_BLOCK_COMPLETE',c,t,'blocks',len(done),'/14',flush=True)
            else:failed.append({'channel':c,'first_frame':t,'exit_code':p.returncode});print('TIFF_BLOCK_FAILED',c,t,p.returncode,flush=True)
            active=None
    if not active:
        ready=next(((c,t) for c,t in jobs if all((WORK/f'ch{c}_tp{q:02d}/result.json').exists() for q in range(t,min(t+3,31)))),None)
        if ready:
            c,t=ready;jobs.remove(ready)
            log=WORK/f'export_ch{c}_tp{t:02d}_{min(t+2,30):02d}';out=log.with_suffix('.stdout.log').open('ab');err=log.with_suffix('.stderr.log').open('ab')
            p=subprocess.Popen([sys.executable,'-B',str(ROOT/'outline_export.py'),'--channel',str(c),'--first',str(t)],cwd=ROOT,env=env,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            active=(c,t,p,out,err);print('TIFF_BLOCK_STARTED',c,t,p.pid,flush=True)
    state={'stage':'writing_overlay_TIFFs','completed_blocks':len(done),'target_blocks':14,'pending_blocks':jobs,
           'active':{'channel':active[0],'first_frame':active[1],'pid':active[2].pid} if active else None,'failed':failed,'elapsed_seconds':time.time()-started,'completed':done}
    p=ROOT/'export_status.json';q=p.with_suffix('.partial.json');q.write_text(json.dumps(state,indent=2)+'\n')
    for attempt in range(100):
        try:os.replace(q,p);break
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
    if (ROOT/'segmentation_status.json').exists():
        seg=read(ROOT/'segmentation_status.json')
        if not seg['active'] and not seg['pending'] and seg['failed'] and jobs and not active:raise RuntimeError('Segmentation failures prevent remaining exports')
    if jobs or active:time.sleep(3)
assert len(done)==14 and not failed,'Some TIFF blocks failed; inspect export logs.'
(ROOT/'exports_complete.json').write_text(json.dumps({'complete':True,'blocks':14,'frames':list(range(11,31)),'channels':[2,3],'results':done},indent=2)+'\n')
print('ALL14_OUTLINED_TIFF_BLOCKS_COMPLETE',flush=True)
