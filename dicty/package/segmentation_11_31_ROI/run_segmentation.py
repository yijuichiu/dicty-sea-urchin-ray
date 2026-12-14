"""Run the authorized42 channel/time volumes with bounded native CPU workers."""
from pathlib import Path
import json,os,subprocess,sys,time
import psutil
ROOT=Path(__file__).resolve().parent;WORK=ROOT/'_work';WORK.mkdir(parents=True,exist_ok=True)
def read(p):
    for attempt in range(100):
        try:return json.loads(p.read_text(encoding='utf-8'))
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
def write(p,d):
    q=p.with_suffix('.partial.json');q.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for attempt in range(100):
        try:os.replace(q,p);break
        except PermissionError:
            if attempt==99:raise
            time.sleep(.05)
order=[(3,11),(2,11),(3,21)]+[(c,t) for t in range(11,31) for c in (3,2) if (c,t) not in {(3,11),(2,11),(3,21)}]
assert len(order)==40 and len(set(order))==40
env={**os.environ,'TEMP':str(WORK),'TMP':str(WORK),'PYTHONDONTWRITEBYTECODE':'1','PYTHONIOENCODING':'utf-8','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}
active={};pending=list(order);done=[];failed=[];started=time.time()
class AdoptedWorker:
    def __init__(self,pid,record):self.pid=pid;self.record=record
    def poll(self):
        if psutil.pid_exists(self.pid):return None
        return 0 if self.record.exists() else 1
prior_file=ROOT/'segmentation_status.json'
if prior_file.exists():
    prior=read(prior_file);started=time.time()-prior.get('elapsed_seconds',0)
    for c,t in list(pending):
        record=WORK/f'ch{c}_tp{t:02d}/result.json'
        if record.exists() and read(record).get('complete'):
            done.append(read(record));pending.remove((c,t))
    for a in prior.get('active',[]):
        key=a['channel'],a['frame']
        if key not in pending:continue
        try:
            proc=psutil.Process(a['pid'])
            if str(ROOT/'segment_worker.py') not in proc.cmdline():continue
            active[key]=(AdoptedWorker(a['pid'],WORK/f'ch{key[0]}_tp{key[1]:02d}/result.json'),None,None);pending.remove(key)
            print('ADOPTED_WORKER',key,a['pid'],flush=True)
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    for proc in psutil.process_iter(['pid','cmdline']):
        try:
            cmd=proc.info['cmdline'] or []
            if str(ROOT/'segment_worker.py') not in cmd:continue
            key=int(cmd[cmd.index('--channel')+1]),int(cmd[cmd.index('--frame')+1])
            if key not in pending:continue
            active[key]=(AdoptedWorker(proc.pid,WORK/f'ch{key[0]}_tp{key[1]:02d}/result.json'),None,None);pending.remove(key)
            print('ADOPTED_DISCOVERED_WORKER',key,proc.pid,flush=True)
        except (psutil.NoSuchProcess,psutil.AccessDenied,ValueError):pass
while pending or active:
    export_file=ROOT/'export_status.json'
    export_active=export_file.exists() and bool(read(export_file).get('active'))
    limit=2 if psutil.virtual_memory().available>2_000_000_000 else 1
    while pending and len(active)<limit:
        c,t=pending.pop(0);job=WORK/f'ch{c}_tp{t:02d}';job.mkdir(exist_ok=True)
        out=(job/'stdout.log').open('ab');err=(job/'stderr.log').open('ab')
        p=subprocess.Popen([sys.executable,'-B',str(ROOT/'segment_worker.py'),'--channel',str(c),'--frame',str(t)],cwd=ROOT,env=env,stdout=out,stderr=err,
                           creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        active[c,t]=(p,out,err);print('WORKER_STARTED',c,t,p.pid,flush=True)
    for key,(p,out,err) in list(active.items()):
        code=p.poll()
        if code is None:continue
        if out:out.close()
        if err:err.close()
        del active[key]
        record=WORK/f'ch{key[0]}_tp{key[1]:02d}/result.json'
        if code==0 and record.exists():
            d=read(record);done.append(d);print('VOLUME_COMPLETE',key,'masks',d['masks'],'seconds',round(d['seconds'],1),'done',len(done),'/40',flush=True)
        else:
            failed.append({'channel':key[0],'frame':key[1],'exit_code':code,'stderr':str(WORK/f'ch{key[0]}_tp{key[1]:02d}/stderr.log')});print('VOLUME_FAILED',key,code,flush=True)
    write(ROOT/'segmentation_status.json',{'stage':'native_segmentation','scope_original_frames':[11,30],'channels':[2,3],'target_volumes':40,'completed':len(done),
          'active':[{'channel':c,'frame':t,'pid':v[0].pid} for (c,t),v in active.items()],'pending':len(pending),'failed':failed,
          'elapsed_seconds':time.time()-started,'results':sorted(done,key=lambda d:(d['channel'],d['frame']))})
    if active:time.sleep(2)
assert len(done)==40 and not failed,'Some segmentation volumes failed; inspect per-volume logs.'
write(ROOT/'segmentation_complete.json',{'complete':True,'volumes':40,'frames':list(range(11,31)),'channels':[2,3],'results':sorted(done,key=lambda d:(d['channel'],d['frame']))})
print('ALL40_NATIVE_SEGMENTATIONS_COMPLETE',flush=True)
