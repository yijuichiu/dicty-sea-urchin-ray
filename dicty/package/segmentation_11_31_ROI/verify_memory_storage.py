"""Require identical candidate masks/flags after replacing mapped scratch arrays by RAM."""
from pathlib import Path
import importlib.util, json, os, pickle, time
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('worker_memory_check',ROOT/'segment_worker.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
w.ROOT=ROOT/'_work/memory_storage_validation'
started=time.time();w.main(3,11)
def load(p):
    with p.open('rb') as f:return pickle.load(f)
old=load(ROOT/'_work/ch3_tp11/objects.pkl')
new=load(w.ROOT/'_work/ch3_tp11/objects.pkl')
assert len(old[0])==len(new[0])==2536 and old[1]==new[1]
for a,b in zip(old[0],new[0]):
    assert a.keys()==b.keys()
    for k in a:
        assert np.array_equal(a[k],b[k]) if isinstance(a[k],np.ndarray) else a[k]==b[k], (a['id'],k)
report={'passed':True,'tested_channel':3,'tested_original_frame':11,'masks_compared':len(old[0]),'all_native_mask_voxels_identical':True,'all_seeds_flags_neighbors_identical':True,'seconds':time.time()-started}
(ROOT/'memory_storage_equivalence.json').write_text(json.dumps(report,indent=2)+'\n')
print('MEMORY_STORAGE_EQUIVALENCE_PASSED',json.dumps(report))
