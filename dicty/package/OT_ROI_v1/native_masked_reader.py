"""Full native signed ADU in the user-defined fixed ROI; originals are read-only."""
from pathlib import Path
import importlib.util,json
import numpy as np
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('roi_original_native_reader',ROOT.parent/'OT_preprocessed_native/native_reader.py')
source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source)
def iter_native(channel,original_frame):
    if channel not in (2,3) or original_frame not in range(10,61):raise ValueError('ROI version1 keeps channels2/3, original frames10-60.')
    with np.load(ROOT/'mask_native_XY.npz') as f:mask=f['mask']
    for z,plane in source.iter_native(channel,original_frame):
        out=plane.copy();out[~mask]=0
        yield z,out
def pooled_mass(channel,original_frame):
    if channel not in (2,3) or original_frame not in range(10,61):raise ValueError('ROI version1 keeps channels2/3, original frames10-60.')
    p=ROOT/f'grids/6um/ch{channel}_tp{original_frame:02d}.npz'
    with np.load(p) as f:return {k:f[k].copy() for k in f.files}
