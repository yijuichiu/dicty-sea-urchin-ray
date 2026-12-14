"""Rebuild the offline viewer from existing point coordinates; do not recompute points."""
from pathlib import Path
import json,os
from plotly.offline import get_plotlyjs

root=Path(__file__).resolve().parent
data=(root/'pointcloud_data.json').read_text(encoding='utf-8')
assert len(json.loads(data)['frames'])==20
template=(root/'viewer.template.html').read_text(encoding='utf-8')
html=template.replace('__PLOTLY_LIBRARY__',get_plotlyjs()).replace('__POINTCLOUD_DATA__',data)
target=root/'26110_pointcloud_11_30.html';stage=target.with_suffix('.partial.html')
stage.write_text(html,encoding='utf-8');os.replace(stage,target)
print('POINTCLOUD_VIEWER_UPDATED',target)
