from pathlib import Path
import json
r=Path(__file__).resolve().parent.parent
for folder,name,data,label,token in (
 ('pointcloud_11_30','26110_pointcloud_11_30.html','pointcloud_data.json','pointcloud','__POINTCLOUD_DATA__'),
 ('btrack_11_30','26110_btrack_11_30.html','tracking_data.json','trajectory','__TRACKING_DATA__')):
 payload=json.dumps(json.loads((r/folder/data).read_text(encoding='utf-8')),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
 template=(r/f'code/ui_snapshots/{label}.template.html').read_bytes()
 library=(r/f'code/vendor/{label}.plotly.min.js').read_bytes()
 html=template.replace(b'__PLOTLY_LIBRARY__',library).replace(token.encode('ascii'),payload)
 (r/folder/name).write_bytes(html)
 print('REBUILT',folder,name)
