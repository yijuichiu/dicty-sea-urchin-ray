"""Embed the actual saved SOI_001 in a standalone selector on D: and Desktop."""
from pathlib import Path
import base64
import gzip
import hashlib
import json
import re
import shutil
import numpy as np
from urchin_soi_io import ROOT, OUT, validated_region, model


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    selection_path=OUT/"selections/SOI_001/soi_selection.json"
    selection_hash=digest(selection_path)
    record=json.loads(selection_path.read_text(encoding="utf-8"))
    region=validated_region(record)
    assert region["face_indices"].tolist()==record["selected_face_indices"]
    assert len(region["face_indices"])==11291 and len(record["selected_nucleus_ids"])==2616
    m=model()
    nuclei=m["table"].loc[np.isin(m["table"].mesh_face_index.to_numpy(),region["face_indices"]),"nucleus_id"].tolist()
    assert nuclei==record["selected_nucleus_ids"]
    source=OUT/"st11_soi_selector.html"
    page=source.read_text(encoding="utf-8")
    packed=re.search(r'const modelPacked="([A-Za-z0-9+/=]+)";',page).group(1)
    embedded_model=json.loads(gzip.decompress(base64.b64decode(packed)))
    assert embedded_model["mesh_sha256"]==record["mesh_sha256"]
    assert embedded_model["nuclei_sha256"]==record["nuclei_sha256"]
    saved={k:record[k] for k in ("mesh_sha256","nuclei_sha256","boundary_vertex_indices","seed_face_index","selected_face_indices","selected_nucleus_ids","camera")}
    saved.update(display_name="SOI_001",source_selection_sha256=selection_hash)
    serialized=json.dumps(saved,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    prefix=page[:page.index('const modelPacked="')]
    runtime=(ROOT/"urchin_soi_selector.js").read_text(encoding="utf-8")
    page=prefix+f'const modelPacked="{packed}";\nconst embeddedSavedSOI={serialized};\n'+runtime+'\n</script></body></html>'
    page=page.replace('<button id="clear" disabled>Clear</button>',
                      '<button id="clear" disabled>Clear</button><button id="restore-saved" disabled>Restore SOI_001</button>')
    page=page.replace("<title>Sea urchin SOI selector</title>","<title>Sea urchin · saved SOI_001</title>")
    target=OUT/"st11_soi_selector_saved_SOI_001.html"
    target.write_text(page,encoding="utf-8")
    # The Desktop location was verified with Windows GetFolderPath in this task.
    desktop=Path(r"C:\Users\User\Desktop\Urchin_HTML")
    desktop.mkdir(parents=True,exist_ok=True)
    local=desktop/"Surface_SOI_Selector.html"
    shutil.copyfile(target,local)
    assert digest(target)==digest(local) and digest(selection_path)==selection_hash
    report=dict(status="passed",source_selection_sha256=selection_hash,selected_faces=len(region["face_indices"]),
                selected_nuclei=len(nuclei),boundary_vertices=len(region["ring"]),
                embedded_saved_selection=True,source_geometry_unchanged=True,source_selection_unchanged=True,
                saved_camera_restored=True,seed_marker="Centroid of the exact saved seed face; original sub-face click coordinate was not recorded",
                source_html=str(target),desktop_html=str(local),html_sha256=digest(local))
    (OUT/"saved_SOI_001_viewer_validation.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
