"""Audit completed native-resolution candidate TIFF delivery, without solving OT."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
ROI_HASH = 'dde8f6bd0d5138f871f84ab641257a03587fd5cec77a3af5e50a1f282127bd50'

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def ot_state():
    paths = [DATA/'OT_active_input.json'] + [DATA/f'OT_11_52_run/channel{c}_status.json' for c in (2, 3)]
    values = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert read(paths[0])['OT_solving_paused']
    assert all(read(p)['state'] == 'paused_by_user' for p in paths[1:])
    return values

def audit():
    baseline = read(ROOT/'OT_pause_baseline.json')
    assert ot_state() == baseline, 'OT pause state changed during segmentation'
    assert read(ROOT/'memory_storage_equivalence.json')['passed']
    assert read(ROOT/'segmentation_complete.json')['complete']
    assert read(ROOT/'exports_complete.json')['complete']
    assert not read(ROOT/'segmentation_status.json')['failed']
    assert not read(ROOT/'export_status.json')['failed']
    expected = {(c, t) for c in (2, 3) for t in range(11, 31)}
    results = [read(ROOT/f'_work/ch{c}_tp{t:02d}/result.json') for c, t in sorted(expected)]
    for d in results:
        assert d['complete'] and d['ROI_sha256'] == ROI_HASH and d['all269_Z_processed']
        p = Path(d['source_file'])
        assert p.stat().st_size == d['source_size'] and p.stat().st_mtime_ns == d['source_mtime_ns']
    blocks = []
    covered = set()
    for c in (2, 3):
        for start in range(11, 31, 3):
            frames=list(range(start,min(start+3,31)));nt=len(frames)
            tag = f'26110_Ch{c}_tp{start:02d}_{frames[-1]:02d}_nativeROI'
            q = read(ROOT/f'Ch{c}/{tag}_checks.json')
            assert all(q[k] for k in ('passed', 'ImageJ_native_reader_verified', 'source_files_unchanged'))
            assert q.get('raw16_pixel_sha256_all_pages_verified',q.get('raw16_pixel_sha256_all807_pages_verified'))
            assert q['frame_range'] == frames and q['channel'] == c
            assert q['ROI_sha256'] == ROI_HASH and q['shape_TZYX'] == [nt, 269, 834, 644]
            assert q['uniform_segmentation_contour_color'] == 'cyan'
            assert q['whole_sample_ROI_drawn'] is False
            assert q['native_voxel_um_ZYX'] == [1, 532/1024, 532/1024]
            assert q['frame_interval_seconds'] == 140 and q['native_crop_origin_YX'] == [192, 267]
            p, lab = Path(q['file']), Path(q['label_file'])
            assert p.stat().st_size == q['file_bytes']
            for image in (p, lab):
                with tifffile.TiffFile(image) as f:
                    assert f.series[0].shape == (nt, 269, 834, 644)
                    assert f.series[0].axes == 'TZYX' and f.series[0].dtype == np.dtype('uint16')
                    assert len(f.pages) == nt*269
                    assert f.imagej_metadata['slices'] == 269 and f.imagej_metadata['frames'] == nt
                    if image == p:
                        assert len(f.imagej_metadata['Overlays']) == q['overlay_count']
            assert 'IMAGEJ_OVERLAY_VERIFIED' in Path(q['preview']+'.verified.txt').read_text()
            covered.update((c, t) for t in q['frame_range'])
            blocks.append(q)
    assert len(results) == 40 and len(blocks) == 14 and covered == expected
    manifest = ROOT/'TIFF_manifest.csv'
    with manifest.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['channel', 'color', 'original_first_frame', 'original_last_frame', 'raw16_with_outlines_TIFF', 'label_TIFF', 'preview', 'segmentation_counts', 'file_bytes'])
        for q in blocks:
            w.writerow([q['channel'], 'green' if q['channel']==2 else 'red', q['frame_range'][0], q['frame_range'][-1], q['file'], q['label_file'], q['preview'], '|'.join(map(str,q['segmentation_counts'])), q['file_bytes']])
    report = {'passed': True, 'dataset': '26110', 'original_frames': list(range(11,31)), 'channels': [2,3], 'segmented_volumes':40, 'outlined_TIFF_blocks':14,
              'raw_pages_verified':40*269, 'native_block_shapes_TZYX':[[3,269,834,644],[2,269,834,644]], 'native_crop_origin_YX':[192,267], 'native_voxel_um_ZYX':[1,532/1024,532/1024],
              'ROI_sha256':ROI_HASH, 'source_files_unchanged':True, 'OT_still_paused_and_status_files_unchanged':True,
              'uniform_segmentation_contour_color':'cyan', 'whole_sample_ROI_drawn':False, 'main_TIFF_bytes':sum(q['file_bytes'] for q in blocks), 'manifest':str(manifest), 'blocks':blocks}
    (ROOT/'FINAL_QA.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='blocks'},ensure_ascii=False))

if __name__ == '__main__':
    import sys
    if '--baseline' in sys.argv:
        p = ROOT/'OT_pause_baseline.json'
        if not p.exists():
            p.write_text(json.dumps(ot_state(),indent=2)+'\n')
        else:
            assert read(p) == ot_state()
        print('OT_PAUSE_BASELINE_VERIFIED')
    else:
        audit()
