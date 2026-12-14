"""Remove only the named whole-sample outline; leave pixels and cell contours intact."""
from pathlib import Path
import argparse
import json
import pickle
import struct
import numpy as np
import tifffile
import outline_export as out

ROOT = Path(__file__).resolve().parent

def roi_name(data):
    header = struct.unpack_from('>I', data, 60)[0]
    offset, count = struct.unpack_from('>2I', data, header + 16)
    return data[offset:offset + 2 * count].decode('utf-16be')

def remove(path, qa=None):
    path = Path(path)
    with tifffile.TiffFile(path, mode='r+') as tif:
        layout = [(tuple(p.dataoffsets), tuple(p.databytecounts)) for p in tif.pages]
        starts = np.array([o for offsets, sizes in layout for o in offsets], dtype=np.int64)
        lengths = np.array([n for offsets, sizes in layout for n in sizes], dtype=np.int64)
        ends = starts + lengths
        def outside_pixels(lo, hi):
            assert not np.any((lo < ends) & (hi > starts)), 'Metadata would overlap pixel strips'
        metadata = dict(tif.imagej_metadata)
        original = metadata['Overlays']
        kept = [r for r in original if roi_name(r) != 'User_whole_sample_ROI']
        removed = len(original) - len(kept)
        assert removed in (0, 1)
        assert kept and all(roi_name(r).startswith('Segmentation_') for r in kept)
        assert all(struct.unpack_from('>I', r, 40)[0] == out.CYAN for r in kept)
        if removed:
            backup = ROOT / '_work' / 'overlay_display_diagnosis' / 'metadata_backups'
            backup.mkdir(parents=True, exist_ok=True)
            key = '__'.join(path.relative_to(ROOT).parts) + '.pkl'
            target = backup / key
            if not target.exists():
                with target.open('wb') as f:
                    pickle.dump(metadata, f, protocol=5)
            metadata['Overlays'] = kept
            metadata['Info'] = metadata.get('Info', '').replace(
                'White=original user whole-specimen ROI, cyan=3D watershed segmentation.',
                'Cyan=3D watershed segmentation; whole-specimen ROI is used for computation but is not drawn.')
            for code, dtype, count, value, _ in tifffile.tifffile.imagej_metadata_tag(metadata, tif.byteorder):
                tag = tif.pages[0].tags[code]
                outside_pixels(tag.offset, tag.offset + 12)
                outside_pixels(tag.valueoffset, tag.valueoffset + tag.count * struct.calcsize(tifffile.TIFF.DATA_FORMATS[tag.dtype]))
                newtag = tag.overwrite(value, dtype=dtype)
                outside_pixels(newtag.valueoffset, newtag.valueoffset + len(value))
    with tifffile.TiffFile(path) as tif:
        assert [(tuple(p.dataoffsets), tuple(p.databytecounts)) for p in tif.pages] == layout
        assert tif.imagej_metadata['Overlays'] == kept
        assert tif.series[0].shape == (3, 269, out.HEIGHT, out.WIDTH)
        assert tif.series[0].dtype == np.dtype('uint16')
    if qa:
        record = out.read(qa)
        if removed or record.get('whole_sample_ROI_drawn') is not False:
            out.verify_java(path, 3, len(kept), Path(record['preview']))
            record.update(whole_sample_ROI_drawn=False, overlay_count=len(kept),
                          file_bytes=path.stat().st_size,
                          metadata_only_update_pixel_payloads_untouched=True)
            out.write(qa, record)
    print('WHOLE_ROI_REMOVED', path, 'removed', removed, 'cell_overlays', len(kept), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('paths', nargs='*')
    args = parser.parse_args()
    if args.paths:
        for path in args.paths:
            remove(path)
    else:
        for qa in sorted(ROOT.glob('Ch*/*_checks.json')):
            record = out.read(qa)
            if record.get('passed'):
                remove(record['file'], qa)
