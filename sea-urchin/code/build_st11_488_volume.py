"""Build an offline 488 TIFF volume viewer with two native-resolution controls."""
from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack
import gzip
import hashlib
from html import escape
import io
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import build_st11_surface_mip as surface


OUT = surface.OUT / 'raw_488_volume'
XY_BIN = 4
DEFAULT_WINDOW = (7, 110)
CUBE_ZYX = (55, 224, 224)
REGIONS = (
    ('native-a', 'Region A · native', (384, 1190, 1527), (868, 610), 384),
    ('native-b', 'Region B · native', (48, 1299, 1344), (370, 550), 40),
)


def dataset(key, label, shape, origin, spacing, imagej_z, bin_factor=1):
    return dict(key=key, label=label, dim_xyz=list(reversed(shape)), origin_zyx=list(origin),
                spacing_xyz=list(reversed(spacing)), initial_z=imagej_z, xy_bin=bin_factor)


def raw_slice_comparison(volumes, regions, target):
    font = ImageFont.truetype('segoeui.ttf', 19)
    caption = ImageFont.truetype('segoeui.ttf', 15)
    sheet = Image.new('RGB', (760, 437), (16, 22, 30))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 8), 'Original 488 TIFF · same display range 7 to 110', fill=(230, 236, 242), font=font)
    for i, (cube, region) in enumerate(zip(volumes, regions, strict=True)):
        z = region['initial_z'] - 1 - region['origin_zyx'][0]
        layer = cube[z].astype(np.float32)
        gray = np.rint(255 * np.clip((layer - DEFAULT_WINDOW[0]) /
                                   (DEFAULT_WINDOW[1] - DEFAULT_WINDOW[0]), 0, 1)**.85).astype(np.uint8)
        image = Image.fromarray(gray).resize((360, 360), Image.Resampling.NEAREST)
        x = 12 + i * 376
        draw.text((x, 38), f"Region {'AB'[i]} · ImageJ Z {region['initial_z']}", fill=(205, 222, 235), font=caption)
        sheet.paste(image, (x, 62))
    sheet.save(target)


def write_html(metadata, packed_files, target):
    template = (surface.ROOT / 'st11_488_volume_viewer.html').read_text(encoding='utf8')
    runtime = (surface.ROOT / 'st11_488_volume_viewer.js').read_text(encoding='utf8')
    if 'title' in metadata:
        template = template.replace('st-11 · 488 Z-stack', escape(metadata['title']))
    if len(metadata['volumes']) == 1:
        template = template.replace('<select id="dataset"', '<select hidden id="dataset"')
    if 'slice_label' in metadata:
        template = template.replace('ImageJ Z <output', escape(metadata['slice_label']) + ' <output')
    first, second = template.split('__VOLUME_DATA__')
    config = viewer_config(metadata)
    temporary = target.with_suffix('.tmp')
    with temporary.open('wb') as html:
        html.write(first.replace('__METADATA__', json.dumps(config, ensure_ascii=False)).encode('utf8'))
        for key, file in packed_files.items():
            html.write(f'<script id="data-{key}" type="application/octet-stream">'.encode())
            # Encoding complete multiples of three keeps only one base64 padding suffix.
            with file.open('rb') as packed:
                for block in iter(lambda: packed.read(3 * 1024**2), b''):
                    html.write(base64.b64encode(block))
            html.write(b'</script>\n')
        html.write(second.replace('__RUNTIME__', runtime).encode('utf8'))
    temporary.replace(target)


def viewer_config(metadata):
    fields = ('key', 'label', 'dim_xyz', 'origin_zyx', 'spacing_xyz', 'initial_z', 'xy_bin')
    volumes = []
    for source in metadata['volumes']:
        volume = {field: source[field] for field in fields}
        for option in ('display_window', 'opacity'):
            if option in source:
                volume[option] = source[option]
        volumes.append(volume)
    return {'volumes': volumes, 'display_window': metadata['display_window']}


def build(source_dir, desktop, fine=False, weak_opacity=25):
    volumes, spacing, provenance = surface.load_volumes(source_dir)
    raw = volumes[1]
    nz, ny, nx = raw.shape
    regions, cubes = [], []
    for key, label, center, chart_xy, start_z in REGIONS:
        origin = tuple(i - n // 2 for i, n in zip(center, CUBE_ZYX, strict=True))
        assert all(0 <= s and s + n <= size for s, n, size in zip(origin, CUBE_ZYX, raw.shape, strict=True))
        entry = dataset(key, label, CUBE_ZYX, origin, spacing, start_z + 1)
        entry['reference_chart_xy'] = chart_xy
        regions.append(entry)
        cubes.append(np.empty(CUBE_ZYX, np.uint8))
    xy_bin = 2 if fine else XY_BIN
    whole_shape = (nz, ny // xy_bin, nx // xy_bin)
    whole = dataset('whole', 'Whole 488 volume', whole_shape, (0, 0, 0),
                    spacing * [1, xy_bin, xy_bin], 385, xy_bin)
    if fine:
        whole['label'] = 'Whole 488 volume · 2× XY'
        regions[0]['initial_z'] = 379
        regions[1].update(initial_z=44, display_window=(5, 34), opacity=weak_opacity)
    output_dir = OUT / 'visibility_review' if fine else OUT
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as temp:
        packed = {'whole': Path(temp) / 'whole.gz'}
        whole_hash = hashlib.sha256()
        samples = {}
        with ExitStack() as stack:
            file = stack.enter_context(open(raw.filename, 'rb', buffering=0))
            output = stack.enter_context(gzip.GzipFile(filename='', mode='wb',
                                                      fileobj=stack.enter_context(packed['whole'].open('wb')),
                                                      compresslevel=4, mtime=0))
            for z in range(0, nz, 12):
                end = min(nz, z + 12)
                window = surface.read_z_window(file, raw.offset, z, end)
                sums = window.reshape(end-z, ny//xy_bin, xy_bin, nx//xy_bin, xy_bin).sum(axis=(2, 4), dtype=np.uint16)
                block = np.rint(sums / xy_bin**2).astype(np.uint8)
                output.write(memoryview(block))
                whole_hash.update(memoryview(block))
                for k in (0, 48, 192, 384, 424):
                    if z <= k < end:
                        samples[k] = block[k-z, 255, 383]
                for cube, region in zip(cubes, regions, strict=True):
                    z0, y0, x0 = region['origin_zyx']
                    first, last = max(z, z0), min(end, z0 + CUBE_ZYX[0])
                    if first < last:
                        cube[first-z0:last-z0] = window[first-z:last-z, y0:y0+CUBE_ZYX[1], x0:x0+CUBE_ZYX[2]]
                if not z or z % 96 == 0 or end == nz:
                    print(f'488 TIFF: {end}/{nz} source planes', flush=True)
        for k, value in samples.items():
            y, x = 255 * xy_bin, 383 * xy_bin
            expected = np.rint(raw[k, y:y+xy_bin, x:x+xy_bin].mean())
            assert expected == value
        for cube, region in zip(cubes, regions, strict=True):
            z, y, x = region['origin_zyx']
            assert np.array_equal(cube, raw[z:z+CUBE_ZYX[0], y:y+CUBE_ZYX[1], x:x+CUBE_ZYX[2]])
            packed[region['key']] = Path(temp) / (region['key'] + '.gz')
            packed[region['key']].write_bytes(gzip.compress(cube.tobytes(), compresslevel=4, mtime=0))
            region['raw_p50_p95_p99'] = np.percentile(cube, [50, 95, 99]).tolist()
            region['raw_fraction_at_least_45'] = float(np.mean(cube >= 45))
        with gzip.open(packed['whole'], 'rb') as saved:
            fingerprint = hashlib.sha256()
            length = 0
            for block in iter(lambda: saved.read(4 * 1024**2), b''):
                fingerprint.update(block)
                length += len(block)
            assert length == np.prod(whole_shape) and fingerprint.digest() == whole_hash.digest()
        info = dict(
            source=provenance['inputs'][1], source_shape_zyx=list(raw.shape), source_voxel_zyx_um=spacing.tolist(),
            source_bytes=Path(raw.filename).stat().st_size, source_data_offset=raw.offset,
            volumes=[whole, *regions], display_window=DEFAULT_WINDOW,
            whole_raw_sha256=whole_hash.hexdigest(), native_crops_pixelwise_verified=True,
        )
        viewer = output_dir / ('st11_488_high_detail_3d.html' if fine else 'st11_488_raw_tiff_3d.html')
        write_html(info, packed, viewer)
    (output_dir / 'st11_488_volume_provenance.json').write_text(json.dumps(info, indent=2), encoding='utf8')
    if not fine:
        raw_slice_comparison(cubes, regions, OUT / 'st11_488_native_slices_A_B.png')
    if desktop:
        name = 'ST11_488_Detail_3D.html' if fine else 'ST11_488_Raw_TIFF_3D.html'
        target = Path.home() / 'Desktop/Urchin_HTML' / name
        shutil.copyfile(viewer, target)
        assert hashlib.sha256(viewer.read_bytes()).digest() == hashlib.sha256(target.read_bytes()).digest()
        print(target, flush=True)
    print(json.dumps(regions, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_dir', type=Path)
    parser.add_argument('--desktop', action='store_true')
    parser.add_argument('--fine', action='store_true', help='2× XY overview and a wider faint-signal display')
    parser.add_argument('--weak-opacity', type=float, default=25)
    args = parser.parse_args()
    build(args.source_dir, args.desktop, args.fine, args.weak_opacity)
