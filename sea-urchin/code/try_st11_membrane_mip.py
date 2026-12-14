"""Compare 488 nm normal-depth windows on the existing st-11 surface."""
from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

import build_st11_surface_mip as mip


BANDS = ((-4, 3), (-6, -3), (-4, -2), (-3, 0), (-2, 0), (-1, 1), (0, 2), (1, 3), (2, 4))
TRIAL = mip.OUT / 'membrane_depth_trial'


def original_viewer():
    html = (mip.OUT / 'st11_surface_mip.html').read_text(encoding='utf8')
    packed = re.search(r'^const modelPacked = "([A-Za-z0-9+/=]+)";$', html, re.M)[1]
    atlas_base64 = re.search(r'^const atlasURL = "data:image/png;base64,([A-Za-z0-9+/=]+)";$', html, re.M)[1]
    model = json.loads(gzip.decompress(base64.b64decode(packed)))
    assert model['native'] and tuple(model['depths'][1]) == BANDS[0]
    return model, atlas_base64


def membrane_textures(triangles, face_normals, tiles, shape, volume, spacing):
    depths = np.arange(min(lo for lo, _ in BANDS), max(hi for _, hi in BANDS) + mip.STEP / 2, mip.STEP)
    band_ids = [[i for i, (lo, hi) in enumerate(BANDS) if lo <= depth <= hi] for depth in depths]
    limits = np.asarray(mip.SOURCE_SHAPE) - 1
    textures = np.zeros((len(BANDS), *shape), np.uint8)
    for tile, slots, window, start in mip.native_tile_batches(
        triangles, tiles, volume, spacing[0], np.max(np.abs(depths)), '488 depth sweep'
    ):
        xyz, normals, rows, columns = mip.tile_sample_locations(tiles[tile], slots, triangles, face_normals)
        center = xyz[:, ::-1] / spacing
        direction = normals[:, ::-1] / spacing
        valid_origins = ((center >= 0) & (center <= limits)).all(axis=1)
        peaks = np.zeros((len(BANDS), len(center)), np.uint8)
        for depth, targets in zip(depths, band_ids, strict=True):
            sample = center + depth * direction
            valid = valid_origins & ((sample >= 0) & (sample <= limits)).all(axis=1)
            coords = sample[valid].T
            coords[0] -= start
            values = map_coordinates(window, coords, order=1, mode='nearest', output=np.float32, prefilter=False)
            values = np.rint(values).astype(np.uint8)
            for target in targets:
                peaks[target, valid] = np.maximum(peaks[target, valid], values)
        textures[:, rows, columns] = peaks.reshape(len(BANDS), *rows.shape)
    return textures


def chart_lookup(chart, texture_uv, atlas_shape, width=1000):
    uv = chart['uv']
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    scale = (width - 8) / (hi[0] - lo[0])
    height = int(np.ceil((hi[1] - lo[1]) * scale)) + 9
    pixels = np.column_stack(((uv[:, 0] - lo[0]) * scale + 4, (hi[1] - uv[:, 1]) * scale + 4))
    positions = np.full((height, width, 2), np.nan, dtype=np.float32)
    shape = np.asarray(atlas_shape)
    for indices, tex in zip(chart['faces'], texture_uv[chart['source_face_indices']], strict=True):
        tri = pixels[indices]
        x0, y0 = np.ceil(tri.min(axis=0)).astype(int)
        x1, y1 = np.floor(tri.max(axis=0)).astype(int)
        if x0 > x1 or y0 > y1:
            continue
        xx, yy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        local = np.stack((xx - tri[0, 0], yy - tri[0, 1]), axis=-1)
        uv_weights = local @ np.linalg.inv((tri[1:] - tri[0]).T).T
        inside = (uv_weights >= -1e-7).all(axis=-1) & (uv_weights.sum(axis=-1) <= 1 + 1e-7)
        tex_uv = tex[0].astype(float) + uv_weights[inside] @ (tex[1:] - tex[0]).astype(float)
        positions[yy[inside], xx[inside]] = np.stack((1 - tex_uv[:, 1], tex_uv[:, 0]), axis=1) * shape - .5
    valid = np.isfinite(positions[:, :, 0])
    return valid, positions[valid].T


def chart_images(textures, chart, texture_uv, levels):
    valid, coords = chart_lookup(chart, texture_uv, textures.shape[1:])
    for atlas in textures:
        values = map_coordinates(atlas, coords, order=1, mode='nearest', prefilter=False, output=np.float32)
        gray = np.zeros(valid.shape, dtype=np.uint8)
        gray[valid] = np.rint(255 * np.clip((values - levels[0]) / (levels[1] - levels[0]) * 1.5, 0, 1)**.85)
        yield Image.fromarray(gray)


def contact_sheet(images, indices, filename, *, columns, width, crop=None):
    font = ImageFont.truetype('segoeui.ttf', 17)
    panels = []
    for idx in indices:
        panel = images[idx] if crop is None else images[idx].crop(crop)
        h = round(panel.height * width / panel.width)
        panels.append(panel.resize((width, h), Image.Resampling.LANCZOS))
    height = panels[0].height + 30
    sheet = Image.new('RGB', (columns * (width + 12) + 12, int(np.ceil(len(panels) / columns)) * height + 8), (16, 22, 30))
    draw = ImageDraw.Draw(sheet)
    for i, (idx, panel) in enumerate(zip(indices, panels, strict=True)):
        x, y = 12 + (i % columns) * (width + 12), (i // columns) * height
        lo, hi = BANDS[idx]
        title = f'{lo:g} to {hi:g} µm' + (' · original 488 MIP' if idx == 0 else '')
        draw.text((x, y + 3), title, font=font, fill=(225, 234, 242))
        sheet.paste(panel, (x, y + 25))
    sheet.save(filename)


def sample(raw_dir):
    volumes, spacing, provenance = mip.load_volumes(raw_dir)
    mesh = np.load(mip.SURFACE / 'nuclei_projection_atlas/surface_detail_atlas_mesh.npz')
    vertices, faces = mesh['vertices'], mesh['faces']
    triangles = vertices[faces]
    crosses = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    assert np.einsum('ij,ij->', crosses, triangles[:, 0]) > 0
    normals = np.zeros_like(vertices)
    for corners in faces.T:
        np.add.at(normals, corners, crosses)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    shape, texture_uv, tiles = mip.texture_layout(triangles, native=True)
    textures = membrane_textures(triangles, normals[faces], tiles, shape, volumes[1], spacing)
    model, atlas_base64 = original_viewer()
    original = np.asarray(Image.open(io.BytesIO(base64.b64decode(atlas_base64))))
    assert np.array_equal(textures[0], original[:, :, 1]), 'Original 488 depth window changed'
    assert mip.packaged(texture_uv, '<f4') == model['atlas_uv']
    for idx, (lo, hi) in enumerate(BANDS[1:], start=1):
        if BANDS[0][0] <= lo and hi <= BANDS[0][1]:
            assert np.all(textures[idx] <= textures[0]), (lo, hi)
    chart = np.load(mip.SOI / 'flattening/selected_soi_conformal_mesh.npz')
    images = list(chart_images(textures, chart, texture_uv, model['levels'][1]))
    TRIAL.mkdir(parents=True, exist_ok=True)
    np.save(TRIAL / 'depth_textures.npy', textures)
    for idx, image in enumerate(images):
        image.save(TRIAL / f'band_{idx}.png')
    contact_sheet(images, list(range(len(BANDS))), TRIAL / 'st11_488_depth_sweep.png', columns=3, width=330)
    print(json.dumps({
        'native_488_input': provenance['inputs'][1],
        'bands_um': BANDS, 'step_um': mip.STEP, 'baseline_equal': True, 'chart_shape': images[0].size,
    }, indent=2), flush=True)


def publish(presets, desktop):
    if len(set(presets)) != 3 or not all(1 <= idx < len(BANDS) for idx in presets):
        raise ValueError('Choose three distinct non-original depth-window indices')
    textures = np.load(TRIAL / 'depth_textures.npy', mmap_mode='r')
    model, atlas_base64 = original_viewer()
    model['membrane_bands'] = [BANDS[idx] for idx in (0, *presets)]
    model['membrane_default'] = 1
    alternatives = np.stack([textures[idx] for idx in presets], axis=-1)
    stream = io.BytesIO()
    Image.fromarray(alternatives).save(stream, format='PNG', compress_level=5)
    html = mip.viewer_html(model, atlas_base64, base64.b64encode(stream.getvalue()).decode())
    outputs = [TRIAL / 'st11_surface_mip_488_depths.html']
    if desktop:
        outputs.append(Path.home() / 'Desktop/Urchin_HTML/Surface_488_Depth_Comparison.html')
    for output in outputs:
        temporary = output.with_suffix('.tmp')
        temporary.write_text(html, encoding='utf8')
        temporary.replace(output)
        print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, help='Directory with both original st-11 TIFF stacks')
    parser.add_argument('--publish', nargs=3, type=int, metavar='BAND', help='Publish three depth indices; first is default')
    parser.add_argument('--desktop', action='store_true')
    args = parser.parse_args()
    if args.raw_dir is None and args.publish is None:
        parser.error('Specify --raw-dir, --publish, or both')
    if args.raw_dir is not None:
        sample(args.raw_dir)
    if args.publish is not None:
        publish(args.publish, args.desktop)
