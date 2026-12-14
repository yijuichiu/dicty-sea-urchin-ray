"""Choose a spatially varying 488 focus surface and project a thin native slab."""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix

import build_st11_surface_mip as mip
import try_st11_membrane_mip as prior


OUT = mip.OUT / 'membrane_local_focus'
DEPTHS = np.arange(-12, 13, dtype=float)
HALF_SLAB = 1.0
METHODS = ('Original wide MIP', 'Fixed −1 to +1 µm', 'Local ridge focus', 'Local variance focus')


def tangent_patches(vertices, normals, spacing):
    # The local 6.4 × 6.4 µm grid follows the tangent plane at each mesh vertex.
    ref = np.eye(3)[np.abs(normals).argmin(axis=1)]
    u = np.cross(normals, ref)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(normals, u)
    grid = np.arange(-4, 5) * .8
    points = (
        vertices[:, None, None]
        + grid[None, :, None, None] * u[:, None, None]
        + grid[None, None, :, None] * v[:, None, None]
    )
    return points[..., ::-1] / spacing, normals[:, ::-1] / spacing


def patch_focus(data, valid):
    center = data[:, 1:-1, 1:-1]
    xx = data[:, 1:-1, 2:] + data[:, 1:-1, :-2] - 2 * center
    yy = data[:, 2:, 1:-1] + data[:, :-2, 1:-1] - 2 * center
    xy = (data[:, 2:, 2:] - data[:, 2:, :-2] - data[:, :-2, 2:] + data[:, :-2, :-2]) / 4
    radius = np.hypot((xx - yy) / 2, xy)
    eigen1, eigen2 = (xx + yy) / 2 - radius, (xx + yy) / 2 + radius
    # A bright ridge bends sharply across the line and less along it.
    ridge = np.maximum(0, -eigen1 - np.abs(eigen2))
    support = valid[:, 1:-1, 1:-1].copy()
    for y in range(3):
        for x in range(3):
            support &= valid[:, y:y+7, x:x+7]
    count = support.sum(axis=(1, 2))
    ridge_score = (np.minimum(ridge, 18) * support).sum(axis=(1, 2)) / np.maximum(count, 1)
    # A robust intensity-variance alternative provides a check on ridge selection.
    low, high = np.percentile(data, [20, 80], axis=(1, 2))
    clipped = np.clip(data, low[:, None, None], high[:, None, None])
    variance_score = clipped.std(axis=(1, 2))
    enough = count >= 34
    return np.stack((ridge_score * enough, variance_score * enough))


def focus_profiles(vertices, normals, volume, spacing):
    points, directions = tangent_patches(vertices, normals, spacing)
    limits = np.asarray(mip.SOURCE_SHAPE) - 1
    bins = np.floor(vertices[:, 2] / 10).astype(int)
    groups = np.unique(bins)
    scores = np.zeros((2, len(vertices), len(DEPTHS)), dtype=np.float32)
    overlap = None
    with open(volume.filename, 'rb', buffering=0) as file:
        for index, group in enumerate(groups):
            ids = np.flatnonzero(bins == group)
            lo = max(0, int(np.floor(points[ids, :, :, 0].min() - 12)))
            hi = min(mip.SOURCE_SHAPE[0], int(np.ceil(points[ids, :, :, 0].max() + 12)) + 1)
            window = mip.read_z_window(file, volume.offset, lo, hi, overlap)
            overlap = lo, window
            for i, depth in enumerate(DEPTHS):
                locations = points[ids] + depth * directions[ids, None, None]
                valid = ((locations >= 0) & (locations <= limits)).all(axis=-1)
                coords = locations[valid].T
                coords[0] -= lo
                data = np.zeros(valid.shape, dtype=np.float32)
                data[valid] = map_coordinates(window, coords, order=1, mode='nearest', output=np.float32)
                scores[:, ids, i] = patch_focus(data, valid)
            if index == 0 or (index + 1) % 10 == 0 or index + 1 == len(groups):
                print(f'Finding 488 focus: {index + 1}/{len(groups)} Z groups', flush=True)
    return scores


def regularized_depths(scores, vertices, faces):
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    left, right = np.unique(edges, axis=0).T
    length = np.linalg.norm(vertices[left] - vertices[right], axis=1)
    weights = np.exp(-length / 8)
    graph = coo_matrix((np.tile(weights, 2), (np.r_[left, right], np.r_[right, left])),
                       shape=(len(vertices), len(vertices))).tocsr()
    graph = graph.multiply(1 / np.asarray(graph.sum(axis=1))).tocsr()
    depths = []
    for score, noise_floor in zip(scores, (.65, 1.5), strict=True):
        smoothed = .58 * score + .42 * (graph @ score)
        data = smoothed / (smoothed.max(axis=1, keepdims=True) + noise_floor)
        data -= .09 * (DEPTHS / 12)**2
        field = DEPTHS[np.argmax(data, axis=1)]
        for _ in range(8):
            neighbor = graph @ field
            penalty = np.minimum(.20, .003 * (DEPTHS - neighbor[:, None])**2)
            field = DEPTHS[np.argmax(data - penalty, axis=1)]
        depths.append(.8 * field + .2 * (graph @ field))
    return np.stack(depths)


def bake_local(triangles, face_normals, faces, fields, layout, shape, volume, spacing):
    atlases = np.zeros((len(fields), *shape), dtype=np.uint8)
    limits = np.asarray(mip.SOURCE_SHAPE) - 1
    offsets = np.arange(-HALF_SLAB, HALF_SLAB + mip.STEP / 2, mip.STEP)
    radius = float(np.max(np.abs(fields))) + HALF_SLAB
    for tile, slots, window, lo in mip.native_tile_batches(
        triangles, layout, volume, spacing[0], radius, 'Baking local 488 projection'
    ):
        tile_layout = layout[tile]
        face_ids, _, _, _, _, weights = tile_layout
        xyz, normals, rows, columns = mip.tile_sample_locations(tile_layout, slots, triangles, face_normals)
        center = xyz[:, ::-1] / spacing
        direction = normals[:, ::-1] / spacing
        in_stack = ((center >= 0) & (center <= limits)).all(axis=1)
        triangle_fields = fields[:, faces[face_ids[slots]]]
        local = np.einsum('si,mfi->mfs', weights, triangle_fields).reshape(len(fields), -1)
        for i, depth in enumerate(local):
            peak = np.zeros(len(center), dtype=np.float32)
            for d in offsets:
                sample = center + (depth[:, None] + d) * direction
                valid = in_stack & ((sample >= 0) & (sample <= limits)).all(axis=1)
                coords = sample[valid].T
                coords[0] -= lo
                values = map_coordinates(window, coords, order=1, mode='nearest', output=np.float32)
                peak[valid] = np.maximum(peak[valid], values)
            atlases[i, rows, columns] = np.rint(peak).reshape(rows.shape).astype(np.uint8)
    return atlases


def comparison_sheet(images, indices, path, crop=None, width=330):
    font = ImageFont.truetype('segoeui.ttf', 17)
    panels = [images[i] if crop is None else images[i].crop(crop) for i in indices]
    h = round(panels[0].height * width / panels[0].width)
    sheet = Image.new('RGB', (len(indices) * (width + 12) + 12, h + 32), (16, 22, 30))
    draw = ImageDraw.Draw(sheet)
    for i, (idx, panel) in enumerate(zip(indices, panels, strict=True)):
        x = 12 + i * (width + 12)
        draw.text((x, 3), METHODS[idx], font=font, fill=(225, 234, 242))
        sheet.paste(panel.resize((width, h), Image.Resampling.LANCZOS), (x, 26))
    sheet.save(path)


def run(raw_dir, reuse_focus):
    volumes, spacing, source = mip.load_volumes(raw_dir)
    volume = volumes[1]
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
    model, encoded_original = prior.original_viewer()
    assert mip.packaged(texture_uv, '<f4') == model['atlas_uv']
    OUT.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT / 'st11_488_focus_profiles.npz'
    if reuse_focus:
        with np.load(checkpoint) as data:
            assert np.array_equal(data['vertices'], vertices) and np.array_equal(data['depths'], DEPTHS)
            scores = data['scores']
    else:
        scores = focus_profiles(vertices, normals, volume, spacing)
        np.savez_compressed(checkpoint, vertices=vertices, depths=DEPTHS, scores=scores)
    depths = regularized_depths(scores, vertices, faces)
    stats = np.percentile(depths, [0, 10, 50, 90, 100], axis=1)
    print(f'Local depth percentiles (um)\n{stats}', flush=True)
    np.savez_compressed(OUT / 'st11_488_local_depths.npz', depths_um=depths, vertices_um=vertices, faces=faces)
    alternatives = bake_local(triangles, normals[faces], faces, depths, tiles, shape, volume, spacing)

    fixed_viewer = (prior.TRIAL / 'st11_surface_mip_488_depths.html').read_text(encoding='utf8')
    fixed_png = re.search(r'^const membraneAtlasBase64 = "([A-Za-z0-9+/=]+)";$', fixed_viewer, re.M)[1]
    fixed = np.asarray(Image.open(io.BytesIO(base64.b64decode(fixed_png))))[:, :, 0]
    original = np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded_original))))[:, :, 1]
    textures = np.stack((original, fixed, *alternatives))
    np.save(OUT / 'local_textures.npy', textures)
    chart = np.load(mip.SOI / 'flattening/selected_soi_conformal_mesh.npz')
    images = list(prior.chart_images(textures, chart, texture_uv, model['levels'][1]))
    for idx, image in enumerate(images):
        image.save(OUT / f'focus_{idx}.png')
    comparison_sheet(images, range(4), OUT / 'st11_488_local_focus_whole_chart.png', width=295)
    for name, crop in [('right', (530, 490, 958, 775)), ('upper', (288, 72, 620, 321)),
                       ('lower', (220, 630, 660, 884))]:
        comparison_sheet(images, range(4), OUT / f'st11_488_local_focus_{name}.png', crop=crop, width=305)
    report = {
        'native_488_source': source['inputs'][1], 'local_depth_search_um': DEPTHS.tolist(),
        'thin_projection_half_width_um': HALF_SLAB, 'step_um': mip.STEP,
        'local_depth_percentiles_0_10_50_90_100_um': stats.tolist(),
    }
    (OUT / 'projection_local_focus.json').write_text(json.dumps(report, indent=2), encoding='utf8')


def publish(default, desktop):
    textures = np.load(OUT / 'local_textures.npy', mmap_mode='r')
    model, original_atlas = prior.original_viewer()
    model['membrane_labels'] = METHODS
    model['membrane_status'] = (
        'fixed −4 to +3 µm', 'fixed −1 to +1 µm',
        'local ridge focus · ±1 µm', 'local variance focus · ±1 µm',
    )
    model['membrane_default'] = default
    stream = io.BytesIO()
    Image.fromarray(np.moveaxis(textures[1:], 0, -1)).save(stream, format='PNG', compress_level=5)
    html = mip.viewer_html(model, original_atlas, base64.b64encode(stream.getvalue()).decode())
    targets = [OUT / 'st11_surface_mip_488_local_focus.html']
    if desktop:
        targets.append(Path.home() / 'Desktop/Urchin_HTML/Surface_488_Local_Focus.html')
    for target in targets:
        temporary = target.with_suffix('.tmp')
        temporary.write_text(html, encoding='utf8')
        temporary.replace(target)
        print(target, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_dir', type=Path, nargs='?')
    parser.add_argument('--reuse-focus', action='store_true')
    parser.add_argument('--publish', type=int, choices=(2, 3), help='Choose the default local method')
    parser.add_argument('--desktop', action='store_true')
    args = parser.parse_args()
    if args.raw_dir is None and args.publish is None:
        parser.error('Specify the raw TIFF directory, --publish, or both')
    if args.raw_dir is not None:
        run(args.raw_dir, args.reuse_focus)
    if args.publish is not None:
        publish(args.publish, args.desktop)
