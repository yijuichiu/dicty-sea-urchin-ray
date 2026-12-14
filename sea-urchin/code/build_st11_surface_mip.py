"""Bake two normal-direction fluorescence MIPs onto the existing st-11 mesh."""
from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
import tifffile

ROOT = Path(__file__).resolve().parent
SURFACE = ROOT / 'results/st11_405_full_3d/surface_poisson_trial'
SOI = SURFACE / 'soi_selection/selections/SOI_001'
VOLUME = ROOT.parent / 'inspection/marine_data_inspection/interactive_st11'
VAE = ROOT.parent / 'sea_urchin_nuclear_vae/data'
OUT = SURFACE / 'surface_fluorescence'
SOURCE_SHAPE = (425, 2048, 2048)
DEPTHS = ((-8.0, 3.0), (-4.0, 3.0))  # Negative offsets point inside.
STEP = 0.5


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def packaged(array, dtype):
    return base64.b64encode(np.asarray(array, dtype=dtype).tobytes()).decode('ascii')


def surface_voronoi(chart, lines):
    """Clip each UV segment to the triangles it crosses and lift it to XYZ."""
    segments = np.concatenate([np.stack((line[:-1], line[1:]), axis=1) for line in lines])
    faces = chart['faces']
    triangles = chart['uv'][faces]
    xyz = chart['vertices_um'][faces]
    origins = triangles[:, 0]
    inverse = np.linalg.inv(np.swapaxes(triangles[:, 1:] - origins[:, None], 1, 2))
    triangle_min = triangles.min(axis=1)
    triangle_max = triangles.max(axis=1)
    tolerance = 2e-9
    pieces = []
    for batch in np.array_split(segments, (len(segments) + 127) // 128):
        lower = batch.min(axis=1)
        upper = batch.max(axis=1)
        candidates = (
            (lower[:, None, 0] <= triangle_max[:, 0] + tolerance)
            & (upper[:, None, 0] >= triangle_min[:, 0] - tolerance)
            & (lower[:, None, 1] <= triangle_max[:, 1] + tolerance)
            & (upper[:, None, 1] >= triangle_min[:, 1] - tolerance)
        )
        line_ids, face_ids = np.nonzero(candidates)
        local = batch[line_ids] - origins[face_ids, None]
        uv_weights = np.einsum('fij,fsj->fsi', inverse[face_ids], local)
        weights = np.concatenate((1 - uv_weights.sum(axis=2, keepdims=True), uv_weights), axis=2)
        start = weights[:, 0]
        delta = weights[:, 1] - start
        # A point is inside a triangle when all three barycentric weights are >= 0.
        crossing = np.divide(-tolerance - start, delta, out=np.zeros_like(delta), where=delta != 0)
        enter = np.where(delta > 0, crossing, -np.inf).max(axis=1).clip(0, 1)
        leave = np.where(delta < 0, crossing, np.inf).min(axis=1).clip(0, 1)
        keep = (leave > enter + 1e-10) & ((delta != 0) | (start >= -tolerance)).all(axis=1)
        interval = np.column_stack((enter[keep], leave[keep]))
        clipped = (start[keep, None] + interval[:, :, None] * delta[keep, None]).clip(0, 1)
        clipped /= clipped.sum(axis=2, keepdims=True)
        pieces.append(np.einsum('fsi,fij->fsj', clipped, xyz[face_ids[keep]]))
    return np.concatenate(pieces)


def viewer_html(payload, atlas_base64, membrane_atlas_base64='', *, shell_name='st11_surface_mip_viewer.html'):
    compressed = gzip.compress(json.dumps(payload, separators=(',', ':'), allow_nan=False).encode(), mtime=0)
    shell = (ROOT / shell_name).read_text(encoding='utf-8')
    lib = (SURFACE / 'soi_selection/viewer_libraries.js').read_text(encoding='utf-8')
    runtime = (ROOT / 'st11_surface_mip_viewer.js').read_text(encoding='utf-8')
    return shell.replace('__LIBRARIES__', lib).replace('__MODEL__', base64.b64encode(compressed).decode()).replace(
        '__ATLAS__', atlas_base64).replace('__MEMBRANE_ATLAS__', membrane_atlas_base64).replace('__RUNTIME__', runtime)


def verify_crop(proxy):
    """Match the independently exported native crop at its recorded XYZ origin."""
    crop_dir = ROOT / 'results/fiji3d_pilot'
    record = next(r for r in read_json(crop_dir / 'inputs.json')['records'] if r['stack_id'] == 'st-11')
    z, y, x = record['origin_zyx']
    assert (z, y % 4, x % 4) == (0, 0, 0)
    for channel_index, channel in enumerate((405, 488)):
        raw = tifffile.imread(crop_dir / f'st-11_raw{channel}.tif')
        nz, ny, nx = raw.shape
        assert nz == SOURCE_SHAPE[0] and ny % 4 == nx % 4 == 0
        paired = raw[:-1].reshape(nz // 2, 2, ny // 4, 4, nx // 4, 4).mean(axis=(1, 3, 5))
        last = raw[-1].reshape(1, ny // 4, 4, nx // 4, 4).mean(axis=(2, 4))
        expected = np.rint(np.concatenate((paired, last))).astype(np.uint8)
        observed = proxy[:, y // 4:(y+ny) // 4, x // 4:(x+nx) // 4, channel_index]
        assert np.array_equal(expected, observed), f'Channel {channel} failed crop grid verification'
    return dict(native_crop_origin_zyx=[z, y, x], native_crop_shape_zyx=[nz, ny, nx],
                exact_mean_block_matches=int(expected.size * 2))


def load_volumes(raw_dir):
    metadata = read_json(VOLUME / 'volume_metadata.json')
    calibration = read_json(VAE / 'spatial_calibration.json')
    spacing = np.asarray(calibration['source_voxel_zyx_um'], dtype=float)
    assert spacing[0] == 1.0 and np.all(spacing[1:] == metadata['xy_um_source'])
    assert metadata['source_shape_zyx'] == list(SOURCE_SHAPE)
    assert metadata['channels'] == ['405', '488'] and metadata['axis_order'] == 'ZYXC'
    if raw_dir is not None:
        manifest = read_json(VAE / 'source_manifest.json')['files']
        volumes, inputs = [], []
        for channel in (405, 488):
            filename = f'st-11_fixed-salty-PFA_full-stack_{channel}.tif'
            path = raw_dir / filename
            record = next(r for r in manifest if Path(r['path']).name == filename)
            assert path.stat().st_size == record['bytes'], path
            with path.open('rb') as file:
                sha = hashlib.sha256(file.read(1 << 20))
                file.seek(-(1 << 20), 2)
                sha.update(file.read(1 << 20))
            assert sha.hexdigest() == record['sha256_first_and_last_1MiB_only'], path
            volume = tifffile.memmap(path, mode='r')
            assert volume.shape == SOURCE_SHAPE and volume.dtype == np.uint8, path
            volumes.append(volume)
            inputs.append(dict(path=str(path.resolve()), fingerprint=sha.hexdigest()))
        return volumes, spacing, dict(native=True, bin_zyx=[1,1,1],
                                     source_planes=SOURCE_SHAPE[0], inputs=inputs)
    assert metadata['downsampling']['factor_zyx'] == [2,4,4]
    source_path = VOLUME / 'volume_rg8.raw.gz'
    raw = gzip.decompress(source_path.read_bytes())
    assert len(raw) == metadata['raw_bytes'] and hashlib.sha256(raw).hexdigest() == metadata['raw_sha256']
    proxy = np.frombuffer(raw, dtype=np.uint8).reshape(metadata['shape_zyxc'])
    assert proxy.shape == (213,512,512,2)
    check = verify_crop(proxy)
    return [np.ascontiguousarray(proxy[..., i]) for i in range(2)], spacing, dict(
        native=False, bin_zyx=[2,4,4], source_planes=SOURCE_SHAPE[0],
        input=str(source_path), raw_sha256=metadata['raw_sha256'], crop_verification=check)


def intensity_mip(vertices_xyz, normals_xyz, volumes, spacing_zyx, native, channels=(0, 1), z_origin=0):
    """Sample calibrated (X,Y,Z) positions. Invalid offsets do not enter the MIP."""
    center = vertices_xyz[:, ::-1] / spacing_zyx
    direction = normals_xyz[:, ::-1] / spacing_zyx
    limits = np.asarray(SOURCE_SHAPE) - 1
    valid_on_mesh = np.all((center >= 0) & (center <= limits), axis=1)
    peaks = np.zeros((len(center), len(channels)), np.float32)
    start = min(DEPTHS[channel][0] for channel in channels)
    stop = max(DEPTHS[channel][1] for channel in channels)
    for depth in np.arange(start, stop + STEP/2, STEP):
        sample = center + depth * direction
        valid = valid_on_mesh & np.all((sample >= 0) & (sample <= limits), axis=1)
        if not valid.any():
            continue
        coords = sample[valid].T
        if not native:
            # First XY bin is centred at source index 1.5. First Z bin at 0.5.
            # Z=424 is a final singleton, 1.5 source planes after the last pair.
            z = coords[0].copy()
            coords[0] = np.where(z <= 422.5, (z - 0.5) / 2, 211 + (z - 422.5) / 1.5)
            coords[1:] = (coords[1:] - 1.5) / 4
        else:
            coords[0] -= z_origin
        for output, channel in enumerate(channels):
            lo, hi = DEPTHS[channel]
            if lo <= depth <= hi:
                if native:
                    assert coords[0].min() >= 0 and coords[0].max() <= volumes[channel].shape[0] - 1
                intensity = map_coordinates(volumes[channel], coords, order=1, mode='nearest',
                                            output=np.float32, prefilter=False)
                peaks[valid, output] = np.maximum(peaks[valid, output], intensity)
    return peaks, valid_on_mesh


def read_z_window(file, data_start, start, stop, previous=None):
    """Load contiguous native planes, reusing the overlap with the last window."""
    window = np.empty((stop-start, *SOURCE_SHAPE[1:]), dtype=np.uint8)
    plane_bytes = SOURCE_SHAPE[1] * SOURCE_SHAPE[2]
    lo, hi = start, start
    if previous is not None:
        prior_start, prior = previous
        overlap_start = max(start, prior_start)
        overlap_end = min(stop, prior_start + len(prior))
        if overlap_start < overlap_end:
            lo, hi = overlap_start, overlap_end
            window[lo-start:hi-start] = prior[lo-prior_start:hi-prior_start]
    for first, last in ((start, lo), (hi, stop)):
        if first == last:
            continue
        file.seek(data_start + first * plane_bytes)
        view = memoryview(window[first-start:last-start]).cast('B')
        read = 0
        while read < len(view):
            count = file.readinto(view[read:read + 16 * 1024**2])
            if not count:
                raise EOFError(f'Truncated TIFF data in Z planes {first}–{last-1}')
            read += count
    return window


def texture_layout(triangles, native, *, large_face_limit=None):
    """Map each triangle to its padded tile and barycentric sample weights."""
    longest = np.linalg.norm(triangles - triangles[:, [1, 2, 0]], axis=2).max(axis=1)
    large = longest > 13.0
    if large_face_limit is not None and np.count_nonzero(large) > large_face_limit:
        order = np.argsort(longest, kind="stable")
        large[:] = False
        large[order[len(order) - large_face_limit:]] = True
    buckets = ((32, np.flatnonzero(large)), (16, np.flatnonzero(~large)))
    width = 4096
    height = sum(int(np.ceil(len(ids) / (width // tile))) * tile for tile, ids in buckets)
    assert height <= 4096
    texture_uv = np.empty((len(triangles), 3, 2), np.float32)
    base_row = 0
    tiles = {}
    for tile, face_ids in buckets:
        cols = width // tile
        row, col = np.indices((tile, tile))
        if native:
            # Pixels farther beyond the diagonal cannot contribute to linear
            # filtering of this triangle. Keep its one-pixel filter footprint.
            footprint = row + col <= tile + 1
            row, col = row[footprint], col[footprint]
        u = np.maximum(0, (col - 1) / (tile - 3))
        v = np.maximum(0, (row - 1) / (tile - 3))
        scale = np.maximum(1, u + v)
        u, v = u / scale, v / scale
        weights = np.stack((1 - u - v, u, v), axis=-1).reshape(-1, 3)
        slots = np.arange(len(face_ids))
        rows, columns = base_row + (slots // cols) * tile, (slots % cols) * tile
        texture_uv[face_ids, :, 0] = (columns[:,None] + [1.5, tile-1.5, 1.5]) / width
        texture_uv[face_ids, :, 1] = 1 - (rows[:,None] + [1.5, 1.5, tile-1.5]) / height
        tiles[tile] = (face_ids, rows, columns, row.ravel(), col.ravel(), weights)
        base_row += int(np.ceil(len(face_ids) / cols)) * tile
    return (height, width), texture_uv, tiles


def native_tile_batches(triangles, tiles, volume, z_spacing, radius, label):
    """Read the native TIFF in Z order and yield the tiles covered by each window."""
    bands = np.floor(triangles[:, :, 2].mean(axis=1) / 10).astype(int)
    z_groups = np.unique(bands)
    assert volume.flags.c_contiguous and volume.dtype == np.uint8
    overlap = None
    with open(volume.filename, 'rb', buffering=0) as file:
        for i, group in enumerate(z_groups):
            band_z = triangles[bands == group, :, 2]
            start = max(0, int(np.floor((band_z.min() - radius) / z_spacing)))
            stop = min(SOURCE_SHAPE[0], int(np.ceil((band_z.max() + radius) / z_spacing)) + 1)
            window = read_z_window(file, volume.offset, start, stop, overlap)
            overlap = start, window
            for tile, (face_ids, *_) in tiles.items():
                slots = np.flatnonzero(bands[face_ids] == group)
                for first in range(0, len(slots), 120):
                    yield tile, slots[first:first + 120], window, start
            if i == 0 or (i + 1) % 8 == 0 or i + 1 == len(z_groups):
                print(f'{label}: {i + 1}/{len(z_groups)} Z groups', flush=True)


def tile_sample_locations(tile_layout, slots, triangles, face_normals):
    face_ids, rows, columns, row, col, weights = tile_layout
    ids = face_ids[slots]
    xyz = np.einsum('si,fij->fsj', weights, triangles[ids]).reshape(-1, 3)
    normal = np.einsum('si,fij->fsj', weights, face_normals[ids]).reshape(-1, 3)
    norm = np.linalg.norm(normal, axis=1)
    assert np.min(norm) > 1e-8
    return xyz, normal / norm[:, None], rows[slots, None] + row, columns[slots, None] + col


def face_texture(vertices, faces, normals, volumes, spacing, native):
    """Bake the two fluorescence channels onto the surface texture."""
    triangles = vertices[faces]
    face_normals = normals[faces]
    shape, texture_uv, tiles = texture_layout(triangles, native)
    atlas = np.zeros((*shape, 3), np.uint8)

    def bake_batch(tile, slots, channels, sample_volumes=volumes, z_origin=0):
        xyz, normal, rr, cc = tile_sample_locations(tiles[tile], slots, triangles, face_normals)
        peaks, valid = intensity_mip(xyz, normal, sample_volumes, spacing, native, channels, z_origin)
        for output, channel in enumerate(channels):
            atlas[rr, cc, channel] = np.rint(peaks[:,output]).reshape(rr.shape).astype(np.uint8)
        if channels[0] == 0:
            atlas[rr, cc, 2] = valid.reshape(rr.shape).astype(np.uint8) * 255

    if native:
        # Read each stack in mostly increasing Z order instead of faulting in
        # individual pages for scattered samples on the external drive.
        for channel in (0, 1):
            samples = [None, None]
            radius = max(abs(offset) for offset in DEPTHS[channel])
            for tile, slots, window, start in native_tile_batches(
                triangles, tiles, volumes[channel], spacing[0], radius, (405, 488)[channel]
            ):
                samples[channel] = window
                bake_batch(tile, slots, (channel,), samples, start)
    else:
        for tile, (face_ids, *_) in tiles.items():
            for first in range(0, len(face_ids), 160):
                bake_batch(tile, np.arange(first, min(first+160,len(face_ids))), (0,1))
            print(f'Baked {len(face_ids):,} faces at tile size {tile}', flush=True)
    return atlas, texture_uv


def main(raw_dir, desktop):
    volumes, spacing, provenance = load_volumes(raw_dir)
    mesh_path = SURFACE / 'nuclei_projection_atlas/surface_detail_atlas_mesh.npz'
    mesh = np.load(mesh_path)
    vertices, faces = mesh['vertices'], mesh['faces']
    chart = np.load(SOI / 'flattening/selected_soi_conformal_mesh.npz')
    chart_faces = chart['source_face_indices']
    assert np.array_equal(vertices[faces[chart_faces]], chart['vertices_um'][chart['faces']])
    triangles = vertices[faces]
    cross = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    assert np.einsum('ij,ij->', cross, triangles[:,0]) > 0, 'Expected outward mesh winding'
    normals = np.zeros_like(vertices)
    for corners in faces.T:
        np.add.at(normals, corners, cross)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    atlas, texcoords = face_texture(vertices, faces, normals, volumes, spacing, provenance['native'])
    center_indices = triangles.mean(1)[:,::-1] / spacing
    valid = ((center_indices >= 0) & (center_indices <= np.asarray(SOURCE_SHAPE)-1)).all(axis=1)
    area = np.linalg.norm(cross, axis=1) / 2
    preview_report = OUT / 'projection_preview.json'
    if provenance['native'] and preview_report.is_file():
        # Lock the display scale to the previous volume for a fair comparison.
        levels = np.asarray(read_json(preview_report)['default_display_levels_405_488'])
    elif not provenance['native']:
        face_normals = cross / np.linalg.norm(cross, axis=1, keepdims=True)
        sampled, valid = intensity_mip(triangles.mean(1), face_normals, volumes, spacing, False)
        levels = np.clip(np.percentile(sampled[valid], [35, 99.3], axis=0), 0, 255).T
    else:
        centroid_uv = texcoords[valid].mean(axis=1)
        columns = (centroid_uv[:,0] * atlas.shape[1]).astype(int)
        rows = ((1-centroid_uv[:,1]) * atlas.shape[0]).astype(int)
        levels = np.percentile(atlas[rows, columns, :2], [35, 99.3], axis=0).T
    assert np.all(levels[:,1] > levels[:,0])
    chart_data = SOI / 'flattening'
    voronoi = json.loads((chart_data / 'st11_SOI_001_voronoi.json').read_text(encoding='utf-8'))
    with (chart_data / 'st11_SOI_001_nuclei_2d_3d.csv').open(newline='',encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    assert [r['nucleus_id'] for r in rows] == voronoi['source_nucleus_ids']
    camera = read_json(SOI / 'soi_selection.json')['camera']
    stream = io.BytesIO()
    Image.fromarray(atlas, 'RGB').save(stream, format='PNG', compress_level=5)
    payload = dict(
        vertices=packaged(vertices, '<f4'), faces=packaged(faces, '<u4'), normals=packaged(normals, '<f4'),
        atlas_uv=packaged(texcoords, '<f4'), chart_uv=packaged(chart['uv'], '<f4'),
        chart_faces=packaged(chart['faces'], '<u4'), chart_source_faces=packaged(chart_faces, '<u4'),
        boundary=chart['boundary_vertex_indices'].tolist(),
        nucleus_uv=[[float(r['soi_u']),float(r['soi_v'])] for r in rows],
        voronoi_lines=voronoi['edge_lines'],
        voronoi_xyz=packaged(surface_voronoi(chart, voronoi['edge_lines']), '<f4'),
        levels=levels.tolist(),
        camera=camera, depths=DEPTHS, native=provenance['native'])
    html = viewer_html(payload, base64.b64encode(stream.getvalue()).decode())
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = '' if provenance['native'] else '_preview'
    target = OUT / f'st11_surface_mip{suffix}.html'
    target.write_text(html, encoding='utf-8')
    if desktop:
        local = Path.home() / 'Desktop' / 'Urchin_HTML' / f'Surface_Dual_Channel_MIP{suffix}.html'
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(target, local)
        assert hashlib.sha256(local.read_bytes()).digest() == hashlib.sha256(target.read_bytes()).digest()
    report = dict(provenance, voxel_zyx_um=spacing.tolist(), faces=len(faces),
                  chart_faces=len(chart_faces), nuclei=len(rows), atlas_shape=atlas.shape,
                  depths_um_405_488=DEPTHS, step_um=STEP, default_display_levels_405_488=levels.tolist(),
                  valid_face_center_fraction=float(area[valid].sum()/area.sum()),
                  mesh_sha256=hashlib.sha256(mesh_path.read_bytes()).hexdigest(), html=str(target))
    (OUT / f'projection{suffix}.json').write_text(json.dumps(report, indent=2),encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, help='Directory with both exact native st-11 TIFFs')
    parser.add_argument('--desktop', action='store_true', help='Copy the finished viewer to Desktop/Urchin_HTML')
    args = parser.parse_args()
    main(args.raw_dir, args.desktop)
