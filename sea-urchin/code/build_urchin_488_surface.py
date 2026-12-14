"""Reconstruct the visible ST11–14 larval envelope and project native 488 fluorescence."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import shutil

import fast_simplification
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
from skimage.morphology import ball, disk
import tifffile

import build_st11_surface_mip as st11
from build_urchin_488_batch import RAW_DIR, VAE_DATA, source_check


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "st12_st14_488_surface"
DESKTOP = Path.home() / "Desktop" / "Urchin_HTML"
THRESHOLD = {12: 14, 13: 31, 14: 13}
BLACK = {12: 12, 13: 25, 14: 11}
OFFSETS = np.arange(-6, 1.01, .5)
DIAGONALS = ((1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1),
             (0, 1, 1), (0, 1, -1), (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1))


def largest_component(mask):
    labels, count = ndi.label(mask, structure=ndi.generate_binary_structure(3, 2))
    if count == 0:
        raise ValueError("No connected larval fluorescence above the geometry threshold")
    size = np.bincount(labels.ravel())[1:]
    return labels == (size.argmax() + 1)


def silhouette(mask, oblique=False):
    padded = np.pad(mask, 4)
    closed = ndi.binary_closing(padded, structure=disk(3))
    filled = ndi.binary_fill_holes(closed)
    if oblique:
        # Allow one sampling cell for rounding after oblique projection.
        filled = ndi.binary_dilation(filled, structure=disk(1))
    return filled[4:-4, 4:-4]


def visual_hull(support):
    """Intersect silhouettes, retaining concavities visible from the 13 views."""
    xy = silhouette(support.any(axis=0))
    xz = silhouette(support.any(axis=1))
    yz = silhouette(support.any(axis=2))
    candidates = np.argwhere(xy[None] & xz[:, None] & yz[:, :, None])
    points = np.argwhere(support).astype(np.float32)
    for direction in DIAGONALS:
        axis = np.asarray(direction, np.float32)
        axis /= np.linalg.norm(axis)
        u = np.cross(axis, np.eye(3, dtype=np.float32)[np.argmin(np.abs(axis))])
        u /= np.linalg.norm(u)
        basis = np.stack((u, np.cross(axis, u)), axis=1)
        coords = np.rint(points @ basis).astype(np.int32)
        origin = coords.min(axis=0) - 4
        coords -= origin
        image = np.zeros(tuple(coords.max(axis=0) + 5), dtype=bool)
        image[tuple(coords.T)] = True
        angular_support = silhouette(image, oblique=True)
        projected = np.rint(candidates.astype(np.float32) @ basis).astype(np.int32) - origin
        valid = ((projected >= 0) & (projected < angular_support.shape)).all(axis=1)
        candidates = candidates[valid]
        candidates = candidates[angular_support[tuple(projected[valid].T)]]
    mask = np.zeros_like(support)
    mask[tuple(candidates.T)] = True
    return largest_component(ndi.binary_fill_holes(mask | support))


def is_closed_manifold(faces):
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    return bool(np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2))


def simplify_surface(vertices, faces, target=35000):
    if len(faces) <= target:
        return vertices, faces
    simplified = fast_simplification.simplify(np.ascontiguousarray(vertices),
                                              np.ascontiguousarray(faces), target_count=target)
    if is_closed_manifold(simplified[1]):
        return simplified
    # Preserve the closed surface when an edge collapse would identify two sheets.
    import pyvista as pv
    from vtkmodules.vtkFiltersCore import vtkDecimatePro

    poly = pv.PolyData(vertices, np.column_stack((np.full(len(faces), 3), faces)).ravel())
    decimator = vtkDecimatePro()
    decimator.SetInputData(poly)
    decimator.SetTargetReduction(1 - target / len(faces))
    decimator.PreserveTopologyOn()
    decimator.SplittingOff()
    decimator.BoundaryVertexDeletionOff()
    decimator.Update()
    mesh = pv.wrap(decimator.GetOutput())
    return np.asarray(mesh.points, dtype=float), mesh.faces.reshape(-1, 4)[:, 1:]


def make_geometry(stack):
    source = VAE_DATA / "context_volumes" / f"st-{stack}.npz"
    with np.load(source, allow_pickle=False) as ctx:
        volume = ctx["channel488"]
        axis_um = [ctx[key] for key in ("sourceZ_um", "sourceY_um", "sourceX_um")]
        counts = ctx["sourceZcounts"]
        source_shape = tuple(ctx["sourceShapeZYX"])
        voxel = ctx["source_voxel_zyx_um"]
        if int(counts.sum()) != source_shape[0]:
            raise ValueError("Geometry context does not cover the full Z stack")
    origin = np.array([axis[0] for axis in axis_um])
    extent = np.array([axis[-1] - axis[0] for axis in axis_um])
    z_count = int(round(extent[0] / 2.08)) + 1
    z_uniform = np.linspace(axis_um[0][0], axis_um[0][-1], z_count)
    z_at = np.interp(z_uniform, axis_um[0], np.arange(len(axis_um[0])))
    lo = np.floor(z_at).astype(int)
    weight = (z_at - lo).astype(np.float32)[:, None, None]
    coarse = volume[lo] * (1 - weight) + volume[np.minimum(lo + 1, len(volume) - 1)] * weight
    spacing = extent / (np.array(coarse.shape) - 1)
    smooth = ndi.gaussian_filter(coarse, .7)
    signal = smooth >= THRESHOLD[stack]
    padded = np.pad(signal, 5)
    closed = ndi.binary_closing(padded, structure=ball(3))
    opened = ndi.binary_opening(closed, structure=ball(2))
    support = largest_component(opened[5:-5, 5:-5, 5:-5])
    hull = visual_hull(support)
    # Mild smoothing affects geometry only. The image texture is read from TIFF.
    field = ndi.gaussian_filter(np.pad(hull, 2).astype(np.float32), .85)
    coords, faces, _, _ = marching_cubes(field, .45, allow_degenerate=False, gradient_direction="ascent")
    vertices = (coords[:, ::-1] - 2) * spacing[::-1] + origin[::-1]
    vertices, faces = simplify_surface(vertices, faces)
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    signed = (triangles[:, 0] * cross).sum()
    if signed < 0:
        faces = faces[:, [0, 2, 1]]
        cross *= -1
    if not is_closed_manifold(faces):
        raise RuntimeError("Reconstructed exterior has open or nonmanifold edges")
    normals = np.zeros_like(vertices)
    for side in faces.T:
        np.add.at(normals, side, cross)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    # Mesh closure near the acquired borders is needed computationally. Do not
    # put a fluorescence texture on a face that caps a clipped acquisition.
    last_centers_xyz = (origin + extent)[::-1]
    centers = triangles.mean(axis=1)
    face_normal = cross / np.linalg.norm(cross, axis=1, keepdims=True)
    low_crop = (centers < origin[::-1] + .85 * spacing[::-1]) & (face_normal < -.78)
    high_crop = (centers > last_centers_xyz - .85 * spacing[::-1]) & (face_normal > .78)
    caps = (low_crop | high_crop).any(axis=1)
    print(f"ST{stack}: {len(faces):,} mesh faces, {caps.sum():,} acquisition-edge caps omitted",
          flush=True)
    return vertices, faces, normals, caps, spacing, voxel, source_shape


def texture_surface(vertices, faces, normals, cap, raw, voxel, stack):
    triangles = vertices[faces]
    face_normals = normals[faces]
    # Each 32-pixel tile uses four 16-pixel slots. Reserve three rows for
    # rounding the two tile groups to full rows within a 4096² atlas.
    slots = (4096 // 16) ** 2
    reserved = 3 * (4096 // 16)
    large_face_limit = max(0, (slots - reserved - len(triangles)) // 3)
    shape, uv, tiles = st11.texture_layout(triangles, native=True, large_face_limit=large_face_limit)
    atlas = np.zeros(shape, dtype=np.uint8)
    limits = np.array(raw.shape) - 1
    z_spacing = voxel[0]
    z_groups = (triangles[:, :, 2].mean(axis=1) / (20 * z_spacing)).astype(int)
    selected = np.flatnonzero(~cap)
    groups = np.unique(z_groups[selected])
    clip_faces = np.zeros(len(faces), dtype=np.int64)
    for i, group in enumerate(groups, 1):
        indices = np.flatnonzero((z_groups == group) & ~cap)
        zz = triangles[indices, :, 2]
        first = max(0, int(np.floor((zz.min() - 7) / z_spacing)))
        last = min(raw.shape[0], int(np.ceil((zz.max() + 7) / z_spacing)) + 2)
        window = np.array(raw[first:last], copy=True, order="C")
        for tile in tiles.values():
            face_ids = tile[0]
            slots = np.flatnonzero((z_groups[face_ids] == group) & ~cap[face_ids])
            for offset in range(0, len(slots), 96):
                batch = slots[offset:offset + 96]
                xyz, normal, rows, cols = st11.tile_sample_locations(tile, batch, triangles, face_normals)
                center = xyz[:, ::-1] / voxel
                direction = normal[:, ::-1] / voxel
                peak = np.zeros(len(center), dtype=np.float32)
                covered = np.zeros(len(center), dtype=bool)
                for depth in OFFSETS:
                    coords = center + depth * direction
                    valid = ((coords >= 0) & (coords <= limits)).all(axis=1)
                    valid &= (coords[:, 0] >= first) & (coords[:, 0] <= last - 1)
                    indices_z = coords[valid].T
                    indices_z[0] -= first
                    intensity = ndi.map_coordinates(window, indices_z, order=1, mode="nearest",
                                                    output=np.float32, prefilter=False)
                    peak[valid] = np.maximum(peak[valid], intensity)
                    covered |= valid
                atlas[rows, cols] = np.rint(peak).reshape(rows.shape).astype(np.uint8)
                clip_faces[face_ids[batch]] = (~covered).reshape(rows.shape).sum(axis=1)
        if i == 1 or i == len(groups) or i % 6 == 0:
            print(f"ST{stack}: projected {i}/{len(groups)} Z groups", flush=True)
    return atlas, uv, clip_faces


def png_base64(atlas):
    stream = io.BytesIO()
    Image.fromarray(atlas).save(stream, format="PNG", compress_level=5)
    return base64.b64encode(stream.getvalue()).decode()


def save_viewer(path, html):
    pending = path.with_suffix(".tmp")
    pending.write_text(html, encoding="utf-8")
    pending.replace(path)
    desktop = DESKTOP / path.name
    pending = desktop.with_suffix(".tmp")
    shutil.copyfile(path, pending)
    if hashlib.sha256(pending.read_bytes()).digest() != hashlib.sha256(path.read_bytes()).digest():
        raise RuntimeError("Desktop copy did not match the generated viewer")
    pending.replace(desktop)


def write_viewer(stack, vertices, faces, normals, atlas, uv, black, white, path):
    model = dict(vertices=st11.packaged(vertices, "<f4"), faces=st11.packaged(faces, "<u4"),
                 normals=st11.packaged(normals, "<f4"), uv=st11.packaged(uv, "<f4"), levels=[black, white])
    shell = (ROOT / "urchin_488_surface_viewer.html").read_text(encoding="utf-8")
    lib = (st11.SURFACE / "soi_selection" / "viewer_libraries.js").read_text(encoding="utf-8")
    html = (shell.replace("__TITLE__", f"ST{stack} · 488 Surface")
            .replace("__LIBRARIES__", lib)
            .replace("__MODEL__", json.dumps(model, separators=(",", ":")))
            .replace("__ATLAS__", png_base64(atlas)))
    save_viewer(path, html)


def restore_st11():
    """Publish the original closed ST11 mesh with the verified native local MIP."""
    mesh_path = st11.SURFACE / "nuclei_projection_atlas" / "surface_detail_atlas_mesh.npz"
    focus_dir = st11.OUT / "membrane_local_focus"
    focus_path = focus_dir / "st11_surface_mip_488_local_focus.html"
    focus_report = json.loads((focus_dir / "projection_local_focus.json").read_text(encoding="utf-8"))
    projection_report = json.loads((st11.OUT / "projection.json").read_text(encoding="utf-8"))
    mesh_hash = hashlib.sha256(mesh_path.read_bytes()).hexdigest()
    if not projection_report["native"] or mesh_hash != projection_report["mesh_sha256"]:
        raise ValueError("Original ST11 projection must match the saved native-image mesh")

    raw_path = Path(focus_report["native_488_source"]["path"])
    fingerprint = source_check(raw_path, 11)
    if fingerprint != focus_report["native_488_source"]["fingerprint"]:
        raise ValueError("The saved local projection must match the original 488 TIFF")

    page = focus_path.read_text(encoding="utf-8")
    model = json.loads(gzip.decompress(base64.b64decode(
        re.search(r'^const modelPacked = "([A-Za-z0-9+/=]+)";$', page, re.M)[1]
    )))
    if not model["native"] or model["membrane_default"] != 2:
        raise ValueError("The original viewer must select its native local ridge projection")
    packed = re.search(r'^const membraneAtlasBase64 = "([A-Za-z0-9+/=]+)";$', page, re.M)[1]
    # Channel order in the original RGB atlas is fixed depth, local ridge, local variance.
    with Image.open(io.BytesIO(base64.b64decode(packed))) as texture:
        atlas = np.array(texture.getchannel("G"))
    with np.load(mesh_path, allow_pickle=False) as mesh:
        vertices, faces = mesh["vertices"], mesh["faces"]
    viewer_vertices = np.frombuffer(base64.b64decode(model["vertices"]), "<f4").reshape(-1, 3)
    viewer_faces = np.frombuffer(base64.b64decode(model["faces"]), "<u4").reshape(-1, 3)
    normals = np.frombuffer(base64.b64decode(model["normals"]), "<f4").reshape(-1, 3)
    uv = np.frombuffer(base64.b64decode(model["atlas_uv"]), "<f4").reshape(-1, 3, 2)
    if (not np.array_equal(vertices.astype("<f4"), viewer_vertices)
            or not np.array_equal(faces, viewer_faces) or not is_closed_manifold(faces)):
        raise ValueError("Original texture coordinates must match every face of the closed ST11 mesh")

    white = model["levels"][1][1]
    model["levels"][1] = [0, white]
    output = ROOT / "results" / "st11_488_surface"
    output.mkdir(parents=True, exist_ok=True)
    target = output / "ST11_488_Surface_MIP.html"
    with np.load(focus_dir / "st11_488_local_depths.npz", allow_pickle=False) as depth:
        if not np.array_equal(depth["faces"], faces) or not np.array_equal(depth["vertices_um"], vertices):
            raise ValueError("The saved local-depth field must match the displayed surface")
        model["local_depth"] = st11.packaged(depth["depths_um"][0], "<f4")
    model["voxel_xyz_um"] = projection_report["voxel_zyx_um"][::-1]
    model["source_xyz"] = list(st11.SOURCE_SHAPE[::-1])
    model["surface_only"] = True
    raw_dir = st11.OUT / "raw_488_volume"
    raw_viewer = raw_dir / "st11_488_raw_tiff_3d.html"
    raw_report = json.loads((raw_dir / "st11_488_volume_provenance.json").read_text(encoding="utf-8"))
    if raw_report["source"]["fingerprint"] != fingerprint or raw_report["source_shape_zyx"] != list(st11.SOURCE_SHAPE):
        raise ValueError("The original 3D viewer must come from the same ST11 488 TIFF")
    raw_html = raw_viewer.read_bytes()
    source = raw_html.decode("utf-8")
    metadata = re.search(r'<script id="metadata" type="application/json">(.*?)</script>', source, re.S)
    config = json.loads(metadata[1])
    config["volumes"] = [volume for volume in config["volumes"] if volume["key"] == "whole"]
    whole_data = re.search(r'<script id="data-whole" type="application/octet-stream">[^<]+</script>', source)
    if len(config["volumes"]) != 1 or whole_data is None:
        raise ValueError("The original viewer must contain the whole ST11 488 volume")
    template = (ROOT / "st11_488_volume_viewer.html").read_text(encoding="utf-8")
    template = template.replace('<select id="dataset"', '<select hidden id="dataset"')
    runtime = (ROOT / "st11_488_volume_viewer.js").read_text(encoding="utf-8")
    embedded = (template.replace("__METADATA__", json.dumps(config))
                .replace("__VOLUME_DATA__", whole_data[0]).replace("__RUNTIME__", runtime)).encode("utf-8")
    raw_payload = base64.b64encode(gzip.compress(embedded, compresslevel=3, mtime=0)).decode()
    html = st11.viewer_html(model, png_base64(atlas), shell_name="st11_488_soi_viewer.html")
    html = html.replace("__RAW_VOLUME_GZIP__", raw_payload)
    save_viewer(target, html)
    np.savez_compressed(output / "ST11_488_surface.npz", vertices_xyz_um=vertices, faces=faces,
                        normals=normals, visible_faces=np.ones(len(faces), dtype=bool),
                        texture_uv=uv, intensity=atlas)
    report = dict(
        source=str(raw_path), source_sampled_sha256=fingerprint, source_shape_zyx=list(st11.SOURCE_SHAPE),
        voxel_zyx_um=projection_report["voxel_zyx_um"],
        geometry="Original Detailed Screened Poisson mesh from the ST11 Local Focus projection",
        mesh_path=str(mesh_path), mesh_sha256=mesh_hash, boundary_edges=0,
        total_faces=len(faces), visible_faces=len(faces), omitted_caps=0,
        fluorescence="Original native-TIFF Local Ridge Focus maximum intensity projection",
        source_viewer=str(focus_path), local_depth_search_um=focus_report["local_depth_search_um"],
        projection_half_width_um=focus_report["thin_projection_half_width_um"],
        projection_step_um=focus_report["step_um"], display_levels=model["levels"][1],
        texture_sha256=hashlib.sha256(atlas.tobytes()).hexdigest(),
        soi_id="SOI_001", soi_faces=len(base64.b64decode(model["chart_faces"])) // 12,
        voronoi_polylines=len(model["voronoi_lines"]),
        raw_3d_viewer=str(raw_viewer), raw_3d_viewer_sha256=hashlib.sha256(raw_html).hexdigest(),
        embedded_3d_viewer_sha256=hashlib.sha256(embedded).hexdigest(),
        comparison_location="Center of the native 488 projection window, interpolated on the clicked surface face.",
    )
    target.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"ST11: original closed mesh, {len(faces):,} faces and exact native local-focus texture.", flush=True)
    print(target, flush=True)


def run(stack):
    if stack == 11:
        restore_st11()
        return
    vertices, faces, normals, caps, spacing, voxel, source_shape = make_geometry(stack)
    source = RAW_DIR / f"st-{stack}_fixed-salty-PFA_full-stack_488.tif"
    fingerprint = source_check(source, stack)
    raw = tifffile.memmap(source, mode="r")
    if raw.shape != source_shape or raw.dtype != np.uint8:
        raise ValueError(f"{source.name} has the wrong dimensions or dtype")
    atlas, uv, uncovered = texture_surface(vertices, faces, normals, caps, raw, voxel, stack)
    values = atlas[atlas > 0]
    if values.size < 1000:
        raise ValueError("Surface texture has too few valid samples")
    white = float(max(BLACK[stack] + 36, np.percentile(values, 99)))
    output = OUT
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"ST{stack}_488_Surface_MIP.html"
    write_viewer(stack, vertices, faces[~caps], normals, atlas, uv[~caps], BLACK[stack], white, target)
    np.savez_compressed(output / f"ST{stack}_488_surface.npz", vertices_xyz_um=vertices, faces=faces,
                        normals=normals, visible_faces=~caps, texture_uv=uv, intensity=atlas)
    report = dict(
        source=str(source), source_sampled_sha256=fingerprint, source_shape_zyx=list(map(int, source_shape)),
        voxel_zyx_um=voxel.tolist(), projection_offset_um=OFFSETS.tolist(),
        fluorescence="Trilinear samples of the original TIFF; maximum along each surface normal.",
        geometry="13-view visual hull of connected 488 foreground; marching cubes with light mesh smoothing.",
        geometry_threshold=THRESHOLD[stack], morphology_grid_zyx_um=spacing.tolist(),
        total_faces=len(faces), visible_faces=int((~caps).sum()), omitted_caps=int(caps.sum()),
        texture_samples_with_no_valid_source=int(uncovered.sum()),
        display_levels=[BLACK[stack], white],
    )
    target.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stacks", nargs="+", type=int, choices=(11, *THRESHOLD))
    args = parser.parse_args()
    for stack_id in args.stacks:
        run(stack_id)
