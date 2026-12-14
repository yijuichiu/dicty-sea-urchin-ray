"""Generate alpha-shape outer meshes from an XYZ point-cloud CSV."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import plotly
import plotly.graph_objects as go
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError

from pointcloud_io import (
    add_input_arguments, load_points, output_transaction, positive_values, write_ply, write_summary,
)


OPPOSITE_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


def component_labels(mask, neighbors):
    cells = np.flatnonzero(mask)
    adjacent = neighbors[cells]
    row, column = np.where((adjacent >= 0) & mask[adjacent])
    adjacency = coo_matrix(
        (np.ones(len(row), dtype=bool), (cells[row], adjacent[row, column])),
        shape=(len(mask), len(mask)),
    )
    return connected_components(adjacency.tocsr(), directed=False)[1]


def tetrahedron_geometry(points):
    if len(points) < 4:
        raise ValueError("A 3D alpha shape requires at least four noncoplanar points.")
    try:
        triangulation = Delaunay(points)
    except QhullError as error:
        raise ValueError("The points do not define a full-dimensional 3D Delaunay triangulation.") from error
    offsets = points[triangulation.simplices[:, 1:]] - points[triangulation.simplices[:, :1]]
    determinants = np.linalg.det(offsets)
    volume = np.abs(determinants) / 6
    scale = np.linalg.norm(offsets, axis=2).max(axis=1)
    regular = np.abs(determinants) > np.finfo(float).eps * scale ** 3
    radius = np.full(len(volume), np.inf)
    rhs = np.sum(offsets[regular] ** 2, axis=2) / 2
    centers = np.linalg.solve(offsets[regular], rhs[:, :, None])[:, :, 0]
    radius[regular] = np.linalg.norm(centers, axis=1)
    return triangulation, volume, radius


def outer_surface(points, triangulation, volumes, circumradius, radius):
    neighbors = triangulation.neighbors
    tetrahedra = triangulation.simplices
    kept = circumradius <= radius
    if not kept.any():
        return np.empty((0, 3), dtype=np.int32), {
            "radius": float(radius), "status": "empty", "points_in_main_component": 0,
            "retained_components": 0, "main_volume_fraction": 0.0, "volume": 0.0,
            "vertices": 0, "faces": 0, "open_edges": 0, "nonmanifold_edges": 0,
        }
    labels = component_labels(kept, neighbors)
    component_volume = np.bincount(labels[kept], weights=volumes[kept])
    main = kept & (labels == component_volume.argmax())
    empty = ~main
    labels = component_labels(empty, neighbors)
    reaches_hull = empty & (neighbors < 0).any(axis=1)
    exterior = empty & np.isin(labels, labels[reaches_hull])
    inside = ~exterior
    cell, opposite = np.where(inside[:, None] & ((neighbors < 0) | exterior[neighbors]))
    faces = tetrahedra[cell[:, None], OPPOSITE_FACES[opposite]].copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    interior_direction = points[tetrahedra[cell, opposite]] - a
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), interior_direction) > 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, incidence = np.unique(edges, axis=0, return_counts=True)
    stats = {
        "radius": float(radius), "status": "ok",
        "points_in_main_component": int(np.unique(tetrahedra[main]).size),
        "retained_components": int(np.count_nonzero(component_volume)),
        "main_volume_fraction": float(component_volume.max() / component_volume.sum()),
        "volume": float(volumes[inside].sum()),
        "vertices": int(np.unique(faces).size), "faces": len(faces),
        "open_edges": int(np.count_nonzero(incidence == 1)),
        "nonmanifold_edges": int(np.count_nonzero(incidence > 2)),
    }
    return faces, stats


def vertex_colors(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    face_normals = np.cross(b - a, c - a)
    normals = np.zeros_like(vertices)
    for corner in faces.T:
        np.add.at(normals, corner, face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    key = np.array([0.30, -0.80, 0.72])
    fill = np.array([-0.70, 0.32, 0.55])
    brightness = np.minimum(
        0.28 + 0.72 * np.maximum(normals @ (key / np.linalg.norm(key)), 0)
        + 0.33 * np.maximum(normals @ (fill / np.linalg.norm(fill)), 0), 1,
    )
    colors = np.rint(brightness[:, None] * [166, 205, 224]).astype(int)
    return [f"rgb({r},{g},{b})" for r, g, b in colors]


def camera(eye, up=(0, 0, 1)):
    return dict(eye=dict(zip("xyz", eye)), up=dict(zip("xyz", up)),
                projection=dict(type="orthographic"))


def write_viewer(path, points, meshes, radii, default, unit):
    figure = go.Figure()
    default_empty = len(meshes[default]) == 0
    for radius in radii:
        original, local = np.unique(meshes[radius], return_inverse=True)
        faces = local.reshape(-1, 3)
        vertices = points[original]
        figure.add_trace(go.Mesh3d(
            x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            vertexcolor=vertex_colors(vertices, faces),
            lighting=dict(ambient=1, diffuse=0, specular=0),
            visible=(radius == default), hoverinfo="skip",
        ))
    figure.add_trace(go.Scatter3d(
        x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers",
        marker=dict(size=2.2, color="#739db8", opacity=0.82),
        visible=default_empty, hoverinfo="skip", name="Points",
    ))
    views = {
        "angled": camera((0.89, -1.18, 0.68)), "side": camera((1.45, 0, 0)),
        "bottom": camera((0, 0, -1.45), (0, 1, 0)),
        "top": camera((0, 0, 1.45), (0, 1, 0)),
    }
    hidden_axis = dict(visible=False)
    figure.update_layout(
        template="none", showlegend=False, paper_bgcolor="#0e151d",
        scene=dict(bgcolor="#0e151d", aspectmode="data", camera=views["angled"],
                   xaxis=hidden_axis, yaxis=hidden_axis, zaxis=hidden_axis, dragmode="orbit"),
        margin=dict(l=8, r=8, t=8, b=8), uirevision="alpha-viewer",
    )
    script = """
const graph = document.getElementById('{plot_id}');
const radius = document.getElementById('radius');
const view = document.getElementById('view');
const showFaces = document.getElementById('show-faces');
const showPoints = document.getElementById('show-points');
const opacity = document.getElementById('opacity');
const radii = __RADII__;
const views = __VIEWS__;
const meshIndices = radii.map((_, i) => i);
function updateLayers() {
    const active = Number(radius.value);
    const visible = radii.map(r => showFaces.checked && r === active);
    visible.push(showPoints.checked);
    Plotly.restyle(graph, {visible});
}
[radius, showFaces, showPoints].forEach(control => control.addEventListener('change', updateLayers));
opacity.addEventListener('change', () => Plotly.restyle(graph, {opacity: Number(opacity.value)}, meshIndices));
let changingView = false;
view.addEventListener('change', async () => {
    if (view.value === 'custom') return;
    changingView = true;
    try { await Plotly.relayout(graph, {'scene.camera': views[view.value]}); }
    finally { changingView = false; }
});
graph.on('plotly_relayout', event => {
    if (!changingView && Object.keys(event).some(key => key.startsWith('scene.camera'))) view.value = 'custom';
});
""".replace("__RADII__", json.dumps(radii)).replace("__VIEWS__", json.dumps(views))
    plot = figure.to_html(
        full_html=False, include_plotlyjs=True, default_height="100%", div_id="alpha-plot",
        config=dict(displayModeBar=False, responsive=True, scrollZoom=True), post_script=script,
    )
    from html import escape
    label = "µm" if unit == "um" else unit
    options = "".join(
        f'<option value="{r}"{" selected" if r == default else ""}>{r:g} {escape(label)}</option>'
        for r in radii
    )
    shell = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    shell = shell.replace("__RADII__", options).replace("__POINTS_CHECKED__", "checked" if default_empty else "")
    path.write_text(shell.replace("__PLOT__", plot), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--radii", nargs="+", type=float, default=[45.0],
                        help="Maximum tetrahedron circumradii, in input coordinate units.")
    parser.add_argument("--default-radius", type=float, help="Initially selected HTML radius and exported PLY radius.")
    args = parser.parse_args()
    try:
        radii = positive_values(args.radii, "--radii").tolist()
        default = args.default_radius if args.default_radius is not None else (45.0 if 45.0 in radii else radii[0])
        if default not in radii:
            raise ValueError("--default-radius must be one of --radii.")
        points, mapping, metadata = load_points(args)
        triangulation, volumes, circumradius = tetrahedron_geometry(points)
        meshes, stats = {}, []
        for radius in radii:
            meshes[radius], row = outer_surface(points, triangulation, volumes, circumradius, radius)
            stats.append(row)
            print(f"Alpha radius {radius:g}: {row['faces']:,} faces, {row['vertices']:,} surface vertices.", flush=True)
        metadata.update(method="alpha_shape_outer_surface", radii=radii, default_radius=default,
                        component_rule="largest retained component by volume; enclosed cavities filled",
                        tetrahedra=len(volumes), meshes=stats,
                        versions=dict(numpy=np.__version__, scipy=scipy.__version__, plotly=plotly.__version__))
        with output_transaction(args.output) as stage:
            mapping.to_csv(stage / "vertices.csv", index=False)
            if not args.no_html:
                write_viewer(stage / "viewer.html", points, meshes, radii, default, args.unit)
            if not args.no_ply:
                source_indices, local = np.unique(meshes[default], return_inverse=True)
                write_ply(stage / "surface.ply", points[source_indices], source_indices, local.reshape(-1, 3),
                          comment=f"alpha radius {default:g}; unit {args.unit}")
            write_summary(stage, metadata)
        print(args.output.expanduser().resolve())
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
