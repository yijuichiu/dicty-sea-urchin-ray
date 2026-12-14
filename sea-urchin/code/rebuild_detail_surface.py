"""Rebuild the detailed st-11 Screened Poisson surface from curated centroids."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd

from run_urchin_screened_poisson import analyze_mesh, read_ascii_ply, write_mesh
from run_urchin_visibility_poisson import exterior_samples


def rebuild(centroid_csv, solver, output):
    if output.exists():
        raise FileExistsError(output)
    solver = solver.resolve(strict=True)
    table = pd.read_csv(centroid_csv)
    points = table[["x_um", "y_um", "z_um"]].to_numpy()
    selected, normals, _, sampling = exterior_samples(points, factor=100, views=96, k=48)

    with tempfile.TemporaryDirectory(prefix="st11-poisson-") as directory:
        oriented = Path(directory) / "oriented.bnpts"
        raw = Path(directory) / "raw.ply"
        np.column_stack([points[selected], normals]).astype("<f4").tofile(oriented)
        subprocess.run(
            [str(solver), "--in", str(oriented), "--out", str(raw), "--depth", "8",
             "--pointWeight", "4", "--samplesPerNode", "1.5", "--scale", "1.3",
             "--bType", "2", "--maxMemory", "1", "--ascii", "--performance"],
            env=dict(os.environ, OMP_NUM_THREADS="4"), check=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240,
        )
        vertices, faces = read_ascii_ply(raw)

    _, vertices, faces = analyze_mesh(vertices, faces)
    stats, _, _ = analyze_mesh(vertices, faces)
    if stats["boundary_edges"] or stats["nonmanifold_edges"]:
        raise ValueError("Reconstructed surface is not closed and manifold")
    write_mesh(output, vertices, faces)
    return {
        "input_point_count": len(points),
        "exterior_samples": sampling["surface_candidate_count"],
        "mesh_vertices": len(vertices),
        "mesh_faces": len(faces),
        "genus": stats["total_genus_if_closed_orientable"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("centroids", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--solver", type=Path, required=True, help="Path to PoissonRecon 18.76")
    args = parser.parse_args()
    print(json.dumps(rebuild(args.centroids, args.solver, args.output), indent=2))
