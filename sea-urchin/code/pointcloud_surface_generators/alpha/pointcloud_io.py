"""CSV input, indexed PLY output, and transactional output shared by the local tool."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


def add_input_arguments(parser):
    parser.add_argument("--input", required=True, type=Path, help="CSV containing 3D coordinates.")
    parser.add_argument("--output", required=True, type=Path, help="Directory for generated files.")
    parser.add_argument("--columns", nargs=3, metavar=("X", "Y", "Z"),
                        help="Coordinate columns. Automatically detects x_um/y_um/z_um or x/y/z.")
    parser.add_argument("--id-column", help="Optional point ID column. Defaults to nucleus_id when present.")
    parser.add_argument("--unit", default="um", help="Coordinate unit label. Values are used as supplied.")
    parser.add_argument("--no-html", action="store_true", help="Skip the offline HTML viewer.")
    parser.add_argument("--no-ply", action="store_true", help="Skip the default parameter's PLY mesh.")


def positive_values(values, name):
    result = np.unique(np.asarray(values, dtype=np.float64))
    if not len(result) or not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError(f"{name} must contain finite, positive values.")
    return result


def load_points(args):
    source = args.input.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    if source.parent == output and source.name in {"vertices.csv", "summary.json", "surface.ply", "viewer.html"}:
        raise ValueError("Choose an output directory whose generated files do not replace the input CSV.")
    header = pd.read_csv(source, nrows=0).columns
    columns = args.columns
    if columns is None:
        columns = next((names for names in (("x_um", "y_um", "z_um"), ("x", "y", "z"))
                        if all(name in header for name in names)), None)
    if columns is None or any(name not in header for name in columns):
        raise ValueError("Specify three existing coordinate columns with --columns X Y Z.")
    id_column = args.id_column or ("nucleus_id" if "nucleus_id" in header else None)
    if id_column and id_column not in header:
        raise ValueError(f"ID column {id_column!r} is absent from the CSV.")
    table = pd.read_csv(source, dtype={id_column: str} if id_column else None, keep_default_na=False)
    points = np.ascontiguousarray(table[list(columns)].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64))
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("The CSV must contain at least one row and finite numeric XYZ coordinates.")
    if len(points) > np.iinfo(np.int32).max:
        raise ValueError("PLY source indices require at most 2,147,483,647 input rows.")
    _, first, multiplicity = np.unique(points, axis=0, return_index=True, return_counts=True)
    if np.any(multiplicity > 1):
        examples = first[multiplicity > 1][:5].tolist()
        raise ValueError(f"Repeated XYZ coordinates found near zero-based rows {examples}. Resolve them in the input CSV.")
    mapping = pd.DataFrame(points, columns=["x", "y", "z"])
    mapping.insert(0, "source_index", np.arange(len(points), dtype=np.int32))
    if id_column:
        mapping.insert(1, "point_id", table[id_column].to_numpy())
    metadata = {
        "input_csv": str(source),
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "point_count": len(points),
        "coordinate_columns": list(columns),
        "id_column": id_column,
        "unit": args.unit,
        "index_base": 0,
    }
    return points, mapping, metadata


def write_ply(path, points, source_indices, faces, edges=None, comment=""):
    """Write exact input coordinates and zero-based mesh indices in binary little endian."""
    source_indices = np.asarray(source_indices, dtype=np.int32)
    header = [
        "ply", "format binary_little_endian 1.0",
        "comment " + comment.replace("\n", " ").replace("\r", " "),
        f"element vertex {len(points)}",
        "property double x", "property double y", "property double z", "property int source_index",
    ]
    if edges is not None:
        header.extend([f"element edge {len(edges)}", "property int vertex1", "property int vertex2"])
    header.extend([f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header", ""])
    vertex_records = np.empty(len(points), dtype=[("xyz", "<f8", (3,)), ("source_index", "<i4")])
    vertex_records["xyz"] = points
    vertex_records["source_index"] = source_indices
    with Path(path).open("wb") as handle:
        handle.write("\n".join(header).encode("utf-8"))
        vertex_records.tofile(handle)
        if edges is not None:
            for start in range(0, len(edges), 200_000):
                np.asarray(edges[start:start + 200_000], dtype="<i4").tofile(handle)
        for start in range(0, len(faces), 200_000):
            block = faces[start:start + 200_000]
            records = np.empty(len(block), dtype=[("count", "u1"), ("indices", "<i4", (3,))])
            records["count"] = 3
            records["indices"] = block
            records.tofile(handle)


def write_summary(stage, metadata):
    files = {}
    for path in sorted(Path(stage).iterdir()):
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1_048_576), b""):
                    digest.update(block)
            files[path.name] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    metadata["files"] = files
    (Path(stage) / "summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def publish(stage, output):
    files = sorted((p for p in stage.iterdir() if p.is_file()), key=lambda p: p.name == "summary.json")
    for source in files:
        target = output / source.name
        if target.exists() and not target.is_file():
            raise ValueError(f"Output path is occupied by a directory: {target}")
    backups = stage / "previous"
    backups.mkdir()
    installed = []
    saved = []
    try:
        for source in files:
            target = output / source.name
            if target.exists():
                os.replace(target, backups / source.name)
                saved.append(source.name)
            os.replace(source, target)
            installed.append(source.name)
    except BaseException:
        for name in reversed(installed):
            (output / name).unlink()
        for name in saved:
            os.replace(backups / name, output / name)
        raise


@contextmanager
def output_transaction(directory):
    output = directory.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".surface_generation.lock"
    try:
        handle = lock.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise RuntimeError(f"Another run owns {lock}. If its process has ended, remove that lock and rerun.") from error
    try:
        with handle:
            handle.write(str(os.getpid()) + "\n")
        with tempfile.TemporaryDirectory(dir=output, prefix=".surface-build-") as temporary:
            stage = Path(temporary)
            yield stage
            publish(stage, output)
    finally:
        lock.unlink(missing_ok=True)
