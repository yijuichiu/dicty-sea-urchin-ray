"""Build ST12–14 green-channel volume viewers with the ST11 renderer."""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import tifffile

from build_st11_488_volume import DEFAULT_WINDOW, dataset, write_html


ROOT = Path(__file__).resolve().parent
VAE_DATA = ROOT.parent / "sea_urchin_nuclear_vae" / "data"
RAW_DIR = ROOT.parent / "source_materials" / "st12_st14_original_tiff"
OUT = ROOT / "results" / "st12_st14_488_volume"
DESKTOP = Path.home() / "Desktop" / "Urchin_HTML"
STEMS = {n: f"st-{n}_fixed-salty-PFA_full-stack_488" for n in (12, 13, 14)}


def source_check(path, stack_id):
    manifest = json.loads((VAE_DATA / "source_manifest.json").read_text())
    expected_stem = f"st-{stack_id}_fixed-salty-PFA_full-stack_488"
    expected = next(row for row in manifest["files"] if Path(row["path"]).stem == expected_stem)
    with path.open("rb") as source:
        fingerprint = hashlib.sha256(source.read(1024**2))
        source.seek(-1024**2, 2)
        fingerprint.update(source.read(1024**2))
    if path.stat().st_size != expected["bytes"] or fingerprint.hexdigest() != expected["sha256_first_and_last_1MiB_only"]:
        raise ValueError(f"{path.name} does not match the known complete TIFF")
    return fingerprint.hexdigest()


def render(raw, xy_bin, z_bin, source_shape, source, stack_id, preview, fingerprint):
    raw_z, raw_y, raw_x = raw.shape
    reduction = 1 if preview else xy_bin
    shape = (raw_z, -(-raw_y // reduction), -(-raw_x // reduction))
    physical_spacing = np.asarray(
        json.loads((VAE_DATA / "spatial_calibration.json").read_text())["source_voxel_zyx_um"]
    )
    scores = np.zeros(raw_z, np.int64)
    counts = np.zeros(256, np.int64)
    payload_hash = hashlib.sha256()
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "Preview" if preview else "Raw_TIFF"
    file_name = f"ST{stack_id}_488_{suffix}_3D.html"
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        packed = Path(work) / "whole.gz"
        with packed.open("wb") as handle, gzip.GzipFile(
            filename="", fileobj=handle, mode="wb", compresslevel=2, mtime=0
        ) as stream:
            for z in range(0, raw_z, 12):
                layer = raw[z:z + 12]
                if reduction == 1:
                    block = np.rint(layer).astype(np.uint8)
                else:
                    # Replicate edge pixels within the final partial XY bin.
                    padded = np.pad(layer, ((0, 0), (0, -raw_y % reduction), (0, -raw_x % reduction)), mode="edge")
                    sums = padded.reshape(len(layer), shape[1], reduction, shape[2], reduction)
                    sums = sums.sum(axis=(2, 4), dtype=np.uint16)
                    block = np.rint(sums / reduction**2).astype(np.uint8)
                end = z + len(block)
                stream.write(memoryview(block))
                payload_hash.update(memoryview(block))
                scores[z:end] = np.count_nonzero(block >= 45, axis=(1, 2))
                counts += np.bincount(block.ravel(), minlength=256)
                if not z or end == raw_z or z % 96 == 0:
                    print(f"ST{stack_id}: {end}/{raw_z} {'Z groups' if preview else 'source planes'}", flush=True)

        whole = dataset("whole", "Whole 488 volume", shape, (0, 0, 0),
                        physical_spacing * [z_bin, xy_bin, xy_bin], int(scores.argmax()) + 1, xy_bin)
        if preview:
            whole["display_window"] = (int(np.searchsorted(counts.cumsum(), counts.sum() * .55)), 110)
        metadata = dict(
            title=f"ST{stack_id} · 488 {'preview (binned)' if preview else 'Z-stack'}",
            slice_label="Z group" if preview else "ImageJ Z",
            source=str(source), source_shape_zyx=list(source_shape),
            source_voxel_zyx_um=physical_spacing.tolist(),
            display_shape_zyx=list(shape), display_bin_zyx=[z_bin, xy_bin, xy_bin],
            display_window=DEFAULT_WINDOW, volumes=[whole],
            full_source_z_range=True, all_native_z_planes=not preview,
            source_first_and_last_1mib_sha256=fingerprint,
            embedded_volume_sha256=payload_hash.hexdigest(),
        )
        target = OUT / file_name
        temporary_html = Path(work) / file_name
        write_html(metadata, {"whole": packed}, temporary_html)
        html = temporary_html.read_bytes()
        encoded = re.search(rb'<script id="data-whole" type="application/octet-stream">([^<]+)</script>', html)[1]
        decoded = gzip.decompress(base64.b64decode(encoded, validate=True))
        if len(decoded) != int(np.prod(shape)) or hashlib.sha256(decoded).hexdigest() != payload_hash.hexdigest():
            raise RuntimeError("Embedded volume failed round-trip verification")
        temporary_html.replace(target)
    target.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    DESKTOP.mkdir(parents=True, exist_ok=True)
    desktop_file = DESKTOP / file_name
    desktop_temp = desktop_file.with_suffix(".tmp")
    shutil.copyfile(target, desktop_temp)
    if hashlib.sha256(desktop_temp.read_bytes()).digest() != hashlib.sha256(html).digest():
        raise RuntimeError("Desktop copy failed verification")
    desktop_temp.replace(desktop_file)
    print(f"{stack_id}: {list(source_shape)} → {list(shape)} | {target} | {desktop_file}", flush=True)


def main(stack_id, preview):
    if preview:
        source = VAE_DATA / "context_volumes" / f"st-{stack_id}.npz"
        with np.load(source, allow_pickle=False) as data:
            xy_bin, z_bin = int(data["xybin"]), int(data["zbin"])
            source_shape = [int(n) for n in data["sourceShapeZYX"]]
            if sum(data["sourceZcounts"]) != source_shape[0]:
                raise ValueError(f"{source.name} omits source planes")
            render(data["channel488"], xy_bin, z_bin, source_shape, source, stack_id, True, None)
        return

    source = RAW_DIR / (STEMS[stack_id] + ".tif")
    fingerprint = source_check(source, stack_id)
    raw = tifffile.memmap(source, mode="r")
    if raw.ndim != 3 or raw.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit ZYX stack, found {raw.shape} {raw.dtype}")
    render(raw, 4, 1, raw.shape, source, stack_id, False, fingerprint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stacks", nargs="+", type=int, choices=sorted(STEMS))
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    for stack_id in args.stacks:
        main(stack_id, args.preview)
