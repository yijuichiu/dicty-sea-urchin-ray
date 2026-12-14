# Dicty and sea urchin imaging — Ray

## Dictyostelium

Dataset 26110, acquisition frames 11–30, channels Ch2 and Ch3. The original package includes the 16-bit TIFFs with Fiji overlays, segmentation-label TIFFs, calibrated point clouds, btrack trajectories, and source code.

- [Point cloud HTML](dicty/package/pointcloud_11_30/26110_pointcloud_11_30.html)
- [Trajectory HTML](dicty/package/btrack_11_30/26110_btrack_11_30.html)
- [Original package README](dicty/package/README.md)
- [Archive size and SHA-256 checksums](dicty/release-archive.json)

Download all archive parts from the [Dicty dataset release](https://github.com/yijuichiu/dicty-sea-urchin-ray/releases/tag/dicty-26110). The GitHub CLI can download the whole set at once.

```text
gh release download dicty-26110 --repo yijuichiu/dicty-sea-urchin-ray --pattern "*.zip.part*" --dir dicty-downloads
```

Run the restore script from the repository root to join the files and verify the original ZIP.

```text
python dicty/restore_archive.py dicty-downloads
```

## Sea urchin surfaces

Download the HTML files and open them locally in a WebGL-capable browser.

| Stack | Viewer |
| --- | --- |
| ST11 | [Original 488 volume + Surface MIP](sea-urchin/viewers/ST11_488_Surface_MIP.html) |
| ST12 | [488 Surface MIP](sea-urchin/viewers/ST12_488_Surface_MIP.html) |
| ST13 | [488 Surface MIP](sea-urchin/viewers/ST13_488_Surface_MIP.html) |
| ST14 | [488 Surface MIP](sea-urchin/viewers/ST14_488_Surface_MIP.html) |

Click the ST11 Surface MIP to locate the center of its sampling window in the original stack. The 3D overview averages 4×4 blocks in XY and retains all 425 Z planes. The surface projection samples the native TIFF.

- [ST11 surface mesh viewer](sea-urchin/viewers/Surface_3D.html)
- [ST11 saved SOI selector](sea-urchin/viewers/Surface_SOI_Selector.html)
- [ST11 flattened SOI and Voronoi](sea-urchin/viewers/SOI_001_Flattened.html)
- [Meshes](sea-urchin/meshes), [provenance](sea-urchin/provenance), and [source and rebuild notes](sea-urchin/code/README.md)

## Meeting files

- [Raup shell coiling HTML](meeting/raup-shell-coiling.html)
- [Sea urchin surface presentation](meeting/urchine_surface.pptx)
