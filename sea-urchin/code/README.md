# Sea urchin surface code

The [HTML viewers](../viewers) are self-contained. The Python scripts are the original surface reconstruction, fluorescence projection, and viewer build code. The [provenance reports](../provenance) record the input stacks and parameters for each sample.

- `build_urchin_488_surface.py 11 12 13 14` builds the final 488 viewers on the acquisition workstation. ST11 uses the detailed Screened Poisson mesh and the local ridge MIP. ST12–14 use fluorescence-derived surface shells.
- `build_st11_surface_mip.py` and `adaptive_st11_membrane_mip.py` create and refine the ST11 projection. `build_st11_488_volume.py` builds the original volume preview. The corresponding HTML templates and JS runtimes are alongside these scripts.
- `flatten_urchin_selected_soi.py`, `build_urchin_soi_voronoi.py`, and `build_urchin_selected_soi_viewer.py` produce the selected SOI chart and its Voronoi overlay. Recomputing the SOI chart requires the Python packages `libigl` and `shapely`.

## Rebuild the ST11 surface mesh

Install the packages in `requirements-poisson.txt` and obtain [PoissonRecon 18.76](https://github.com/mkazhdan/PoissonRecon). Run from this directory and supply the path to the executable.

```text
python rebuild_detail_surface.py ../point_cloud/st11_405_manually_curated_centroids.csv st11_poisson_rebuilt.ply --solver PATH_TO_POISSON_RECON
```

## Rebuild the fluorescence results

Install the packages in `requirements-surface.txt` and supply the original sea urchin acquisition TIFFs under `../source_materials/`. ST11 republishing also reads the acquisition path in `results/st11_405_full_3d/surface_poisson_trial/surface_fluorescence/membrane_local_focus/projection_local_focus.json`. Update that path when moving the inputs to a different workstation. Saved intermediates and calibration files are included for the ST11 viewer build. The HTML and exported meshes can be used directly from this repository.
