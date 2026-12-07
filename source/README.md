# Solver source snapshots

The source here documents the implementation used by the paper. `SNAPSHOT_PROVENANCE.json` records the SHA-256 and archive origin of each supplied file. Numerical modules retain their archived contents. A few launcher and configuration files replace the original server account path with a data-generation-relative path, and their inventory entries record the change and both digests.

| Path or stage | Contents |
| --- | --- |
| `JefiPIC-charge_conservation/` | Lorentz-force gathering, relativistic particle advance and legacy retarded-field support. The four core modules match the pinned benchmark files byte for byte. The archived Apache 2.0 license applies to this subtree. |
| `v032_tools/`, `v035_tools/` | First-order CIC charge deposition, conservative native face currents, source history and continuity auditing. The V6.1 name in the low-level history adapter refers to the legacy query convention. The final method uses the natural half-step query modules listed next. |
| `stages/P55DS_*/`, `stages/P55DZ_*/`, `stages/P55EA_*/` | Natural source clocks, uniform G4 segmented quadrature over all three current-face components, and the prescribed-cloud PEC integration path. |
| `stages/P55FL_*/`, `v023_authored_support/`, `stages/P55DG_*/`, `stages/P55DI_*/` | Single-layer closed Yee electric-flux extraction, local Yee stepping and magnetic sampling, surface-to-shell mapping and compact scatter histories. |
| `stages/P55EG_*/` through `stages/P55EK_*/` | Relative geometry templates, stable cut points, quadrature cache and the online wall/CIC query selections. P55EK is the archived optimized cuboid PEC arm. |
| `stages/P55FE_*/`, `stages/P55FF_*/`, `stages/P55ET_*/` | Archived thin-plate FREE/PEC workers and associated reference configuration. |
| `stages/P55ES_*/`, `stages/P55EV_*/`, `stages/P55FK_*/` | Distance scan, paired D625 timing, and the finite-distance vacuum projection comparator. |

The archived GPU environment used Python 3 with NumPy 1.26.4, CuPy 13.6.0 and Numba 0.60.0 for the timed cuboid comparison, and an H100 with NVIDIA driver 550.135. The exact WarpX benchmark used WarpX 26.11 with AMReX 26.11, CUDA, embedded boundaries, and double-precision fields and particles. Build WarpX and AMReX from their respective upstream sources for independent runs. The checked-in CPU projection functions require NumPy.

## Layout and execution scope

- Archived imports use the folder names below `stages/` as sibling packages inside `V036_farfield_distance_observation_scaling_V2/P54_V9_REVIEW_20261021/`. Their source snapshots are available here for inspection. Some driver imports share names such as `kit` and `case`, so use the import order from the corresponding archived driver when reconstructing an environment.
- The published package includes the source and compact inputs listed in its inventory. An exact end-to-end GPU rerun additionally requires the original pinned native local-FDTD runtime, drivers outside this curated set, original validation manifests, and the applicable parent histories or seals. The individual case descriptions list the missing parents. Supply those materials separately under the original relative directory structure before using the historical orchestration. Where supported by a relocated module, `JEFIPIC_DATA_GENERATION` identifies the root of that tree.
- The original server manifests and benchmark stage seals pin byte content and runtime inputs. The curated inventory documents this publication snapshot and does not stand in for those historical validation manifests.
- `stages/P55FK_D625_HUYGENS_20261206/projection.py` is the standalone numerical projector. The public `project` function takes regular-time six-component E/B face traces in SI units, midpoint coordinates, outward unit normals, panel areas, one exterior receiver and reception times. `surface_geometry` constructs the panels. This function can be used directly with supplied histories. The paper's full 527-frame six-face recordings are external to this package.

See [the case inventory](../cases/README.md) for benchmark inputs and [the snapshot inventory](SNAPSHOT_PROVENANCE.json) for file hashes.
