# Offline verification of archived waveforms

Run from the repository root with Python 3.9 or later. The verifier uses the Python standard library and runs on a CPU.

```sh
python3 verification/verify_waveforms.py
python3 verification/verify_waveforms.py --json
```

Each compressed CSV contains aligned numerical and reference waveforms on the registered time and probe layout. The script checks each data file against its SHA-256 in [the manifest](data/manifest.json), checks the layout, and recomputes the listed waveform metrics. It exits with code 1 on a verification failure. JSON output reports ratios. The human-readable output reports percentages.

## Comparisons

| Data | Samples | Numerical and reference waveforms |
| --- | ---: | --- |
| Prescribed-cloud direct field | 288 × 76 | Uniform G4 direct field and the Liénard–Wiechert sum over the original prescribed-trajectory free-space benchmark |
| Prescribed-cloud direct-field overlap | 91 × 27 | Same direct-field comparison over the subset of probes and samples used in the prescribed-cloud scattering experiment |
| Oblique plane-wave reflection | 92 × 9 | Scattered fields from the final single-layer closed Yee flux rule and the analytical plane-PEC reflection |
| Cuboid, 72 mm PEC total field | 164 × 1 | Final coupled JefiPIC–local-FDTD and the archived WarpX PEC total-field traces on the reported late reception window |
| Both geometries, 72 mm axial receiver fields | 164 each | PEC-minus-FREE axial electric increments for each geometry and final thin-plate PEC total axial electric field |
| Both geometries, axial particle feedback | 731 cuboid, 687 plate | PEC-minus-FREE species-summed axial momentum on the common post-feedback windows |
| Cuboid, 625 mm total field | 164 × 1 | Archived JefiPIC–local-FDTD and direct full-domain WarpX total fields for the paired 625 mm cuboid calculation |
| Cuboid, 625 mm vacuum-surface projection | 164 × 1 | Direct expanded-domain WarpX fields and projections at two surface panel spacings from that run, plus the compact-domain WarpX projection at the coarser spacing and the retained JefiPIC fields |

For each field quantity the script divides the Euclidean norm of the sample-by-sample difference by the norm of its reference over the same samples. Electric and magnetic vector metrics include all three components in their respective norms. A component metric uses its own reference component. The 625 mm comparisons use the electric vector and its axial component. The compact-to-expanded projection comparison uses separate runs and a common panel spacing. The two spacings in the expanded-domain record assess sensitivity to spatial sampling at a fixed time step.

## Data provenance and scope

The tables are numeric exports from the authors' aligned benchmark arrays and manuscript plot records. The manifest records source filenames, archive members where applicable, source-file hashes, field names and units. Each spatial table orders samples by time and then probe, with vector columns in the order `Ex,Ey,Ez,Bx,By,Bz`. The 72 mm cuboid total-field data were aligned by linear interpolation to the registered receiver times and were checked against the plotted axial traces. The closed-loop comparisons use the (20^3) cuboid and (60^3) thin-plate JefiPIC source grids. The axial momentum traces measure one component of the species-summed momentum. The manuscript's vector momentum metrics combine all three components.

[The prescribed-cloud aligned scattering table](data/b2_aligned_scatter_errors.csv) records pointwise and group errors from the final manuscript figure. Each of the three observer planes contains nine probes and uses a 91-sample window with a fixed propagation offset. The verifier checks this table's hash and layout. Its entries are precomputed diagnostics.

Verification covers data integrity and metric reproduction on the stored waveforms. The full simulations, particle trajectories, surface histories and performance telemetry belong to the original benchmark runs.
