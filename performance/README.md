# Single-receiver distance benchmark

[`distance_scan.csv`](distance_scan.csv) records the five distances plotted in the paper. The physical case is the cuboid with a fixed 20³ JefiPIC source grid, fixed local Yee mesh, and one passive receiver. Each electric waveform comparison uses 164 samples aligned to the same nominal emission interval.

- `standalone_paired_workers` identifies the independent comparison at 625 mm. Both complete workers were measured on one H100. JefiPIC took approximately 187.79 s and direct-grid WarpX took 203.91 s.
- `jefi_in_use_gib` is the monitored live CuPy and separately owned Numba allocation peak. `warpx_main_arena_in_use_gib` is the reported used peak in the AMReX main device arena. The column `warpx_initial_arena_gib_approx` records the initial reservation policy.
- `jefi_sampled_process_gib` and `warpx_sampled_process_gib` give the measured high-water samples attributed to the solver PIDs for the 625 mm pair. These samples include allocator reservations. The approximate polling intervals were 1 and 2 seconds, respectively.
- `warpx_unchanged_count_samples_of_164` records how many samples precede the first particle-count change. The timing and count qualifications apply separately.

The CSV is a metadata-minimized export of archived benchmark data. The source inventory in [`origins.json`](origins.json) records the source records and file hashes. The tabulated timing summarizes the executed benchmarks. The waveform check in [`verification/`](../verification/README.md) recomputes the error against the stored traces.
