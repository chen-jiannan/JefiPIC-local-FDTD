"""Install the verified P55DG Fix2 scalar fusion in the P55DE loop."""

from time import perf_counter

from sigma_gate_bench import ScalarFusedSurface
from sigma_gate_kernel import FusedFluxGate


class OnlineSigma:
    def __init__(self):
        self.extractor = None
        self.compile_wall_s = None

    def build_surface(self, cp, case, geometry):
        if self.extractor is not None:
            raise RuntimeError('Expected one D072 surface extractor')
        started = perf_counter()
        gate = FusedFluxGate(cp)
        gate.kernel.compile()
        self.compile_wall_s = perf_counter() - started
        self.extractor = ScalarFusedSurface(cp, case, geometry, gate=gate)
        print('P55DH_SIGMA_GATE_KERNEL_READY', flush=True)
        return self.extractor

    def finish(self, expected_frames, local_audit):
        if self.extractor is None or self.compile_wall_s is None:
            raise RuntimeError('Online sigma fusion was never initialized')
        audit = self.extractor.flux_audit()
        if audit['frames_checked'] != expected_frames or any(local_audit[key] != value for key, value in audit.items()):
            raise RuntimeError('Incomplete or inconsistent online fused sigma audit')
        return dict(operator='P55DG_FIX2_SCALAR_FUSED_SURFACE',
                    kernel_compile_or_cache_load_wall_s=self.compile_wall_s,
                    fused_publications=audit['frames_checked'], fallback_publications=0,
                    audit=audit)
