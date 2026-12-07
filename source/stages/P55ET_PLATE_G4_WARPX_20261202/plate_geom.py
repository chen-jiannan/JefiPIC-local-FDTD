"""The three PEC-exterior near probes added to the original P55DK far probe."""

from math import prod

import numpy as np


PLATE_NEAR_M = ((.002, -.003, .004583333333333333),
                (.014, .003, .008),
                (.003, .004, -.006))
FACE_OFFSETS = (0, 441, 882, 1323, 1764, 4165, 6566)
SHELL_SITES = 6146


def check_geometry(cfg, near):
    """Require independent vacuum probe plans with no coincident current patch."""
    probes = np.concatenate((np.asarray(cfg['probes_m'], dtype=float),
                             np.asarray(near, dtype=float)))
    if (probes.shape != (4, 3) or not np.isfinite(probes).all()
            or not np.array_equal(probes[1:], PLATE_NEAR_M)):
        raise ValueError('Expected the original P55DK far probe and three registered near probes')
    box = np.asarray(cfg['box_m'])
    domain = np.asarray(cfg['domain_m'])
    grid = np.asarray(cfg['warpx_grids'][0])
    dx = (domain[1]-domain[0])/grid
    if not np.all(np.minimum(probes-domain[0], domain[1]-probes) > 8*dx):
        raise ValueError('A plate probe lacks the original eight-cell WarpX boundary guard')
    scale = cfg['length_scale_m']
    native_left = scale*np.asarray(cfg['jefi_source_left_norm'])
    native_right = native_left + scale*cfg['jefi_source_h_norm']*np.asarray(cfg['jefi_source_shape'])
    native_dist = np.linalg.norm(np.maximum(np.maximum(native_left-probes, probes-native_right),0.),axis=1)
    wall_dist = np.linalg.norm(np.maximum(np.maximum(box[0]-probes, probes-box[1]),0.),axis=1)
    normalized_dt = cfg['dt_norm']
    if not (np.all(native_dist > scale*normalized_dt/cfg['timefactor'])
            and np.all(wall_dist > 2*scale*normalized_dt)
            and np.all(wall_dist > 2*max(dx))):
        raise ValueError('Probe lies on native support, a PEC interpolation stencil, or a provisional TF4 shell')
    shape = np.rint((box[1]-box[0]) / (scale*cfg['local_h_norm']/2)).astype(np.int64) + 1
    if tuple(shape) != (49, 49, 9) or prod(shape)-prod(shape-2) != SHELL_SITES:
        raise ValueError('Unexpected registered P55DK plate shape')
    return probes, dict(probe_minimum_native_clearance_m=native_dist, probe_minimum_PEC_clearance_m=wall_dist,
                        surface_shape=shape, face_offsets=FACE_OFFSETS, compact_shell_cells=SHELL_SITES)
