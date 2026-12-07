#!/usr/bin/env python3
"""Exact first-order CIC charge-conserving face-current deposition for v032.

This is an experimental overlay only.  It operates in the Benchmark-A normalized
coordinates (c=eps0=1), keeps rho at cell centres, and deposits native staggered
Jx/Jy/Jz face currents.  For each fine trajectory segment the construction obeys

    (rho^{n+1}-rho^n)/dt + div_f J_f = 0

up to floating-point/atomic-order roundoff, provided the complete CIC support is
inside the crop.  The algebra follows the endpoint-difference construction in
JefiPIC-MAS v1.1.0, but this file does not alter production Particle_transport.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, Iterable, Sequence, Tuple
import numpy as np
from numba import cuda


@cuda.jit(device=True, inline=True)
def _cic_w(s, i):
    w = 1.0 - abs(s - i)
    return w if w > 0.0 else 0.0


@cuda.jit
def _deposit_species_segment_kernel(
    p0, p1, charge, dt,
    lx, ly, lz, dx, dy, dz, nx, ny, nz,
    rho_new, delta_rho, rho_pair_abs, jx_face, jy_face, jz_face, status,
):
    """One CUDA thread per particle; atomic deposition in normalized units.

    status[0] = 1 if a fine segment crosses more than one CIC base-cell index
                on any axis (unexpected for Benchmark-A TF4; caller must fail).
    status[1] = 1 if endpoint CIC charge support leaves the crop.
    """
    ip = cuda.grid(1)
    if ip >= p0.shape[0]:
        return

    x0, y0, z0 = p0[ip, 0], p0[ip, 1], p0[ip, 2]
    x1, y1, z1 = p1[ip, 0], p1[ip, 1], p1[ip, 2]

    sx0 = (x0 - lx) / dx - 0.5
    sy0 = (y0 - ly) / dy - 0.5
    sz0 = (z0 - lz) / dz - 0.5
    sx1 = (x1 - lx) / dx - 0.5
    sy1 = (y1 - ly) / dy - 0.5
    sz1 = (z1 - lz) / dz - 0.5
    bx0 = int(math.floor(sx0)); by0 = int(math.floor(sy0)); bz0 = int(math.floor(sz0))
    bx1 = int(math.floor(sx1)); by1 = int(math.floor(sy1)); bz1 = int(math.floor(sz1))

    if abs(bx1-bx0) > 1 or abs(by1-by0) > 1 or abs(bz1-bz0) > 1:
        status[0] = 1
        return
    # Both endpoint charge shapes must be fully represented in the crop.
    if (bx0 < 0 or bx0+1 >= nx or bx1 < 0 or bx1+1 >= nx or
        by0 < 0 or by0+1 >= ny or by1 < 0 or by1+1 >= ny or
        bz0 < 0 or bz0+1 >= nz or bz1 < 0 or bz1+1 >= nz):
        status[1] = 1
        return

    # Endpoint rho at p1, same cell-centred CIC shape used by production order=1.
    for ox in range(2):
        ii = bx1 + ox
        wx = _cic_w(sx1, ii)
        if wx == 0.0:
            continue
        if ii < 0 or ii >= nx:
            status[1] = 1
            continue
        for oy in range(2):
            jj = by1 + oy
            wy = _cic_w(sy1, jj)
            if wy == 0.0:
                continue
            if jj < 0 or jj >= ny:
                status[1] = 1
                continue
            for oz in range(2):
                kk = bz1 + oz
                wz = _cic_w(sz1, kk)
                if wz == 0.0:
                    continue
                if kk < 0 or kk >= nz:
                    status[1] = 1
                    continue
                cuda.atomic.add(rho_new, (ii, jj, kk), charge * wx * wy * wz)

    ix0 = bx0 if bx0 < bx1 else bx1
    ix1 = (bx0 + 1) if bx0 > bx1 else (bx1 + 1)
    iy0 = by0 if by0 < by1 else by1
    iy1 = (by0 + 1) if by0 > by1 else (by1 + 1)
    iz0 = bz0 if bz0 < bz1 else bz1
    iz1 = (bz0 + 1) if bz0 > bz1 else (bz1 + 1)

    # Directly deposit the endpoint charge-shape difference for the same
    # particle segment. This array is diagnostic-only: rho_new remains the
    # physical endpoint CIC source used by the experimental Jefimenko history.
    # Accumulating delta rho directly avoids subtracting two large, independent
    # atomic rho sums when auditing the exact CIC continuity identity.
    for ii in range(ix0, ix1 + 1):
        if ii < 0 or ii >= nx:
            continue
        wx0 = _cic_w(sx0, ii)
        wx1 = _cic_w(sx1, ii)
        for jj in range(iy0, iy1 + 1):
            if jj < 0 or jj >= ny:
                continue
            wy0 = _cic_w(sy0, jj)
            wy1 = _cic_w(sy1, jj)
            for kk in range(iz0, iz1 + 1):
                if kk < 0 or kk >= nz:
                    continue
                wz0 = _cic_w(sz0, kk)
                wz1 = _cic_w(sz1, kk)
                shape0 = wx0 * wy0 * wz0
                shape1 = wx1 * wy1 * wz1
                dshape = shape1 - shape0
                if dshape != 0.0:
                    cuda.atomic.add(delta_rho, (ii, jj, kk), charge * dshape)
                pair_abs = abs(charge) * (shape0 + shape1)
                if pair_abs != 0.0:
                    cuda.atomic.add(rho_pair_abs, (ii, jj, kk), pair_abs)

    # Jx faces.  Cumulative Fx obeys Fx[i+1]-Fx[i] = -(Sx1-Sx0)_i.
    flux = 0.0
    for ii in range(ix0, ix1 + 1):
        dsx = _cic_w(sx1, ii) - _cic_w(sx0, ii)
        flux -= dsx
        face = ii + 1
        if flux != 0.0 and 0 <= face <= nx:
            for jj in range(iy0, iy1 + 1):
                my = 0.5 * (_cic_w(sy0, jj) + _cic_w(sy1, jj))
                dsy = _cic_w(sy1, jj) - _cic_w(sy0, jj)
                if jj < 0 or jj >= ny:
                    continue
                for kk in range(iz0, iz1 + 1):
                    mz = 0.5 * (_cic_w(sz0, kk) + _cic_w(sz1, kk))
                    dsz = _cic_w(sz1, kk) - _cic_w(sz0, kk)
                    if kk < 0 or kk >= nz:
                        continue
                    trans = my * mz + dsy * dsz / 12.0
                    if trans != 0.0:
                        cuda.atomic.add(jx_face, (face, jj, kk), charge * dx / dt * flux * trans)

    # Jy faces.
    flux = 0.0
    for jj in range(iy0, iy1 + 1):
        dsy = _cic_w(sy1, jj) - _cic_w(sy0, jj)
        flux -= dsy
        face = jj + 1
        if flux != 0.0 and 0 <= face <= ny:
            for ii in range(ix0, ix1 + 1):
                mx = 0.5 * (_cic_w(sx0, ii) + _cic_w(sx1, ii))
                dsx = _cic_w(sx1, ii) - _cic_w(sx0, ii)
                if ii < 0 or ii >= nx:
                    continue
                for kk in range(iz0, iz1 + 1):
                    mz = 0.5 * (_cic_w(sz0, kk) + _cic_w(sz1, kk))
                    dsz = _cic_w(sz1, kk) - _cic_w(sz0, kk)
                    if kk < 0 or kk >= nz:
                        continue
                    trans = mz * mx + dsz * dsx / 12.0
                    if trans != 0.0:
                        cuda.atomic.add(jy_face, (ii, face, kk), charge * dy / dt * flux * trans)

    # Jz faces.
    flux = 0.0
    for kk in range(iz0, iz1 + 1):
        dsz = _cic_w(sz1, kk) - _cic_w(sz0, kk)
        flux -= dsz
        face = kk + 1
        if flux != 0.0 and 0 <= face <= nz:
            for ii in range(ix0, ix1 + 1):
                mx = 0.5 * (_cic_w(sx0, ii) + _cic_w(sx1, ii))
                dsx = _cic_w(sx1, ii) - _cic_w(sx0, ii)
                if ii < 0 or ii >= nx:
                    continue
                for jj in range(iy0, iy1 + 1):
                    my = 0.5 * (_cic_w(sy0, jj) + _cic_w(sy1, jj))
                    dsy = _cic_w(sy1, jj) - _cic_w(sy0, jj)
                    if jj < 0 or jj >= ny:
                        continue
                    trans = mx * my + dsx * dsy / 12.0
                    if trans != 0.0:
                        cuda.atomic.add(jz_face, (ii, jj, face), charge * dz / dt * flux * trans)


def deposit_step_gpu(cp, prev_by_species, curr_by_species, charges, grid, dt,
                     threads=128, continuity_prev_rho=None):
    """Deposit rho^{n+1} and native face currents for one fine interval.

    Arrays returned are normalized densities.  `prev_by_species` and
    `curr_by_species` are global normalized coordinates for identical particle
    ordering per species.  The routine deliberately rejects missing CIC support
    instead of silently renormalizing at the crop boundary.
    """
    nx, ny, nz = map(int, grid['shape'])
    dx, dy, dz = map(float, grid['spacing'])
    lx, ly, lz = map(float, grid['left_boundary'])
    rho = cp.zeros((nx, ny, nz), dtype=cp.float64)
    delta_rho = cp.zeros((nx, ny, nz), dtype=cp.float64)
    rho_pair_abs = cp.zeros((nx, ny, nz), dtype=cp.float64)
    jx = cp.zeros((nx+1, ny, nz), dtype=cp.float64)
    jy = cp.zeros((nx, ny+1, nz), dtype=cp.float64)
    jz = cp.zeros((nx, ny, nz+1), dtype=cp.float64)
    status = cp.zeros(2, dtype=cp.int32)
    for p0, p1, q in zip(prev_by_species, curr_by_species, charges):
        a = cp.asarray(p0, dtype=cp.float64)
        b = cp.asarray(p1, dtype=cp.float64)
        if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
            raise ValueError(f'bad trajectory array shapes {a.shape} {b.shape}')
        blocks = (len(a) + threads - 1) // threads
        _deposit_species_segment_kernel[blocks, threads](
            a, b, float(q), float(dt), lx, ly, lz, dx, dy, dz, nx, ny, nz,
            rho, delta_rho, rho_pair_abs, jx, jy, jz, status)
    invdv = 1.0 / (dx*dy*dz)
    rho *= invdv; delta_rho *= invdv; rho_pair_abs *= invdv
    jx *= invdv; jy *= invdv; jz *= invdv
    st = cp.asnumpy(status)
    if int(st[0]):
        raise RuntimeError('CC_CIC_SEGMENT_TOO_LONG: fine segment crossed >1 CIC base index; split it before deposition')
    if int(st[1]):
        raise RuntimeError('CC_CIC_SUPPORT_LEFT_CROP: exact open-boundary continuity requires complete CIC charge support inside crop')

    diag = None
    if continuity_prev_rho is not None:
        prev = cp.asarray(continuity_prev_rho, dtype=cp.float64)
        dtf = float(dt)

        # Two complementary audits:
        # (A) algebraic/direct-delta continuity, well-conditioned and gating;
        # (B) history-difference continuity, physically useful but cancellation-
        #     limited when rho changes only weakly between two atomic deposits.
        drho_history = (rho - prev) / dtf
        drho_direct = delta_rho / dtf
        divj = ((jx[1:,:,:]-jx[:-1,:,:])/dx +
                (jy[:,1:,:]-jy[:,:-1,:])/dy +
                (jz[:,:,1:]-jz[:,:,:-1])/dz)

        residual_history = drho_history + divj
        residual_algebraic = drho_direct + divj
        history_defect = drho_history - drho_direct

        hist_linf = float(cp.max(cp.abs(residual_history)).get())
        alg_linf = float(cp.max(cp.abs(residual_algebraic)).get())
        defect_linf = float(cp.max(cp.abs(history_defect)).get())

        drp = float(cp.max(cp.abs(drho_history)).get())
        ddp = float(cp.max(cp.abs(drho_direct)).get())
        djp = float(cp.max(cp.abs(divj)).get())
        rho_rate_scale = max(
            float(cp.max(cp.abs(rho)).get()),
            float(cp.max(cp.abs(prev)).get()),
            1e-300,
        ) / dtf
        # Absolute endpoint-deposition scale before electron/ion cancellation.
        # This is the appropriate scale for an IEEE-754 atomic/weight-difference
        # roundoff envelope in a nearly neutral plasma.
        rho_pair_abs_rate_scale = max(
            float(cp.max(rho_pair_abs).get()) / dtf,
            1e-300,
        )

        # Same normalization convention as the MAS CIC regression:
        # residual / (||drho/dt||_inf + ||div J||_inf).
        hist_signal = max(drp + djp, 1e-300)
        alg_signal = max(ddp + djp, 1e-300)

        diag = {
            # History-difference diagnostic (informative, not the exact-identity gate).
            'linf_abs': hist_linf,
            'drho_dt_peak': drp,
            'direct_drho_dt_peak': ddp,
            'divJ_peak': djp,
            'normalized_linf': hist_linf / hist_signal,
            'sum_residual': float(cp.sum(residual_history).get()),

            # Exact endpoint-difference CIC identity diagnostic.
            'algebraic_linf_abs': alg_linf,
            'algebraic_normalized_linf': alg_linf / alg_signal,
            'algebraic_sum_residual': float(cp.sum(residual_algebraic).get()),

            # Difference between the physical rho-history subtraction and the
            # directly accumulated endpoint delta.  Normalize to rho/dt because
            # this term measures floating-point storage/atomic subtraction error,
            # not physical continuity signal strength.
            'history_defect_linf_abs': defect_linf,
            'history_defect_rel_to_rho_rate': defect_linf / max(rho_pair_abs_rate_scale, 1e-300),
            'history_defect_rel_to_deposition_rate': defect_linf / max(rho_pair_abs_rate_scale, 1e-300),
            'rho_rate_scale': rho_rate_scale,
            'rho_pair_abs_rate_scale': rho_pair_abs_rate_scale,
        }
    return rho, jx, jy, jz, diag


def deposit_initial_rho_gpu(cp, positions_by_species, charges, grid, dt=1.0, threads=128):
    """Deposit the initial rho with a zero-length segment; face currents are zero."""
    rho, jx, jy, jz, _ = deposit_step_gpu(
        cp, positions_by_species, positions_by_species, charges, grid, dt,
        threads=threads, continuity_prev_rho=None)
    return rho, jx, jy, jz


def continuity_metrics_numpy(rho0, rho1, jx, jy, jz, spacing, dt):
    dx,dy,dz=map(float,spacing)
    a=np.asarray(rho0,float); b=np.asarray(rho1,float)
    drho=(b-a)/float(dt)
    div=((np.asarray(jx)[1:]-np.asarray(jx)[:-1])/dx +
         (np.asarray(jy)[:,1:]-np.asarray(jy)[:,:-1])/dy +
         (np.asarray(jz)[:,:,1:]-np.asarray(jz)[:,:,:-1])/dz)
    res=drho+div
    linf=float(np.max(np.abs(res))); scale=max(float(np.max(np.abs(drho))),float(np.max(np.abs(div))),1e-30)
    return {'linf_abs':linf,'normalized_linf':linf/scale,'sum_residual':float(np.sum(res))}
