#!/usr/bin/env python3
"""V036-only fixed-global-index diagnostic kernels.

These two bodies originate from frozen V6.1 production charge kernel and
frozen V032 native face-current kernel. Their ORIGINAL physical terms remain
unchanged. Only global_observation_index[compact_idx] is used to reconstruct
full original-grid observation coordinates; outputs are written compactly.

STRICTLY READ-ONLY candidate for a REAL history shadow A/B. Do not use for PIC
feedback unless new real closed-loop parity and conservation gates all pass.
"""
import math
from numba import cuda
# Exact original helper kernels (not approximations).
from EMsolver.cuda_functions import real_position, retarded_time_index, r_distance

# Same V032 device helpers; original source preserved.
@cuda.jit(device=True, inline=True)
def _real_position(i, d, left):
    return i*d + 0.5*d + left

@cuda.jit(device=True, inline=True)
def retarded_time_index_v61(t, dr, dt, length, c):
    tr = t - dr/c
    if tr < 0.0:
        return -1
    ti = int(math.floor(tr/dt) % length)
    if ti == length - 1:
        return 0
    return ti + 1

@cuda.jit
def masked_production_Jefimenko_kernel(rho_GPU_s, Jx_GPU_s, Jy_GPU_s, Jz_GPU_s, \
                     len_time_snapshots, i_time, dt, t, \
                     total_grid_o, total_grid_s, \
                     x_grid_size_o, y_grid_size_o, z_grid_size_o, \
                     x_grid_size_s, y_grid_size_s, z_grid_size_s, \
                     dx_o, dy_o, dz_o, \
                     dx_s, dy_s, dz_s, \
                     x_left_boundary_o, y_left_boundary_o, z_left_boundary_o, \
                     x_left_boundary_s, y_left_boundary_s, z_left_boundary_s, \
                     GEx, GEy, GEz, GBx, GBy, GBz, coeff_E, coeff_B, c, all_grids, is_electrostatic, observer_global_indices): 
    
    # the i-th spatial grid
    i_grid = cuda.grid(1)
    
    # loop through each spatial grid in the observation region
    if i_grid < all_grids:
        # convert 1D grid index into 3D
        # The one intentional change: use COMPACT output index and original
        # FULL-GRID observation linear index (never shift observation origin).
        compact_io = i_grid // total_grid_s
        i_s_global = i_grid - compact_io*total_grid_s
        global_io = observer_global_indices[compact_io]
        iz_o = global_io % z_grid_size_o
        iz_rest_o = global_io // z_grid_size_o
        iy_o = iz_rest_o % y_grid_size_o
        iy_rest_o = iz_rest_o // y_grid_size_o
        ix_o = iy_rest_o % x_grid_size_o
        ix_rest_o = i_s_global
        i_o = compact_io

        iz_s = ix_rest_o % z_grid_size_s
        iz_rest_s = ix_rest_o // z_grid_size_s
        iy_s = iz_rest_s % y_grid_size_s
        iy_rest_s = iz_rest_s // y_grid_size_s
        ix_s = iy_rest_s % x_grid_size_s
        i_s = iz_s + iy_s * z_grid_size_s + ix_s * z_grid_size_s * y_grid_size_s
        
        # express the position corresponding to the index
        x_o, y_o, z_o = real_position(ix_o, dx_o, x_left_boundary_o), \
                        real_position(iy_o, dy_o, y_left_boundary_o), \
                        real_position(iz_o, dz_o, z_left_boundary_o)

        # positions
        x_s, y_s, z_s = real_position(ix_s, dx_s, x_left_boundary_s), \
                        real_position(iy_s, dy_s, y_left_boundary_s), \
                        real_position(iz_s, dz_s, z_left_boundary_s)

        # dr = r - r' = r_o - r_s
        dr = r_distance(x_o, y_o, z_o, x_s, y_s, z_s)
                
        # exclude the divergence when dr=0 (this is the screening)
        if dr > 10**(-19):                            
            # find the retarded time for positions r_o
            # rtime_i gives the index of time in time_snapshots, it can be negative
            rtime_i = retarded_time_index(t, dr, dt, len_time_snapshots, c)
            
            if rtime_i < -0.5:
                # no update since signal has not arrived yet
                pass
            else:
                if is_electrostatic:
                    # 静电模型：只有静态电荷贡献，无电流项和时间导数项
                    rho_s = rho_GPU_s[rtime_i, i_s]
                    
                    # 静电场的库仑定律形式：E ∝ ρ * (r-r')/|r-r'|^3
                    cuda.atomic.add(GEx, i_o, ((x_o - x_s) / dr**3 * rho_s))
                    cuda.atomic.add(GEy, i_o, ((y_o - y_s) / dr**3 * rho_s))
                    cuda.atomic.add(GEz, i_o, ((z_o - z_s) / dr**3 * rho_s))
                    
                    # 静电模型中磁场为零，不需要更新GBx, GBy, GBz
                    
                else:
                    # 完整Jefimenko方程：包含所有项
                    # rtime_i_minus: index for retarded_time - dt
                    if rtime_i == 0:
                        rtime_i_minus = len_time_snapshots - 1
                    elif rtime_i > 0:
                        rtime_i_minus = rtime_i - 1

                    # partial_rho/partial_t, partial_Jx/partial_t, partial_Jy/partial_t, partial_Jz/partial_t
                    rho_s, rho_minus_s = rho_GPU_s[rtime_i, i_s], rho_GPU_s[rtime_i_minus, i_s]
                    Jx_s, Jx_minus_s = Jx_GPU_s[rtime_i, i_s], Jx_GPU_s[rtime_i_minus, i_s]
                    Jy_s, Jy_minus_s = Jy_GPU_s[rtime_i, i_s], Jy_GPU_s[rtime_i_minus, i_s]
                    Jz_s, Jz_minus_s = Jz_GPU_s[rtime_i, i_s], Jz_GPU_s[rtime_i_minus, i_s]
                    prho_pt_s = (rho_s - rho_minus_s) / dt
                    pJx_pt_s = (Jx_s - Jx_minus_s) / dt
                    pJy_pt_s = (Jy_s - Jy_minus_s) / dt
                    pJz_pt_s = (Jz_s - Jz_minus_s) / dt
                    
                    # 完整Jefimenko方程
                    cuda.atomic.add(GEx, i_o, ((x_o-x_s)/dr**3*rho_s + (x_o-x_s)/dr**2/c*prho_pt_s - 1/dr/c**2*pJx_pt_s))
                    cuda.atomic.add(GEy, i_o, ((y_o-y_s)/dr**3*rho_s + (y_o-y_s)/dr**2/c*prho_pt_s - 1/dr/c**2*pJy_pt_s))
                    cuda.atomic.add(GEz, i_o, ((z_o-z_s)/dr**3*rho_s + (z_o-z_s)/dr**2/c*prho_pt_s - 1/dr/c**2*pJz_pt_s))
                    cuda.atomic.add(GBx, i_o, ((((y_o-y_s)*Jz_s - (z_o-z_s)*Jy_s)/dr**3 + ((y_o-y_s)*pJz_pt_s - (z_o-z_s)*pJy_pt_s)/dr**2/c)))
                    cuda.atomic.add(GBy, i_o, ((((z_o-z_s)*Jx_s - (x_o-x_s)*Jz_s)/dr**3 + ((z_o-z_s)*pJx_pt_s - (x_o-x_s)*pJz_pt_s)/dr**2/c)))
                    cuda.atomic.add(GBz, i_o, ((((x_o-x_s)*Jy_s - (y_o-y_s)*Jx_s)/dr**3 + ((x_o-x_s)*pJy_pt_s - (y_o-y_s)*pJx_pt_s)/dr**2/c)))


@cuda.jit
def masked_staggered_current_atomic_v61(
    Jx_hist, Jy_hist, Jz_hist,
    length, dt, t,
    nx_s, ny_s, nz_s,
    total_o, nx_o, ny_o, nz_o,
    dx_o, dy_o, dz_o,
    dx_s, dy_s, dz_s,
    lx_o, ly_o, lz_o,
    lx_s, ly_s, lz_s,
    GEx, GEy, GEz, GBx, GBy, GBz,
    c, observer_global_indices,
):
    """Add only the current-dependent Jefimenko terms at true face locations.

    One thread owns one (observation, face-current sample) pair.  Accumulation
    strategy is deliberately simple and correctness-first; no Phase-B tiling or
    block reduction is attempted here.
    """
    pair = cuda.grid(1)
    total_jx = (nx_s + 1) * ny_s * nz_s
    total_jy = nx_s * (ny_s + 1) * nz_s
    total_jz = nx_s * ny_s * (nz_s + 1)
    total_f = total_jx + total_jy + total_jz
    total_pairs = total_o * total_f
    if pair >= total_pairs:
        return

    io = pair // total_f
    sf = pair - io*total_f
    # Original observation-grid flattening; output still indexed by compact io.
    global_io = observer_global_indices[io]
    ko = global_io % nz_o
    ro = global_io // nz_o
    jo = ro % ny_o
    io_x = ro // ny_o
    xo = _real_position(io_x, dx_o, lx_o)
    yo = _real_position(jo, dy_o, ly_o)
    zo = _real_position(ko, dz_o, lz_o)

    # Jx: (nx+1,ny,nz), x on face; y/z at cell centres.
    if sf < total_jx:
        s = sf
        k = s % nz_s; r = s // nz_s; j = r % ny_s; i = r // ny_s
        xs = lx_s + i*dx_s
        ys = ly_s + (j+0.5)*dy_s
        zs = lz_s + (k+0.5)*dz_s
        rx=xo-xs; ry=yo-ys; rz=zo-zs; r2=rx*rx+ry*ry+rz*rz
        if r2 <= 1.0e-38: return
        rr=math.sqrt(r2); idx=retarded_time_index_v61(t,rr,dt,length,c)
        if idx < 0: return
        im = length-1 if idx == 0 else idx-1
        J=Jx_hist[idx,s]; dJ=(J-Jx_hist[im,s])/dt
        cuda.atomic.add(GEx,io,-dJ/(rr*c*c))
        cuda.atomic.add(GBy,io, rz*J/(rr**3) + rz*dJ/(rr*rr*c))
        cuda.atomic.add(GBz,io,-ry*J/(rr**3) - ry*dJ/(rr*rr*c))
        return

    sf -= total_jx
    # Jy: (nx,ny+1,nz)
    if sf < total_jy:
        s=sf
        k=s%nz_s; r=s//nz_s; j=r%(ny_s+1); i=r//(ny_s+1)
        xs=lx_s+(i+0.5)*dx_s
        ys=ly_s+j*dy_s
        zs=lz_s+(k+0.5)*dz_s
        rx=xo-xs; ry=yo-ys; rz=zo-zs; r2=rx*rx+ry*ry+rz*rz
        if r2 <= 1.0e-38: return
        rr=math.sqrt(r2); idx=retarded_time_index_v61(t,rr,dt,length,c)
        if idx < 0: return
        im=length-1 if idx==0 else idx-1
        J=Jy_hist[idx,s]; dJ=(J-Jy_hist[im,s])/dt
        cuda.atomic.add(GEy,io,-dJ/(rr*c*c))
        cuda.atomic.add(GBx,io,-rz*J/(rr**3) - rz*dJ/(rr*rr*c))
        cuda.atomic.add(GBz,io, rx*J/(rr**3) + rx*dJ/(rr*rr*c))
        return

    # Jz: (nx,ny,nz+1)
    s=sf-total_jy
    if s >= total_jz: return
    k=s%(nz_s+1); r=s//(nz_s+1); j=r%ny_s; i=r//ny_s
    xs=lx_s+(i+0.5)*dx_s
    ys=ly_s+(j+0.5)*dy_s
    zs=lz_s+k*dz_s
    rx=xo-xs; ry=yo-ys; rz=zo-zs; r2=rx*rx+ry*ry+rz*rz
    if r2 <= 1.0e-38: return
    rr=math.sqrt(r2); idx=retarded_time_index_v61(t,rr,dt,length,c)
    if idx < 0: return
    im=length-1 if idx==0 else idx-1
    J=Jz_hist[idx,s]; dJ=(J-Jz_hist[im,s])/dt
    cuda.atomic.add(GEz,io,-dJ/(rr*c*c))
    cuda.atomic.add(GBx,io, ry*J/(rr**3) + ry*dJ/(rr*rr*c))
    cuda.atomic.add(GBy,io,-rx*J/(rr**3) - rx*dJ/(rr*rr*c))
