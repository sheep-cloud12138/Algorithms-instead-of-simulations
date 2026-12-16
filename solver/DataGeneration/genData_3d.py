#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
genData_stochastic_voronoi_3D.py

3D stochastic paired dataset generator:
  - Compressible: [u, e, rho, p]
  - Boussinesq:   [u, T, p]
  - Organic Voronoi temperature BCs strictly on x0 and xL walls
  - Voronoi seeds are spatially smoothed/correlated (GELU Random Field proxy)
  - Voronoi cell boundaries are blended via Gaussian RBF for smooth transitions
  - *REMOVED: Lloyd's Relaxation. Cells are now purely random and varied in size*
  - *NEW: Symmetric partition counts. n_cells=1 strictly generates legacy Left-Hot/Right-Cold cavity*
  - y0, yL, z0, zL walls are permanently adiabatic (zero-flux)
  - Outputs 4x5 visualization: Transparent 3D point clouds & solid 2D interpolated heatmaps
  - Individual colorbars added next to each 3D subplot (Boussinesq and Compressible use independent scales)
  - Tracks and prints simulation time
  - Uses original Direct LU (MUMPS) solver

Main output per sample directory:
  - coords_*.npy and field_*.npy
  - paired_fields_3d_slice_4x5.png 
  - meta.json

C3 v5-3D (2026-08-31) -- built from genData_stochastic_numTBC_3D.py
(md5 7605303ec2a1f3a82d7d220db348d99e) by c3/make_genData_v5_3d.py.  Every
change is behind a flag whose "off" value restores the released code path; the
combination

    --buoyancy legacy --wall_rule shipped --blur_guard released
    --newton_mode released --newton_seed zero --stopping fixed
    --fr_mode literal --ra_cap off --save_p_raw 0 --max_tries 3

reproduces the shipped generator BITWISE (results/c3/v5_3d/build.md S2).

  --buoyancy shifted    Pr*Ra*(T - T_init)/dT instead of Pr*Ra*T.  The released
        form runs the Boussinesq member at Ra_eff = 1.2*Ra (audit S2.1,
        confirmed to 6 s.f. at four Rayleigh numbers), so the two members of
        every shipped pair sit 20 % apart in effective Ra, invisibly.

  --wall_rule band      the WARM wall's Voronoi cell temperatures are drawn from
        [T0, Tmax] and the COOL wall's from [Tmin, T0], warm side chosen per
        sample from an independent rng stream.  The released law draws both
        walls i.i.d. from the full band AND averages each wall's mean over
        n_cells cells, so sd(mu_L - mu_R) = 0.4899/sqrt(n_cells) and the
        left-right split that carries the entire drive is averaged away:
        E[dmu] = -0.010 +- 0.266 on the shipped tensors against the constant
        pair's deterministic 1.2 (audit S2.2).  The band split takes the median
        drive eps_rho from 0.133 to 0.209 and empties the below-break-even
        population from 42.9 % to 5.1 %.

  --wall_split_bias_max SPECTRUM RULE (agent D, 2026-09-09; approved from
        results/c3/bias_probe/PROBE_RESULTS.md): when > 0, each sample draws
        its OWN band split bias beta = rng.uniform(0, max) from the SAME
        per-sample rng stream that drives the wall construction, ONCE, before
        the wall-cfg and Ra draws, applies it through WALL_SPLIT_BIAS and
        records it in meta.json as wall_split_bias_realized.  At the default
        0.0 the draw call does not happen, the rng stream layout is
        untouched, and this file is bitwise identical to
        genData_v5_3d_probe.py (md5 1b98f124dc5da76d7887ee33737b5068) at
        --wall_split_bias 0.0, hence to production genData_v5_3d_final.py.

  --blur_guard argmin   where the RBF weight sum underflows, fall back to the
        nearest seed instead of dividing by the released `+ 1e-12` guard, which
        at the CLI default --T_blur_radius 0.08 collapses wall temperatures to
        ~0 on 70.5 % of samples (audit S2.2e).  --T_blur_radius's default also
        moves 0.08 -> 0.2, the value recorded in all 1394 shipped meta.json.

  --newton_mode scale_aware   rtol = 0 (dolfinx 0.7.3's relative exit inherits
        b_0 from the PREVIOUS solve() and fires at iteration 0: caught freezing
        180 of 200 march steps at Ra = 1e3, and costing 12.2 % in the stored
        compressible target) and an absolute tolerance scaled to each member's
        own residual scale, with both reference constants measured in 3D.

  --newton_seed w0      seed the Boussinesq Newton solve from the previous
        state, as the compressible one already does; the released solve_bq_3d
        starts every step from the ZERO vector, i.e. from T = 0 while the walls
        impose T in [0.4, 1.6].

  --stopping steady     integrate until the per-step relative change of the
        non-pressure fields falls below --steady_tol with dt free to grow,
        instead of marching a fixed t* = --time at fixed --dt.  The released
        march gives the two members physical durations that differ by
        sqrt(Ra*Pr) -- 843x at Ra = 1e6 -- and tests nothing.  A zero-Newton-
        iteration step leaves the state untouched and produces a per-step change
        of EXACTLY zero, which trips any steady test; it is never accepted
        without an independent decay check and a residual check.

  --steady_dt_ramp freefall   start the Boussinesq march at
        min(--dt, 1/sqrt(Ra*Pr)), the buoyant crossing time.  This is what
        removes the measured 3D solver wall (converges at Ra = 1.5e5, diverges
        at Ra = 2e5, at res = 12 and res = 16).

  --fr_mode derived     Fr = sqrt(dT/T_init) instead of the literal 1.095, which
        is right only at dT = 1.2 and would run the compressible member at
        Ra_eff = 1.5*Ra at dT = 1.8.

  --save_p_raw 1 (default)  store p_comp_raw.npy / p_bouss_raw.npy and their
        mean-removed variants next to the per-sample min-max channels, so the
        stored state can be put back into a residual.

  --ra_cap v5_3d        cap Ra at the RESOLUTION ceiling of the 24^3 mesh.  The
        dataset carries -0.26 / -1.97 / -9.39 % of wall flux at
        Ra = 1e4 / 1e5 / 1e6 (audit S3); 1e5 is where 24^3 in 3D carries what
        64^2 carried in 2D at 1e6.

  --max_tries 1 (default)   failures are appended to <out_root>/failures.jsonl,
        never silently redrawn under a new seed and a new Rayleigh number, which
        is what censored the shipped Ra distributions (0 of 120 OOD samples
        above 5.34e5 against a claimed [1e2, 1e7]; P = 4.9e-16).

  --save_plot 1 (default)   render the 4x5 panel figure.  0 skips it.

  --skip_comp 1         build the compressible spaces, ICs and BCs -- so every
        RNG draw still executes and the stream layout is untouched -- but do
        not SOLVE the compressible member (the 2D bouss_fixed pattern).  A
        bitwise no-op for the Boussinesq member; the pairing gates live in
        results/c3/v5_3d/bqpilot_build.md.  With it, the compressible arrays
        are not written and the figure becomes bouss_fields_3d_slice_2x5.png.
"""

from __future__ import annotations

import os
import sys
import glob
import json
import time
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import mesh, fem
from dolfinx.mesh import CellType
from dolfinx.fem.petsc import NonlinearProblem, create_vector
from dolfinx.nls.petsc import NewtonSolver
from dolfinx.log import set_log_level, LogLevel
import ufl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import griddata

# ---------------- MPI / logging ----------------
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
set_log_level(LogLevel.WARNING)

def mprint(*a):
    if rank == 0:
        print(*a, flush=True)

# ---------------- Utilities -------------------
def minmax01(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    amin = float(np.min(a))
    amax = float(np.max(a))
    den = amax - amin
    if not np.isfinite(den) or den < 1e-14:
        return np.zeros_like(a)
    return (a - amin) / den

def looks_complete(out_dir: str, save_p_raw: int = 0, save_plot: int = 1,
                   skip_comp: int = 0) -> bool:
    need = [
        os.path.join(out_dir, "p_bouss.npy"),
    ]
    if not int(skip_comp):
        need += [
            os.path.join(out_dir, "rho_comp.npy"),
            os.path.join(out_dir, "p_comp.npy"),
        ]
    if int(save_plot):
        need.append(os.path.join(
            out_dir,
            "bouss_fields_3d_slice_2x5.png" if int(skip_comp)
            else "paired_fields_3d_slice_4x5.png"))
    if int(save_p_raw):
        # v5 fix 6: the raw pressure is a stored CHANNEL, not a diagnostic, so a
        # sample that lacks it is not complete and must not be skipped.
        need.append(os.path.join(out_dir, "p_bouss_raw.npy"))
        if not int(skip_comp):
            need.append(os.path.join(out_dir, "p_comp_raw.npy"))
    return all(os.path.exists(p) and os.path.getsize(p) > 0 for p in need)

def wipe_dir_rank0(out_dir: str):
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        for f in glob.glob(os.path.join(out_dir, "*")):
            try:
                os.remove(f)
            except Exception:
                pass
    comm.barrier()

def randint_inclusive(rng: np.random.Generator, lo: int, hi: int) -> int:
    lo = int(lo)
    hi = int(hi)
    if hi < lo:
        lo, hi = hi, lo
    return int(rng.integers(lo, hi + 1))

# ------------------- FEniCS Setup -------------------
def create_mesh_3d(L, res):
    return mesh.create_box(
        comm,
        [np.array([0.0, 0.0, 0.0]), np.array([L, L, L])],
        [res, res, res],
        cell_type=CellType.hexahedron,
    )

def space_comp_3d(msh):
    P2 = ufl.VectorElement("Lagrange", msh.ufl_cell(), 2)
    P1 = ufl.FiniteElement("Lagrange", msh.ufl_cell(), 1)
    return fem.FunctionSpace(msh, ufl.MixedElement([P2, P1, P1, P1]))  # u, e, rho, p

def space_bq_3d(msh):
    P2 = ufl.VectorElement("Lagrange", msh.ufl_cell(), 2)
    P1 = ufl.FiniteElement("Lagrange", msh.ufl_cell(), 1)
    return fem.FunctionSpace(msh, ufl.MixedElement([P2, P1, P1]))      # u, T, p

def locate_walls_3d(msh, L, atol=1e-12):
    fdim = msh.topology.dim - 1
    def all_walls(x):
        return (np.isclose(x[0], 0.0, atol=atol) | np.isclose(x[0], L, atol=atol) |
                np.isclose(x[1], 0.0, atol=atol) | np.isclose(x[1], L, atol=atol) |
                np.isclose(x[2], 0.0, atol=atol) | np.isclose(x[2], L, atol=atol))
    def x0(x): return np.isclose(x[0], 0.0, atol=atol)
    def xL(x): return np.isclose(x[0], L,   atol=atol)
    return fdim, \
           mesh.locate_entities_boundary(msh, fdim, all_walls), \
           mesh.locate_entities_boundary(msh, fdim, x0), \
           mesh.locate_entities_boundary(msh, fdim, xL)

# ------------------- Voronoi Wall Temperature -------------------
def make_voronoi_wall_T_3d(Vscalar, L: float, Tmin: float, Tmax: float, seed: int, n_cells: int, T_corr_length_frac: float, T_blur_radius: float, wall: str):
    n_cells = int(n_cells)
    Tw = fem.Function(Vscalar)
    
    if n_cells <= 0:
        Tw.x.array[:] = 0.0
        return Tw, {"n_cells": 0, "temps": []}

    rng = np.random.default_rng(int(seed))
    
    # 1. Drop random seed points with margin padding and distance rejection
    # This prevents cells from pinning to the extreme boundaries unnecessarily
    new_seeds = []
    min_dist = 0.3 if n_cells <= 3 else 0.15
    for _ in range(500):
        if len(new_seeds) == n_cells: 
            break
        # Force seeds to stay away from the absolute edges [0.0 and 1.0]
        pt = rng.uniform(0.15, 0.85, size=2) 
        if len(new_seeds) == 0 or min([np.linalg.norm(pt - s) for s in new_seeds]) > min_dist:
            new_seeds.append(pt)
            
    # Fallback in case rejection sampling is too strict
    while len(new_seeds) < n_cells:
        new_seeds.append(rng.uniform(0.15, 0.85, size=2))
        
    seed_pts = np.array(new_seeds)
    
    # Generate base temperatures
    base_temps = rng.uniform(float(Tmin), float(Tmax), size=n_cells).astype(np.float64)

    # --- SPATIAL CORRELATION/SMOOTHING ---
    if T_corr_length_frac > 0 and n_cells > 1:
        sigma = float(T_corr_length_frac)
        seed_diff = seed_pts[:, np.newaxis, :] - seed_pts[np.newaxis, :, :] 
        dist_sq_seeds = np.sum(seed_diff**2, axis=2) 
        smoothing_matrix = np.exp(-dist_sq_seeds / (2 * (sigma**2)))
        smoothing_matrix /= np.sum(smoothing_matrix, axis=1)[:, np.newaxis]
        temps = np.matmul(smoothing_matrix, base_temps)
    else:
        temps = base_temps

    def Tw_fun(X):
        x, y, z = X[0], X[1], X[2]
        
        if wall in ("x0", "xL"): 
            s1, s2 = np.clip(y/L, 0.0, 1.0), np.clip(z/L, 0.0, 1.0)
        else:
            raise ValueError(f"Unknown active wall={wall}")
            
        surf_pts = np.vstack((s1, s2)).T 
        diff = surf_pts[:, np.newaxis, :] - seed_pts[np.newaxis, :, :]
        dist_sq = np.sum(diff**2, axis=2)

        # --- RBF Blending for smooth cell boundary transitions ---
        if T_blur_radius > 0 and n_cells > 1:
            weights = np.exp(-dist_sq / (2 * (T_blur_radius * L)**2))
            wsum = np.sum(weights, axis=1)[:, np.newaxis]
            if str(BLUR_GUARD) == "released":
                # THE RELEASED GUARD.  Wherever a wall point is farther than
                # about r*sqrt(2*ln(1e12/n)) from every seed -- ~0.6 at
                # r = 0.08, routine at the corners since seeds live in
                # [0.15,0.85]^2 -- the 1e-12 DOMINATES the true weight sum and
                # the wall temperature collapses towards 0, outside [Tmin,Tmax]
                # and a zero internal energy in the compressible member.
                # Measured: 70.5 % of 1500 draws at r = 0.08 contain wall nodes
                # below Tmin (audit S2.2e).
                weights = weights / (wsum + 1e-12)
                out_T = np.sum(weights * temps, axis=1)
            else:
                # v5: where the sum underflows, use the sampler's own
                # zero-blur branch (the nearest seed) instead of dividing by
                # 1e-12.  Everywhere else this is the SAME convex combination
                # the released code computes, to within the 1e-12 it adds.
                dead = (wsum[:, 0] <= 1e-300)
                safe = np.where(wsum <= 0.0, 1.0, wsum)
                out_T = np.sum((weights / safe) * temps, axis=1)
                if np.any(dead):
                    out_T[dead] = temps[np.argmin(dist_sq[dead], axis=1)]
        else:
            closest_idx = np.argmin(dist_sq, axis=1)
            out_T = temps[closest_idx]
        
        return out_T.reshape(1, -1)

    Tw.interpolate(Tw_fun)
    return Tw, {"n_cells": n_cells, "T_corr_length_frac": T_corr_length_frac, "T_blur_radius": T_blur_radius, "temps": temps.tolist()}

# ------------------- Wall configuration sampling -------------------
def sample_wall_cfg_3d(rng, args):
    # Ensure symmetric partition count on both active walls
    n_cells = randint_inclusive(rng, max(1, args.n_cells_x_min), max(1, args.n_cells_x_max))
    
    cfg = {
        "x0": {
            "n_cells": n_cells, 
            "T_corr_length_frac": args.T_corr_length_frac,
            "T_blur_radius": args.T_blur_radius
        },
        "xL": {
            "n_cells": n_cells, 
            "T_corr_length_frac": args.T_corr_length_frac,
            "T_blur_radius": args.T_blur_radius
        },
    }
    
    # Enforce legacy strictly when n_cells == 1
    legacy = (n_cells == 1)
    return cfg, legacy

# ------------------- IC/BC builders -------------------
def ICBC_comp_3d(msh, W, w0, L, T_init, dT, seed_bc, wall_cfg):
    Vu, Ve = W.sub(0).collapse()[0], W.sub(1).collapse()[0]
    w0.x.array[:] = 0.0
    w0.sub(0).interpolate(lambda X: np.zeros((msh.geometry.dim, X.shape[1])))
    w0.sub(1).interpolate(lambda X: np.full((1, X.shape[1]), float(T_init)))
    w0.sub(2).interpolate(lambda X: np.full((1, X.shape[1]), 1.0 / float(T_init)))
    w0.sub(3).interpolate(lambda X: np.zeros((1, X.shape[1])))

    fdim, w_all, w_x0, w_xL = locate_walls_3d(msh, L)
    
    u_bc = fem.Function(Vu); u_bc.x.array[:] = 0.0
    bcs = [fem.dirichletbc(u_bc, fem.locate_dofs_topological((W.sub(0), Vu), fdim, w_all), W.sub(0))]

    Th, Tc = float(T_init + 0.5 * dT), float(T_init - 0.5 * dT)
    legacy = (wall_cfg["x0"]["n_cells"] == 1)

    meta = {"legacy": bool(legacy), "Tmin": Tc, "Tmax": Th, "Th": Th, "Tc": Tc, "walls": {}}
    wall_entities = {"x0": w_x0, "xL": w_xL}

    if legacy:
        e_hot = fem.Function(Ve); e_hot.x.array[:] = Th
        e_cold = fem.Function(Ve); e_cold.x.array[:] = Tc
        # Legacy strictly assigns left-hot, right-cold. Y and Z are left out (adiabatic)
        bcs.append(fem.dirichletbc(e_hot, fem.locate_dofs_topological((W.sub(1), Ve), fdim, w_x0), W.sub(1)))
        bcs.append(fem.dirichletbc(e_cold, fem.locate_dofs_topological((W.sub(1), Ve), fdim, w_xL), W.sub(1)))
        meta["walls"]["x0"] = {"type": "constant", "value": Th, "n_cells": 1}
        meta["walls"]["xL"] = {"type": "constant", "value": Tc, "n_cells": 1}
        return bcs, w0, meta

    for wall, facets in wall_entities.items():
        n_cells = int(wall_cfg[wall]["n_cells"])
        T_corr = float(wall_cfg[wall]["T_corr_length_frac"])
        T_blur = float(wall_cfg[wall]["T_blur_radius"])
        
        _lo, _hi = wall_band(wall, Tc, Th, seed_bc)
        Tw, metaW = make_voronoi_wall_T_3d(
            Ve, L=L, Tmin=_lo, Tmax=_hi,
            seed=int(seed_bc) + 1000 * (list(wall_entities.keys()).index(wall) + 1),
            n_cells=n_cells, T_corr_length_frac=T_corr, T_blur_radius=T_blur, wall=wall
        )
        bcs.append(fem.dirichletbc(Tw, fem.locate_dofs_topological((W.sub(1), Ve), fdim, facets), W.sub(1)))
        meta["walls"][wall] = {"type": "voronoi_random_smoothed", **metaW}

    return bcs, w0, meta

def ICBC_bq_3d(msh, W, w0, L, T_init, dT, seed_bc, wall_cfg):
    Vu, VT, Vp = W.sub(0).collapse()[0], W.sub(1).collapse()[0], W.sub(2).collapse()[0]
    w0.x.array[:] = 0.0
    w0.sub(0).interpolate(lambda X: np.zeros((msh.geometry.dim, X.shape[1])))
    w0.sub(1).interpolate(lambda X: np.full((1, X.shape[1]), float(T_init)))
    w0.sub(2).interpolate(lambda X: np.zeros((1, X.shape[1])))

    fdim, w_all, w_x0, w_xL = locate_walls_3d(msh, L)
    
    u_bc = fem.Function(Vu); u_bc.x.array[:] = 0.0
    bcs = [fem.dirichletbc(u_bc, fem.locate_dofs_topological((W.sub(0), Vu), fdim, w_all), W.sub(0))]

    Th, Tc = float(T_init + 0.5 * dT), float(T_init - 0.5 * dT)
    legacy = (wall_cfg["x0"]["n_cells"] == 1)

    meta = {"legacy": bool(legacy), "Tmin": Tc, "Tmax": Th, "Th": Th, "Tc": Tc, "walls": {}}
    wall_entities = {"x0": w_x0, "xL": w_xL}

    if legacy:
        T_hot = fem.Function(VT); T_hot.x.array[:] = Th
        T_cold = fem.Function(VT); T_cold.x.array[:] = Tc
        # Legacy strictly assigns left-hot, right-cold. Y and Z are left out (adiabatic)
        bcs.append(fem.dirichletbc(T_hot, fem.locate_dofs_topological((W.sub(1), VT), fdim, w_x0), W.sub(1)))
        bcs.append(fem.dirichletbc(T_cold, fem.locate_dofs_topological((W.sub(1), VT), fdim, w_xL), W.sub(1)))
        meta["walls"]["x0"] = {"type": "constant", "value": Th, "n_cells": 1}
        meta["walls"]["xL"] = {"type": "constant", "value": Tc, "n_cells": 1}
    else:
        for wall, facets in wall_entities.items():
            n_cells = int(wall_cfg[wall]["n_cells"])
            T_corr = float(wall_cfg[wall]["T_corr_length_frac"])
            T_blur = float(wall_cfg[wall]["T_blur_radius"])

            _lo, _hi = wall_band(wall, Tc, Th, seed_bc)
            Tw, metaW = make_voronoi_wall_T_3d(
                VT, L=L, Tmin=_lo, Tmax=_hi,
                seed=int(seed_bc) + 1000 * (list(wall_entities.keys()).index(wall) + 1),
                n_cells=n_cells, T_corr_length_frac=T_corr, T_blur_radius=T_blur, wall=wall
            )
            bcs.append(fem.dirichletbc(Tw, fem.locate_dofs_topological((W.sub(1), VT), fdim, facets), W.sub(1)))
            meta["walls"][wall] = {"type": "voronoi_random_smoothed", **metaW}

    vtx0 = mesh.locate_entities_boundary(msh, 0, lambda x: np.isclose(x[0], 0.0) & np.isclose(x[1], 0.0) & np.isclose(x[2], 0.0))
    p0_bc = fem.Function(Vp); p0_bc.x.array[:] = 0.0
    bcs.append(fem.dirichletbc(p0_bc, fem.locate_dofs_topological((W.sub(2), Vp), 0, vtx0), W.sub(2)))
    return bcs, w0, meta

# ------------------- Solvers -------------------
# ===================== C3 v5-3D solver policy =============================
# Module globals, all bound from the CLI by apply_cli_settings().  The values
# here are the v5 production defaults; every "released"/"shipped"/"fixed"/"off"
# value restores the shipped code path verbatim.

BUOYANCY = "shifted"           # "shifted" | "legacy"
WALL_RULE = "band"             # "band"    | "shipped"
WALL_SPLIT_BIAS = 0.0          # --wall_split_bias; 0.0 reproduces the band rule bitwise
BLUR_GUARD = "argmin"          # "argmin"  | "released"
FR_MODE = "derived"            # "derived" | "literal"
NEWTON_MODE = "scale_aware"    # "scale_aware" | "released"
NEWTON_SEED = "w0"             # "w0" | "zero"
ATOL_SCALE = 1.0               # test dial: multiplies the computed atol
STOPPING = "steady"            # "steady" | "fixed"
RA_CAP = "v5_3d"               # "v5_3d" | "off"

# The 24^3 RESOLUTION wall, measured against Tric, Labrosse & Betrouni 2000
# (IJHMT 43, 4043-4056; Nu = 1.0700 / 2.0542 / 4.3371 / 8.6407 at
# Ra = 1e3/1e4/1e5/1e6, quoted accuracy 0.03-0.05 %).  At the production mesh
# the FE wall flux is -0.070 % / -1.198 % / -7.271 % at Ra = 1e4/1e5/1e6 and the
# storage grid adds -0.185 / -0.784 / -2.287 %, so the DATASET carries
# -0.26 / -1.97 / -9.39 %.  The 2D 64^2 mesh was -1.29 % at Ra = 1e6; 24^3 in 3D
# is -1.198 % at Ra = 1e5.  Ra = 1e5 is therefore the 3D analogue of the 2D
# ceiling, a factor of ten lower, measured like for like.
RA_HARD_CEILING_3D = 1.0e5

# --- Newton absolute tolerances -------------------------------------------
ATOL_RELEASED = {"comp": 1e-9, "bouss": 1e-7}

# Scale-aware values.  Both members test an ABSOLUTE residual whose natural
# scale is a strong function of Ra, in OPPOSITE directions: the compressible
# residual is dominated by the pressure offset 1/(gamma Ma^2), which under
# Ma = Ma_ref*(Ra/Ra_ref)^0.5 falls like 1/Ra; the Boussinesq residual's
# round-off floor RISES with Ra.  Both reference constants below were measured
# in 3D at the production mesh by c3/v5_3d_atol_measure.py -- the 2D constants
# are not transferable, because the floor scales with the problem size and the
# 3D spaces carry 384,197 / 399,822 dofs against 2D's ~50,000.
ATOL_C_REF = 3e-08    # compressible atol at Ra = 1e4
ATOL_B_REF = 2e-10    # Boussinesq   atol at Ra = 1e4

# rtol = 0, NOT the 1e-30 that NEWTON_TOLERANCE_DEFECT.md prescribes: 2D
# build.md S3b measured that after a solve which DIVERGES the inherited
# reference norm b_0 is astronomically large, so ||b||/||b_0|| falls below 1e-30
# too and the spurious exit fires again.  Zero disables the relative test
# outright, since ||b||/||b_0|| >= 0 is never < 0.
RTOL_FIXED = 0.0

# --- the arithmetic floor, MEASURED in 3D ---------------------------------
# Assembling the same steady residual two ways that agree in exact arithmetic
# (one compiled form vs term-by-term summed smallest-first) samples the
# round-off noise directly.  See results/c3/v5_3d/build.md S3a for the table
# these two power laws are fitted to.  They are used ONLY as a lower bound on
# how far the zero-iteration guard may tighten atol -- never to loosen it.
# --- v6: velocity scale of the BOUSSINESQ member (same change as the 2D genData_v6.py) --------------------
#   diffusive : U = alpha/L            coefficients  Pr, Pr*Ra, 1            (v5 and earlier)
#   freefall  : U = sqrt(g beta dT L)  coefficients  sqrt(Pr/Ra), 1, 1/sqrt(Ra*Pr)  -- the compressible member's scale,
#               so both members leave the solver in one unit system.  u_ff = u_B/sqrt(Ra*Pr), p_ff = p_B/(Ra*Pr), T same.
#               The march keeps its time variables in diffusive units (dt_ff = sqrt(Ra*Pr)*dt_B enters the weak form).
#               Newton atol and the round-off floor are divided by sqrt(Ra*Pr), the factor by which the energy and
#               continuity blocks of the residual shrink (the momentum block shrinks by Ra*Pr, i.e. more).
BOUSS_SCALING = os.environ.get("BOUSS_SCALING", "freefall")
BOUSS_PR = 0.71


def _bouss_res_scale(Ra):
    return float(np.sqrt(float(Ra) * BOUSS_PR)) if str(BOUSS_SCALING) == "freefall" else 1.0


def atol_floor(member, Ra, ndofs=None):
    """The MEASURED arithmetic floor of the assembled steady residual.

    Measured on this generator's own converged states at res = 12 by assembling
    the same steady residual two ways that agree in exact arithmetic (one
    compiled form vs term-by-term summed smallest-first) and taking the norm of
    the difference -- c3/v5_3d_gates.py, results/c3/v5_3d/build.md S3.5:

        bouss  8.45e-16 / 7.58e-15 / 4.12e-14 / 2.19e-13  at Ra = 1e2/1e3/1e4/1e5
        comp   1.35e-09 / 1.40e-10                        at Ra = 1e2/1e3

    The Boussinesq floor RISES with Ra (exponent 0.798 over four decades) and the
    compressible one FALLS like the pressure offset 1/(gamma Ma^2) (exponent
    -0.985 over two) -- the same two shapes 2D measured (0.81 and -1.06), with
    different constants because the problem size differs.  ndofs carries the
    result to another mesh -- but the exponent is MEASURED, and it is 0, not the
    0.5 a sum of independent per-dof contributions would give: res 12 -> 16
    multiplies the dof count by 2.29 and the floor by 0.88-0.95.
    """
    Ra = float(Ra)
    if member == "comp":
        s = 1.0 if not ndofs else (float(ndofs) / 53466) ** 0.0
        return 1.45e-11 * s * (1.0e4 / Ra) ** 0.985
    s = 1.0 if not ndofs else (float(ndofs) / 51269) ** 0.0
    return 3.89e-14 * s * (Ra / 1.0e4) ** 0.798 / _bouss_res_scale(Ra)


ATOL_FLOOR_SAFETY = 30.0       # atol is never tightened below 30x the floor
ATOL_TIGHTEN_FACTOR = 0.1
ATOL_TIGHTEN_MAX = 4
# compfix (results/c3/driver_opt/compfix.md): the four shipped constants
# above freeze the compressible march ~5e-5 from the attractor -- once the
# steady residual falls below atol_cur, Newton is satisfied AT THE GUESS
# (the BE residual at w = w^n IS the steady residual) and every further
# step is a zero-iteration no-op.  The STEADY keys floor_safety /
# tighten_max / tighten_clip / tighten_maxit / tighten_revert let the
# guard tighten atol down onto the measured floor instead; their defaults
# reproduce the shipped stopping bit-for-bit.

# --- steady-state stopping -------------------------------------------------
STEADY = dict(
    tol=1e-6,             # per-step relative change that defines "steady"
    growth=1.5,           # dt growth factor when Newton takes <= 3 iterations
    max_steps=4000,
    max_retries=40,
    dt_min=1e-9,
    dt_max_b=5.0,
    dt_max_c=200.0,
    t_max_b=5.0e3,
    t_max_c=5.0e5,
    zero_guard=1,         # reject zero-Newton-iteration "steady" exits
    zero_accept=1e-3,
    floor_safety=3.0,     # compfix ADOPTED default (shipped: 30.0)
    tighten_max=12,       # compfix ADOPTED default (shipped: 4)
    tighten_clip=1,       # compfix ADOPTED default (shipped: 0)
    tighten_maxit=8,      # compfix ADOPTED default (shipped: 0 = keep 50)
    tighten_revert=1,     # compfix ADOPTED default (shipped: 0)
    dt_ramp="freefall",
    dt_start_freefall=1.0,
)


def fr_value(T_init, dT, mode):
    """Froude number.

    In this non-dimensionalisation Fr^2 = beta*dT = dT/T_init IDENTICALLY, so Fr
    is NOT a free parameter.  The released literal 1.095 is sqrt(1.2) to four
    digits, i.e. right at dT = 1.2 (Ra_eff/Ra = 1.2/1.095^2 = 1.000813) and
    wrong by dT/1.2 at any other dT -- at dT = 1.8 it would run the compressible
    member at Ra_eff = 1.5*Ra.
    """
    if str(mode) == "literal":
        return 1.095
    return float(np.sqrt(float(dT) / float(T_init)))


def wall_band(wall, Tc, Th, seed_bc):
    """(Tmin, Tmax) for THIS wall's Voronoi cell-temperature draw.

    "shipped": both walls draw from the full band [Tc, Th], INDEPENDENTLY
    (seeds seed_bc+1000 and seed_bc+2000).  Every step after the draw -- the
    seed-smoothing matrix and the RBF blend -- is a convex combination, so
    E[T] = T0 on both walls and E[mu_L - mu_R] = 0; and each wall's mean is
    itself an average of n_cells i.i.d. uniforms, so sd(mu_L - mu_R) =
    sqrt(2)*sd(U)/sqrt(n) = 0.4899/sqrt(n_cells) (measured 0.480-0.520 over
    n = 2..7).  The left-right split that carries the ENTIRE drive is therefore
    averaged away: E[dmu] = -0.010 +- 0.266 on the shipped tensors against the
    constant pair's deterministic 1.2, a 4.5x dilution.

    "band": the warm wall draws from [T0, Th] and the cool wall from [Tc, T0].
    Agent A's Monte Carlo over the generator's own law (validated by replaying
    the shipped wall traces to 6.7e-16) measures median eps_rho 0.133 -> 0.209,
    p10 0.071 -> 0.138, below-break-even 42.9 % -> 5.1 %, and T_bar pinned to
    0.894-1.110 instead of wandering over 0.766-1.231.

    The warm side is chosen from an INDEPENDENT rng stream (seed_bc + 77), and
    the sampler consumes the same number of doubles whatever the endpoints of
    rng.uniform, so the RNG STREAM LAYOUT IS UNCHANGED and --wall_rule shipped
    reproduces the released walls bitwise.
    """
    Tc, Th = float(Tc), float(Th)
    if str(WALL_RULE) == "shipped":
        return Tc, Th
    T0 = 0.5 * (Tc + Th)
    warm_x0 = bool(np.random.default_rng(int(seed_bc) + 77).integers(0, 2))
    warm = (wall == "x0") if warm_x0 else (wall == "xL")
    beta = float(WALL_SPLIT_BIAS)
    if beta != 0.0:
        # --wall_split_bias: warm wall draws U(T0 + beta*(Th - T0), Th), cold
        # wall mirrored U(Tc, T0 - beta*(T0 - Tc)).  rng.uniform consumes the
        # same number of doubles whatever its endpoints, so the RNG STREAM
        # LAYOUT IS UNCHANGED; at beta = 0.0 this branch is dead and every
        # draw call is argument-identical to the unpatched band rule.
        return (T0 + beta * (Th - T0), Th) if warm else (Tc, T0 - beta * (T0 - Tc))
    return (T0, Th) if warm else (Tc, T0)


def draw_split_bias(rng, bias_max):
    """SPECTRUM RULE: per-sample split bias beta ~ U(0, bias_max).

    Called ONCE per attempt, immediately after the per-sample stream
    rng = default_rng(seed_bc) is created and BEFORE sample_wall_cfg_3d and
    the Ra draw, so beta is a deterministic function of the seed law alone:

        beta = default_rng(seed0 + 10007*id + seed_stride*attempt + 4242)
                   .uniform(0.0, bias_max)

    and the whole dataset stays reproducible from (seed0, id, attempt).
    At bias_max = 0.0 (the default) the rng is NOT touched -- the draw call
    does not happen, the downstream stream layout (n_cells draw, Ra draw) is
    unchanged, and the driver is bitwise identical to the probe driver at
    --wall_split_bias 0.0, hence to production.  Returns None in that case.
    The realized beta is recorded in meta.json as wall_split_bias_realized.
    """
    bias_max = float(bias_max)
    if bias_max > 0.0:
        return float(rng.uniform(0.0, bias_max))
    return None


def dt_start(member, Ra, dt0, cfg):
    """The FIRST time step.

    The Boussinesq member's velocity scale is sqrt(Ra*Pr) in its own units, so
    the buoyant crossing time of the cavity is 1/sqrt(Ra*Pr).  The released
    dt = 0.1 is 270x that at Ra = 2e5 -- which is exactly where agent A measured
    the 3D solver wall: the released fixed-dt march converges at Ra = 1.5e5
    (9 Newton iterations) and diverges at Ra = 2e5 (50 iterations, max|u| = inf)
    at res = 12 AND res = 16, and the shipped training set's occupancy collapses
    from the same place.  In 2D the identical ramp took the Boussinesq member
    from "newton_failed at every dt the retry ladder reaches" to "steady in 25
    steps" at Ra = 1e6.

    The compressible member's velocity scale is O(1) in ITS units, so it keeps
    dt0.
    """
    dt = float(dt0)
    if (member == "bouss" and str(cfg.get("dt_ramp", "freefall")) == "freefall"
            and Ra):
        dt = min(dt, float(cfg["dt_start_freefall"]) / np.sqrt(float(Ra) * 0.71))
    return dt


# Per-member march record for the sample currently being solved; copied into
# meta.json by run_sample() and into failures.jsonl by main().
MARCH_INFO = {}


# ===================== v5_opt: Boussinesq cost/robustness levers ============
# 3D PORT (agent P, 2026-09-01) of the 2D-accepted lever set
# (results/c3/driver_opt/dev2d.md) plus the 3D-accepted lagb recipe
# (results/c3/v5_3d/bench_levers.md L2').  Defaults are ON for the BOUSSINESQ
# member and OFF for the COMPRESSIBLE member: every 2D gate showed the
# bouss-only levers leave the compressible member bit-identical and move the
# converged Boussinesq state by < 2e-7 (gate 1e-6), while the compressible
# member stops ~5e-5 from the attractor via the zero-iteration guard, so ANY
# comp-touching lever fails the gate and is not enabled here.  In
# --stopping fixed mode the levers are disabled wholesale (see _mk_problem),
# so the released/bitwise flag combinations reproduce the shipped generator
# exactly as before.  Port gates: results/c3/driver_opt/port3d.md.
OPT_DEFAULTS = dict(
    lag="bouss",           # "off"|"bouss"|"comp"|"both": frozen-Jacobian Newton
    lag_thresh=3,          # refresh when a step needs > this many its, or fails
    lag_ra_max=1.0e5,      # lag auto-disables above this Ra (2D: no win at 1e6)
    growth_b=2.0,          # > 0: Boussinesq-only dt growth factor; <= 0: off
    predictor="bouss",     # "off"|"bouss"|"comp"|"both": extrapolated guess
    predictor_mode="extrap2",   # "extrap2": 2 w^n - w^{n-1}; "extrap_dt": dt-scaled
    ladder="bouss",        # "off"|"bouss"|"comp"|"both": newton_failed ladder
    ladder_bt_after=4,     # consecutive failures of one step before rung 2
    ladder_cont_after=10,  # consecutive failures before rung 3
    ladder_ra_factor=0.7,  # continuation solves at this fraction of Ra
    ladder_cont_steps=12,  # max continuation steps per round
    ladder_max_rounds=3,   # rung-3 rounds before giving up
    warm="on",             # ADOPTED default (off = production cold start)
    warm_dt0=1.0,          # first comp dt of a warm-started march
)
OPT = dict(OPT_DEFAULTS)


def _opt_on(key, member):
    v = str(OPT.get(key, "off"))
    return v == "both" or v == str(member)


class _LagCtl:
    """Frozen-Jacobian modified Newton (the 3D-accepted lagb recipe,
    results/c3/v5_3d/bench_levers.md L2'): keep the factorisation across time
    steps; refresh when a step needs > thresh Newton iterations or fails."""

    def __init__(self, thresh):
        self.thresh = int(thresh)
        self.needs_fresh = True          # the very first J call must assemble
        self.lag_used = False
        self.factor_count = 0
        self.skip_count = 0

    def begin_step(self):
        self.lag_used = False

    def should_assemble(self):
        if self.needs_fresh:
            self.needs_fresh = False
            self.factor_count += 1
            return True
        self.lag_used = True
        self.skip_count += 1
        return False

    def end_step(self, its, ok):
        if (not ok) or int(its) > self.thresh:
            self.needs_fresh = True

    def force_fresh(self):
        self.needs_fresh = True


class _LagProblem(NonlinearProblem):
    """J assembly is skipped while the lag control says reuse; the PETSc matrix
    object is then untouched, so PCSetUp skips the numeric refactorisation and
    MatSolve reuses the existing MUMPS factors (mechanism proven by the 3D
    lever bench, results/c3/v5_3d/bench_levers.md)."""

    def J(self, x, A):
        ctl = getattr(self, "_lag_ctl", None)
        if ctl is None or ctl.should_assemble():
            return NonlinearProblem.J(self, x, A)


def _mk_problem(F, w, bcs, J, member, Ra=None):
    """NonlinearProblem, or its lag-capable subclass when the lag lever is on
    for this member at this Ra.  Steady mode only: the fixed-mode march has no
    lag hooks, so a frozen Jacobian would never refresh there -- and the fixed
    path must stay bitwise-identical to the released generator."""
    if (_opt_on("lag", member) and str(STOPPING) != "fixed"
            and (Ra is None or float(Ra) <= float(OPT["lag_ra_max"]))):
        prob = _LagProblem(F, w, bcs, J)
        prob._lag_ctl = _LagCtl(int(OPT["lag_thresh"]))
        return prob
    return NonlinearProblem(F, w, bcs, J)


def _bt_newton(prob, w, atol, max_it=50, c_dec=1.0e-4, alpha_min=1.0 / 64.0):
    """Newton with Armijo backtracking on ||F|| (ladder rung 2).

    Same conventions as dolfinx.nls.petsc.NewtonSolver: residual criterion
    ||F|| < atol with rtol = 0, J dx = F(x), x <- x - alpha*dx, MUMPS LU.
    Solves in place from w's current content.  Bypasses the lag control (the
    matrix here is freshly created, so a skipped assembly would leave it
    empty).  Returns (its, ok); on a failed line search w is restored."""
    from dolfinx.fem.petsc import create_matrix
    A = create_matrix(prob.a)
    b = create_vector(prob.L)
    dx = w.vector.copy()
    base = w.vector.copy()
    ksp = PETSc.KSP().create(comm)
    ksp.setOperators(A)
    ksp.setType("preonly")
    pc = ksp.getPC()
    pc.setType("lu")
    pc.setFactorSolverType("mumps")

    def _F():
        w.x.scatter_forward()
        prob.F(w.vector, b)
        return float(b.norm())

    try:
        rnorm = _F()
        its = 0
        while np.isfinite(rnorm) and rnorm >= float(atol) and its < int(max_it):
            NonlinearProblem.J(prob, w.vector, A)
            ksp.solve(b, dx)
            its += 1
            w.vector.copy(base)              # base <- current x
            alpha = 1.0
            accepted = False
            while alpha >= float(alpha_min):
                w.vector.waxpy(-alpha, dx, base)   # x <- base - alpha*dx
                rtrial = _F()
                if np.isfinite(rtrial) and rtrial <= (1.0 - float(c_dec) * alpha) * rnorm:
                    rnorm = rtrial
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                base.copy(w.vector)          # restore x
                w.x.scatter_forward()
                return its, False
        return its, bool(np.isfinite(rnorm) and rnorm < float(atol))
    finally:
        A.destroy(); b.destroy(); dx.destroy(); base.destroy(); ksp.destroy()



def apply_cli_settings(args):
    """Bind every CLI-driven module global.

    The `global` statement lives in a FUNCTION body, which is legal.  A
    module-scope `global` placed after the defining assignments raises
    SyntaxError in the symbol-table pass -- a pass ast.parse() does NOT run,
    which is how that bug once reached a "verified" patch in this project.
    py_compile catches it; ast.parse does not.  This file is checked with
    py_compile.
    """
    global BUOYANCY, WALL_RULE, BLUR_GUARD, FR_MODE, WALL_SPLIT_BIAS
    global NEWTON_MODE, NEWTON_SEED, ATOL_SCALE, STOPPING, RA_CAP, STEADY
    global OPT
    BUOYANCY = str(args.buoyancy)
    WALL_RULE = str(args.wall_rule)
    WALL_SPLIT_BIAS = float(args.wall_split_bias)
    if (float(getattr(args, "wall_split_bias_max", 0.0)) > 0.0
            and float(args.wall_split_bias) != 0.0):
        raise SystemExit("--wall_split_bias_max > 0 (spectrum rule) replaces "
                         "the fixed --wall_split_bias; pass only one of them.")
    BLUR_GUARD = str(args.blur_guard)
    FR_MODE = str(args.fr_mode)
    NEWTON_MODE = str(args.newton_mode)
    NEWTON_SEED = str(args.newton_seed)
    ATOL_SCALE = float(args.atol_scale)
    STOPPING = str(args.stopping)
    RA_CAP = str(args.ra_cap)
    STEADY = dict(
        STEADY,
        tol=float(args.steady_tol),
        growth=float(args.steady_growth),
        max_steps=int(args.steady_max_steps),
        max_retries=int(args.steady_max_retries),
        dt_min=float(args.steady_dt_min),
        dt_max_b=float(args.steady_dt_max_b),
        dt_max_c=float(args.steady_dt_max_c),
        t_max_b=float(args.steady_t_max_b),
        t_max_c=float(args.steady_t_max_c),
        zero_guard=int(args.steady_zero_guard),
        zero_accept=float(args.steady_zero_accept),
        floor_safety=float(getattr(args, "steady_floor_safety", 30.0)),
        tighten_max=int(getattr(args, "steady_tighten_max", 4)),
        tighten_clip=int(getattr(args, "steady_tighten_clip", 0)),
        tighten_maxit=int(getattr(args, "steady_tighten_maxit", 0)),
        tighten_revert=int(getattr(args, "steady_tighten_revert", 0)),
        dt_ramp=str(args.steady_dt_ramp),
        dt_start_freefall=float(args.steady_dt_start_freefall),
    )
    # v5_opt: the levers.  Missing attributes fall back to OPT_DEFAULTS --
    # which default ON for the Boussinesq member (the 2D-accepted set,
    # results/c3/driver_opt/dev2d.md) and OFF for the compressible member.
    OPT = {k: type(d)(getattr(args, k, d)) for k, d in OPT_DEFAULTS.items()}


def ra_cap_for(args) -> float:
    """Upper limit of the log-uniform Ra draw.

    Only the LIMIT changes -- draw_Ra_loguniform still consumes exactly one
    uniform, so the RNG stream layout is identical to the released generator's
    and --ra_cap off reproduces it.

    Unlike 2D there is no wall-dial branch: the 3D generator makes the four
    non-active walls permanently adiabatic, so the conducting-wall bifurcation
    the 2D cap guarded against has no 3D analogue.  What binds here is
    RESOLUTION.
    """
    if str(RA_CAP) == "off":
        return float(args.Ra_max)
    return float(min(float(args.Ra_max), float(args.ra_hard_ceiling)))


def newton_tols(member: str, Ra: float):
    """(atol, rtol) for one member at this Ra."""
    if str(NEWTON_MODE) == "released":
        a = float(ATOL_RELEASED[member])
        return a, a
    if member == "comp":
        atol = float(ATOL_C_REF) * (1.0e4 / float(Ra))
    else:
        atol = float(ATOL_B_REF) * (float(Ra) / 1.0e4) / _bouss_res_scale(Ra)
    return float(atol) * float(ATOL_SCALE), float(RTOL_FIXED)


def dt_symbol(msh, dt):
    """dt as it appears in the weak form.

    In "fixed" mode this is the PYTHON FLOAT the released generator used, so the
    form is textually and numerically identical and FFCx generates the same
    kernel.  Only "steady" mode, which must change dt between steps, promotes it
    to a fem.Constant.
    """
    if str(STOPPING) == "fixed":
        return dt
    return fem.Constant(msh, PETSc.ScalarType(float(dt)))


def _owned(W):
    return int(W.dofmap.index_map.size_local) * int(W.dofmap.index_map_bs)


def _sub_dofs(W, nsub):
    out = []
    for i in range(nsub):
        _, d = W.sub(i).collapse()
        out.append(np.asarray(d, dtype=np.int64))
    return out


def _rel_change(a, b, dofs, n_owned, demean=False):
    """||a-b||/||b|| on one sub-field, owned dofs only, reduced over ranks."""
    d = dofs[dofs < int(n_owned)]
    x, y = a[d], b[d]
    if demean:
        sx = comm.allreduce(float(x.sum()), op=MPI.SUM)
        sy = comm.allreduce(float(y.sum()), op=MPI.SUM)
        n = comm.allreduce(int(x.size), op=MPI.SUM)
        if n > 0:
            x = x - sx / n
            y = y - sy / n
    num = comm.allreduce(float(np.dot(x - y, x - y)), op=MPI.SUM)
    den = comm.allreduce(float(np.dot(y, y)), op=MPI.SUM)
    if den < 1e-300:
        den = 1.0
    return float(np.sqrt(num / den))


def _res_norm(prob, w):
    """||F(w)|| assembled from scratch, with the Dirichlet rows set exactly as
    NewtonSolver does.  This is a measurement OF THE STATE; it does not consult
    the marching loop, its counters, or its convergence flag."""
    b = create_vector(prob.L)
    try:
        prob.F(w.vector, b)
        return float(b.norm())
    finally:
        b.destroy()


def _minmax(arr, n_owned, dofs):
    d = dofs[dofs < int(n_owned)]
    v = arr[d]
    lo = comm.allreduce(float(v.min()) if v.size else float("inf"), op=MPI.MIN)
    hi = comm.allreduce(float(v.max()) if v.size else float("-inf"), op=MPI.MAX)
    return lo, hi


def _last_advanced(hist_rel, hist_its):
    """The last per-step change on a step that ACTUALLY advanced the state.

    A zero-Newton-iteration step contributes r = 0 by construction, so
    hist_rel[-1] is not the achieved tolerance whenever the run ended on one.
    """
    for rr, it in zip(reversed(hist_rel), reversed(hist_its)):
        if int(it) > 0:
            return float(rr)
    return None


def _zero_step_ok(hist_rel, hist_its, zero_accept):
    """Was a zero-Newton-iteration step a genuine steady exit?

    A zero-iteration step leaves the state untouched, so its per-step change is
    EXACTLY zero whatever the state is worth.  The discriminator: the accepted
    steps BEFORE it must have been decaying.
    """
    pre = [r for r, it in zip(hist_rel[:-1], hist_its[:-1]) if int(it) > 0]
    if not pre:
        return False, ("the very first step took zero Newton iterations: the state "
                       "was never advanced")
    tail = pre[-4:]
    if len(tail) < 3:
        return False, f"only {len(tail)} advanced steps before the zero-iteration step"
    if not all(tail[i] <= tail[i - 1] for i in range(1, len(tail))):
        return False, ("the per-step change was not monotonically decaying before the "
                       f"zero-iteration step: {['%.3e' % x for x in tail]}")
    if not (tail[-1] < 0.1 * tail[0]):
        return False, ("the per-step change had not decayed by 10x over its last "
                       f"{len(tail)} steps: {['%.3e' % x for x in tail]}")
    if not (tail[-1] < float(zero_accept)):
        return False, (f"the last advanced step still changed by {tail[-1]:.3e} "
                       f">= {float(zero_accept):.1e}")
    return True, f"decayed cleanly to {tail[-1]:.3e} before the zero-iteration step"


def march(msh, W, solver, prob, w, w0, dt0, dt_sym, Tfinal, member, nsub,
          atol, rtol, Ra=None, Ma=None, rebuild=None):
    """Advance the solution and RECORD what was actually achieved.

    "fixed"  : the released march -- int(round(Tfinal/dt0)) steps at dt0.
    "steady" : march until the per-step relative change of the non-pressure
               sub-fields falls below STEADY["tol"], with dt free to grow.

    Returns bool ok; the full record lands in MARCH_INFO[member], so no call
    site's signature changes.  In both members the PRESSURE is the last
    sub-field (comp: u, e, rho, p; bouss: u, T, p), so the per-step criterion
    runs over subs 0..nsub-2 and the pressure is reported separately with its
    mean removed.
    """
    t_wall = time.time()
    info = {
        "member": str(member), "stopping": str(STOPPING),
        "newton_mode": str(NEWTON_MODE),
        "atol": float(atol), "rtol": float(rtol),
        "Ra": (None if Ra is None else float(Ra)),
        "Ma": (None if Ma is None else float(Ma)),
        "res_initial": _res_norm(prob, w),
    }
    n_owned = _owned(W)
    dofs = _sub_dofs(W, nsub)

    if str(STOPPING) == "fixed":
        nsteps = int(round(Tfinal / dt0))
        local_ok = True
        for _ in range(nsteps):
            _, ok = solver.solve(w)
            if not ok:
                local_ok = False
                break
            w0.x.array[:] = w.x.array
        ok = bool(comm.allreduce(local_ok, op=MPI.LAND))
        info.update(status=("fixed_done" if ok else "newton_failed"),
                    steps=int(nsteps), t_final=float(Tfinal),
                    dt_final=float(dt0), dt_max_used=float(dt0),
                    retries=0, zero_it_steps=None, guard_fired=0,
                    rel_change_final=None, rel_change_p_final=None)
    else:
        cfg = STEADY
        tol = float(cfg["tol"])
        dt = dt_start(member, Ra, dt0, cfg)
        dt_first = dt
        dt_max = float(cfg["dt_max_c"] if member == "comp" else cfg["dt_max_b"])
        t_max = float(cfg["t_max_c"] if member == "comp" else cfg["t_max_b"])
        atol_cur = float(atol)
        atol_min = float(cfg.get("floor_safety", ATOL_FLOOR_SAFETY)) * atol_floor(
            member, Ra if Ra else 1.0e4,
            int(W.dofmap.index_map.size_global * W.dofmap.index_map_bs))
        t = 0.0
        step = 0
        retries = 0
        zero_it_steps = 0
        tightenings = 0
        atol_hist = []          # compfix: atol levels Newton has met
        atol_reverts = 0
        tighten_blocked = False
        maxit_full = None
        guard_fired = 0
        guard_reason = None
        relax = 1.0
        hist_rel, hist_its, hist_dt = [], [], []
        r = float("nan")
        r_p = float("nan")
        status = "max_steps"
        prev = w0.x.array.copy()
        # ---- v5_opt lever state (inert when the levers are off) ------------
        lag_ctl = getattr(prob, "_lag_ctl", None)
        pred_on = _opt_on("predictor", member)
        ladder_on = _opt_on("ladder", member)
        growth_eff = float(cfg["growth"])
        if member == "bouss" and float(OPT["growth_b"]) > 0.0:
            growth_eff = float(OPT["growth_b"])
        prev2 = None
        dt_prev = None
        pred_used = False
        pred_steps = 0
        pred_fallbacks = 0
        lag_retries = 0
        fail_streak = 0
        bt_mode = False
        bt_solves = 0
        cont_rounds = 0
        cont_steps_total = 0
        try:                       # let a failure come back as ok=False
            solver.error_on_nonconvergence = False
        except Exception:
            pass

        def _attempt():
            """One Newton solve of the current step from w's current content.
            bt_mode (ladder rung 2) routes through the backtracking Newton."""
            if bt_mode:
                i_, o_ = _bt_newton(prob, w, atol_cur, max_it=50)
                mprint(f"    [{member}] backtracking Newton at dt={dt:.4g}: "
                       f"its={i_} ok={o_}")
            else:
                try:
                    i_, o_ = solver.solve(w)
                except Exception as exc:            # PETSc / Newton blow-up
                    i_, o_ = -1, False
                    mprint(f"    [{member}] Newton exception at t={t:.6g} dt={dt:.4g}: {exc!r}")
            o_ = bool(comm.allreduce(bool(o_), op=MPI.LAND))
            f_ = bool(comm.allreduce(bool(np.all(np.isfinite(w.x.array))), op=MPI.LAND))
            return int(i_), bool(o_ and f_)

        while step < int(cfg["max_steps"]) and t < t_max:
            if not isinstance(dt_sym, float):
                dt_sym.value = dt
            if lag_ctl is not None:
                lag_ctl.begin_step()
            pred_used = False
            if pred_on and prev2 is not None and hist_its and not bt_mode:
                fac = 1.0
                if str(OPT["predictor_mode"]) == "extrap_dt" and dt_prev:
                    fac = float(dt) / float(dt_prev)
                w.x.array[:] = prev + fac * (prev - prev2)
                w.x.scatter_forward()
                pred_used = True
            its, okf = _attempt()
            if bt_mode:
                bt_solves += 1
            if pred_used and ((not okf) or int(its) <= 0):
                # predictor guard: a step that failed from the extrapolated
                # guess -- or "converged" there in 0 iterations, which would
                # break the zero-iteration guard's untouched-state invariant --
                # is retried once from w^n at the same dt.
                pred_fallbacks += 1
                w.x.array[:] = prev
                w.x.scatter_forward()
                if lag_ctl is not None:
                    lag_ctl.begin_step()
                its, okf = _attempt()
            elif pred_used:
                pred_steps += 1
            if (not okf) and lag_ctl is not None and lag_ctl.lag_used:
                # the 3D-accepted lag recipe: restore, refresh the Jacobian,
                # retry the same step once before it counts as a failure.
                lag_retries += 1
                w.x.array[:] = prev
                w.x.scatter_forward()
                lag_ctl.force_fresh()
                lag_ctl.begin_step()
                its, okf = _attempt()
            if lag_ctl is not None:
                lag_ctl.end_step(its, okf)
            if not okf:
                w.x.array[:] = prev
                w.x.scatter_forward()
                if (int(cfg.get("tighten_revert", 0)) and atol_hist
                        and not tighten_blocked):
                    # compfix: the tightened atol, not the physics, is the
                    # likely obstacle -- restore the last level Newton met,
                    # refuse further tightening, and let the zero-iteration
                    # guard certify the exit by its decay history.  The
                    # state was restored above; dt is NOT halved and no
                    # retry is charged, so the false_steady trap and the
                    # dt-halving death spiral both stay closed.
                    atol_cur = float(atol_hist[-1])
                    solver.atol = atol_cur
                    if maxit_full is not None:
                        solver.max_it = int(maxit_full)
                    tighten_blocked = True
                    atol_reverts += 1
                    if lag_ctl is not None:
                        lag_ctl.force_fresh()
                    mprint(f"    [{member}] Newton failed at tightened "
                           f"atol: reverting to {atol_cur:.3e} and "
                           f"blocking further tightening")
                    continue
                retries += 1
                if not ladder_on:
                    dt *= 0.5
                    # after a few halvings, damp Newton as well before giving up
                    if retries % 4 == 0 and relax > 0.2:
                        relax = max(0.2, relax * 0.5)
                        solver.relaxation_parameter = relax
                        # NOTE: 2D's failure_map_cell.py also multiplied dt by 8
                        # here, on the grounds that a damped Newton can afford a
                        # larger step.  Combined with the halving above that lets
                        # dt fall by only 2x per FOUR retries, so the ladder
                        # never reaches a small step.  v5 halves monotonically.
                    if dt < float(cfg["dt_min"]) or retries > int(cfg["max_retries"]):
                        status = "newton_failed"
                        break
                    continue
                # ---- v5_opt robustness ladder (reached ONLY on a failure) ---
                # No relaxation ratchet: the production ratchet is monotone
                # within a failure cascade and only recovers on success; once
                # relax <= 0.25 the damped Newton's linear rate makes max_it
                # unreachable at the scale-aware atol, so every further retry
                # fails REGARDLESS of dt (the 2D id-1231 death spiral,
                # results/c3/driver_opt/dev2d.md S5).
                fail_streak += 1
                if retries > 3 * int(cfg["max_retries"]):
                    status = "newton_failed"
                    break
                if fail_streak <= int(OPT["ladder_bt_after"]):
                    # rung 1: halve dt + refresh the Jacobian
                    dt *= 0.5
                    if lag_ctl is not None:
                        lag_ctl.force_fresh()
                    if dt < float(cfg["dt_min"]):
                        status = "newton_failed"
                        break
                    continue
                if not bt_mode:
                    # rung 2: switch the line search to backtracking; retry the
                    # step at the SAME dt first
                    bt_mode = True
                    mprint(f"    [{member}] ladder rung 2: backtracking line "
                           f"search engaged at dt={dt:.4g} "
                           f"(fail_streak={fail_streak})")
                    continue
                if fail_streak <= int(OPT["ladder_cont_after"]):
                    dt *= 0.5
                    if dt < float(cfg["dt_min"]):
                        status = "newton_failed"
                        break
                    continue
                # rung 3: short Rayleigh continuation from the current state
                if rebuild is None or cont_rounds >= int(OPT["ladder_max_rounds"]):
                    status = "newton_failed"
                    break
                cont_rounds += 1
                Ra_lo = float(Ra) * float(OPT["ladder_ra_factor"])
                mprint(f"    [{member}] ladder rung 3 (round {cont_rounds}): "
                       f"Ra continuation {Ra:.6g} -> {Ra_lo:.6g} at t={t:.6g}")
                prob_lo, solver_lo = rebuild(Ra_lo)
                try:
                    solver_lo.error_on_nonconvergence = False
                except Exception:
                    pass
                dt_c = max(dt, float(dt_first))
                n_ok = 0
                while n_ok < int(OPT["ladder_cont_steps"]):
                    if not isinstance(dt_sym, float):
                        dt_sym.value = dt_c
                    try:
                        its_c, ok_c = solver_lo.solve(w)
                    except Exception as exc:
                        its_c, ok_c = -1, False
                        mprint(f"    [{member}] continuation Newton exception: {exc!r}")
                    ok_c = bool(comm.allreduce(bool(ok_c), op=MPI.LAND))
                    fin_c = bool(comm.allreduce(bool(np.all(np.isfinite(w.x.array))), op=MPI.LAND))
                    if (not ok_c) or (not fin_c):
                        w.x.array[:] = prev
                        w.x.scatter_forward()
                        dt_c *= 0.5
                        retries += 1
                        if dt_c < float(cfg["dt_min"]) or retries > 3 * int(cfg["max_retries"]):
                            break
                        continue
                    n_ok += 1
                    cont_steps_total += 1
                    cur_c = w.x.array.copy()
                    r_c = max(_rel_change(cur_c, prev, dofs[i], n_owned) for i in range(nsub - 1))
                    w0.x.array[:] = cur_c
                    w0.x.scatter_forward()
                    prev = cur_c
                    if int(its_c) <= 3:
                        dt_c = min(dt_c * growth_eff, dt_max)
                    if r_c < 1.0e-3:
                        break
                mprint(f"    [{member}] continuation done ({n_ok} steps at "
                       f"Ra={Ra_lo:.6g}); stepping back up to Ra={Ra:.6g}")
                prev2 = None
                dt_prev = None
                dt = dt_c
                fail_streak = 0
                bt_mode = False
                if lag_ctl is not None:
                    lag_ctl.force_fresh()
                continue
            cur = w.x.array.copy()
            r = max(_rel_change(cur, prev, dofs[i], n_owned) for i in range(nsub - 1))
            r_p = _rel_change(cur, prev, dofs[nsub - 1], n_owned, demean=True)
            t += dt
            step += 1
            hist_rel.append(float(r)); hist_its.append(int(its)); hist_dt.append(float(dt))
            w0.x.array[:] = cur
            w0.x.scatter_forward()
            prev2 = prev
            dt_prev = dt
            prev = cur
            fail_streak = 0
            bt_mode = False
            if int(its) <= 0:
                # THE ZERO-ITERATION TRAP.  Newton did not touch the state, so r
                # is identically 0 and carries no information about it: it only
                # says the steady residual is already below atol.  Caught firing
                # in the RELEASED 3D generator -- 180 of 200 march steps at
                # Ra = 1e3 (audit S2.3).
                zero_it_steps += 1
                if int(cfg["zero_guard"]):
                    guard_fired = 1
                    adv = _last_advanced(hist_rel, hist_its)
                    # If the per-step change has NOT yet reached the target, the
                    # obstacle is atol, not the physics: tighten it (never below
                    # ATOL_FLOOR_SAFETY x the measured round-off floor) and march
                    # on.  Only when there is no room left do we fall back to
                    # certifying the exit by its decay history.
                    _tmax = int(cfg.get("tighten_max", ATOL_TIGHTEN_MAX))
                    _next = atol_cur * float(ATOL_TIGHTEN_FACTOR)
                    if int(cfg.get("tighten_clip", 0)):
                        # compfix: the last step lands ON the floor guard
                        # instead of being refused for crossing it.
                        _room = atol_cur > atol_min * (1.0 + 1e-9)
                        _next = max(_next, atol_min)
                    else:
                        _room = _next >= atol_min
                    if ((adv is None or adv >= tol)
                            and not tighten_blocked
                            and tightenings < _tmax and _room):
                        atol_hist.append(float(atol_cur))
                        atol_cur = float(_next)
                        solver.atol = atol_cur
                        if int(cfg.get("tighten_maxit", 0)) > 0:
                            # compfix: bound the factorisations an
                            # unreachable tolerance can burn before the
                            # revert guard fires.
                            if maxit_full is None:
                                maxit_full = int(getattr(solver, "max_it", 50))
                            solver.max_it = int(cfg["tighten_maxit"])
                        tightenings += 1
                        mprint(f"    [{member}] zero-iteration step at rel={adv}: "
                               f"tightening atol to {atol_cur:.3e} "
                               f"(floor guard {atol_min:.3e}) and continuing")
                        continue
                    good, guard_reason = _zero_step_ok(hist_rel, hist_its,
                                                       cfg["zero_accept"])
                    status = "steady_zero_it_verified" if good else "false_steady"
                    break
            if r < tol:
                status = "steady"
                break
            if int(its) <= 3:
                dt = min(dt * growth_eff, dt_max)
                if relax < 1.0:
                    relax = min(1.0, relax * 1.5)
                    solver.relaxation_parameter = relax
        ok = status.startswith("steady")
        achieved = _last_advanced(hist_rel, hist_its)
        # loop_status is what the MARCHING LOOP concluded; status may still be
        # overridden below by a measurement of the final state.
        info["loop_status"] = status
        info.update(status=status, steps=int(step), t_final=float(t),
                    dt_start=float(dt_first), dt_final=float(dt),
                    dt_max_used=(max(hist_dt) if hist_dt else float(dt0)),
                    retries=int(retries), zero_it_steps=int(zero_it_steps),
                    atol_tightenings=int(tightenings), atol_final=float(atol_cur),
                    atol_floor_guard=float(atol_min), relaxation_final=float(relax),
                    atol_reverts=int(atol_reverts),
                    tighten_blocked=bool(tighten_blocked),
                    floor_safety=float(cfg.get("floor_safety", ATOL_FLOOR_SAFETY)),
                    guard_fired=int(guard_fired), guard_reason=guard_reason,
                    rel_change_final=(float(hist_rel[-1]) if hist_rel else None),
                    rel_change_p_final=(None if not hist_rel else float(r_p)),
                    # THE ACHIEVED TOLERANCE: the last per-step change on a step
                    # that actually advanced the state.  On a zero-iteration exit
                    # rel_change_final is 0 by construction and means nothing.
                    achieved_rel_change=(None if achieved is None else float(achieved)),
                    met_steady_tol=bool(achieved is not None and achieved < tol),
                    steady_tol=float(tol),
                    rel_tail=[float(x) for x in hist_rel[-8:]],
                    its_tail=[int(x) for x in hist_its[-8:]],
                    dt_tail=[float(x) for x in hist_dt[-8:]],
                    newton_its_total=int(sum(x for x in hist_its if x > 0)))
        info["opt"] = dict(
            lag=str(OPT["lag"]),
            lag_ra_max=float(OPT["lag_ra_max"]),
            lag_active=bool(lag_ctl is not None),
            lag_factor_count=(None if lag_ctl is None else int(lag_ctl.factor_count)),
            lag_skip_count=(None if lag_ctl is None else int(lag_ctl.skip_count)),
            lag_retries=int(lag_retries),
            predictor=(str(OPT["predictor"]) if pred_on else "off"),
            predictor_mode=str(OPT["predictor_mode"]),
            pred_steps=int(pred_steps), pred_fallbacks=int(pred_fallbacks),
            growth_used=float(growth_eff),
            ladder=bool(ladder_on), bt_solves=int(bt_solves),
            cont_rounds=int(cont_rounds), cont_steps_total=int(cont_steps_total),
        )

    # --- measurements OF THE FINAL STATE, not of the loop --------------------
    # Measure at the ORIGINAL dt: apply_lifting carries the Jacobian's M/dt
    # block, so a residual assembled at the tiny dt a failed retry ladder ends on
    # is inflated by 1/dt and is not comparable with res_initial.
    if not isinstance(dt_sym, float):
        dt_sym.value = float(dt0)
    info["res_final"] = _res_norm(prob, w)
    info["res_ratio"] = (info["res_final"] / info["res_initial"]
                         if info["res_initial"] > 0 else float("nan"))
    u_lo, u_hi = _minmax(w.x.array, n_owned, dofs[0])
    info["u_absmax"] = float(max(abs(u_lo), abs(u_hi)))
    info["field1_range"] = list(_minmax(w.x.array, n_owned, dofs[1]))
    if member == "comp":
        rho_lo, rho_hi = _minmax(w.x.array, n_owned, dofs[2])
        info["rho_range"] = [float(rho_lo), float(rho_hi)]
    info["wall_s"] = float(time.time() - t_wall)

    if str(STOPPING) != "fixed" and ok:
        # Two state-level rejections.  These are measurements OF THE FINAL STATE
        # and can overrule the loop.
        if not (info["res_final"] < info["res_initial"]):
            info["status"] = "false_steady_residual"
            info["guard_reason"] = (
                f"the assembled residual did not fall: {info['res_final']:.3e} "
                f">= {info['res_initial']:.3e} at the initial state")
            info["guard_fired"] = 1
            ok = False
        elif member == "comp" and info.get("rho_range", [1.0])[0] <= 0.0:
            info["status"] = "unphysical"
            info["guard_reason"] = f"minimum density {info['rho_range'][0]:.4g} <= 0"
            ok = False

    info["ok"] = bool(ok)
    MARCH_INFO[str(member)] = info
    mprint(f"    [{member}] {info['status']}: steps={info.get('steps')} "
           f"t={info.get('t_final')} achieved_rel={info.get('achieved_rel_change')} "
           f"(target {info.get('steady_tol')}, met={info.get('met_steady_tol')}) "
           f"atol={info['atol']:.3e}->{info.get('atol_final', info['atol']):.3e} "
           f"res {info['res_initial']:.3e} -> {info['res_final']:.3e} "
           f"({info['wall_s']:.1f} s)")
    return bool(ok)


def solve_comp_3d(msh, W, w, w0, bcs, Ra, Ma, Tfinal, dt,
                  T_init: float = 1.0, dT: float = 1.2):
    # v5 fix 7: Fr^2 = dT/T_init identically in this non-dimensionalisation, so
    # the released literal 1.095 is right only at dT = 1.2 (and even there gives
    # Ra_eff/Ra = 1.000813).  --fr_mode literal restores it exactly.
    Fr, Pr, gamma = fr_value(T_init, dT, FR_MODE), 0.71, 1.4
    dxm = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 4})

    w.x.array[:] = w0.x.array
    u, e, rho, p = ufl.split(w)
    u0, e0, rho0, p0 = ufl.split(w0)
    v, we, wr, q = ufl.TestFunctions(W)

    dt_v = dt_symbol(msh, dt)      # the Python float itself in "fixed" mode
    rho_t = (rho - rho0) / dt_v
    rhoU_t = (rho * u - rho0 * u0) / dt_v
    alpha_ke = 0.5 * gamma * (gamma - 1) * (Ma ** 2)
    E = e + alpha_ke * ufl.dot(u, u)
    E0 = e0 + alpha_ke * ufl.dot(u0, u0)
    rhoE_t = (rho * E - rho0 * E0) / dt_v
    g = fem.Constant(msh, np.array([0.0, -1.0, 0.0], dtype=np.float64))

    sigma = (ufl.nabla_grad(u) + ufl.nabla_grad(u).T - (2.0 / 3.0) * ufl.div(u) * ufl.Identity(3))
    P_work = (gamma - 1) * (gamma * (Ma ** 2) * p + 1.0)

    def _build(Ra_val):
        """Weak form + Newton solver at Rayleigh number Ra_val.  Everything
        else (spaces, ICs, BCs, Ma, the dt Constant) is shared, so the
        ladder's continuation rung solves the same problem at reduced Ra.
        _build(Ra) is the production construction."""
        Re = (Ra_val / Pr) ** 0.5

        F = (rho_t * q * dxm + ufl.dot(ufl.div(rho * u), q) * dxm + ufl.dot(rhoU_t, v) * dxm
            + ufl.dot(ufl.div(ufl.outer(rho * u, u)), v) * dxm - p * ufl.div(v) * dxm
            + (1 / Re) * ufl.inner(sigma, ufl.nabla_grad(v)) * dxm - (1.0 / (Fr ** 2)) * ufl.dot(rho * g, v) * dxm
            + ufl.dot(rhoE_t, we) * dxm + ufl.dot(ufl.div(rho * E * u), we) * dxm
            + (gamma / (Re * Pr)) * ufl.dot(ufl.grad(e), ufl.grad(we)) * dxm - ufl.dot(P_work * u, ufl.grad(we)) * dxm
            + (gamma * (gamma - 1) * (Ma ** 2) / Re) * ufl.inner(ufl.dot(sigma, u), ufl.grad(we)) * dxm
            - (gamma * (gamma - 1) * (Ma ** 2) / (Fr ** 2)) * ufl.dot(rho * g, u) * we * dxm
            + ((gamma * (Ma ** 2) * p + 1.0) - rho * e) * wr * dxm)

        prob = _mk_problem(F, w, bcs, ufl.derivative(F, w), "comp", Ra)
        snes = NewtonSolver(msh.comm, prob)

        # Prevent MPI deadlocks if one rank fails
        _atol, _rtol = newton_tols("comp", Ra)
        snes.atol, snes.rtol, snes.max_it, snes.report = _atol, _rtol, 50, False
        snes.convergence_criterion = "residual"    # dolfinx default, stated explicitly
        snes.error_on_nonconvergence = False

        ksp = snes.krylov_solver
        opts = PETSc.Options()
        opts[f"{ksp.getOptionsPrefix()}ksp_type"] = "preonly"
        opts[f"{ksp.getOptionsPrefix()}pc_type"] = "lu"
        opts[f"{ksp.getOptionsPrefix()}pc_factor_mat_solver_type"] = "mumps"
        ksp.setFromOptions()
        return prob, snes, _atol, _rtol

    prob, snes, _atol, _rtol = _build(Ra)

    return march(msh, W, snes, prob, w, w0, dt, dt_v, Tfinal,
                 member="comp", nsub=4, atol=_atol, rtol=_rtol, Ra=Ra, Ma=Ma,
                 rebuild=(lambda Ra_val: _build(Ra_val)[:2]))

def solve_bq_3d(msh, W, w, w0, bcs, Ra, Tfinal, dt,
                T_init: float = 1.0, dT: float = 1.2):
    Pr = 0.71
    if str(NEWTON_SEED) == "w0":
        # v5 fix 8.  solve_comp_3d does exactly this on entry (`:318`);
        # solve_bq_3d did not, so every Boussinesq step started Newton from the
        # ZERO vector -- T = 0, not T = T_init -- while the walls impose
        # T in [0.4, 1.6].  An accidental control that removed the seed from the
        # COMPRESSIBLE member diverged to max|u| = 1.7e24 in 50 iterations at
        # Ra = 1e3 where the seeded run converged in 4 (audit "Extra 7a").
        w.x.array[:] = w0.x.array
        w.x.scatter_forward()
    dxm = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 4})
    u, T, p = ufl.split(w)
    u0, T0, p0 = ufl.split(w0)
    v, th, q = ufl.TestFunctions(W)
    
    dt_v = dt_symbol(msh, dt)      # the Python float itself in "fixed" mode
    def _coeffs(Ra_val):
        """(viscous, buoyancy, conduction, time factor) of the Boussinesq residual at Ra_val in the chosen scaling."""
        if str(BOUSS_SCALING) == "freefall":
            k_ff = float(np.sqrt(float(Ra_val) * Pr))          # U_ff / U_B
            return Pr / k_ff, 1.0, 1.0 / k_ff, k_ff             # sqrt(Pr/Ra), 1, 1/sqrt(Ra Pr); dt_ff = k_ff * dt_B
        if str(BOUSS_SCALING) == "diffusive":
            return Pr, Pr * float(Ra_val), 1.0, 1.0
        raise ValueError(f"unknown BOUSS_SCALING {BOUSS_SCALING!r} (use 'freefall' or 'diffusive')")
    gB = fem.Constant(msh, np.array([0.0, -1.0, 0.0], dtype=np.float64))

    # ---- v5 fix 1: THE BUOYANCY TERM -------------------------------------
    # legacy : Pr*Ra*T.  T is non-dimensionalised on T_init, so T = 1 + dT*theta
    # with theta in [-1/2, 1/2].  The uniform part Pr*Ra is a gradient and is
    # absorbed by the pressure, leaving Pr*(Ra*dT)*theta -- i.e. the member runs
    # at Ra_eff = dT = 1.2 times the Ra it is labelled with.  Confirmed to six
    # significant figures at Ra = 1e3/1e4/1e5/1e6: the released form at Ra and
    # the shifted form at 1.2*Ra give identical Nusselt numbers
    # (1.09638 / 2.17353 / 4.38675 / 7.40188), on the FE facet integral and on
    # the 24^3 storage grid alike (audit S2.1).
    # shifted: Pr*Ra*(T - T_init)/dT = Pr*Ra*theta  ->  Ra_eff = Ra.
    if str(BUOYANCY) == "legacy":
        T_buoy = T
    elif str(BUOYANCY) == "shifted":
        T_buoy = (T - float(T_init)) / float(dT)
    else:
        raise ValueError(f"unknown --buoyancy {BUOYANCY!r} (use 'legacy' or 'shifted')")

    def _build(Ra_val):
        """Weak form + Newton solver at Rayleigh number Ra_val (see
        solve_comp_3d._build).  _build(Ra) is the production construction."""
        c_visc, c_buoy, c_cond, t_fac = _coeffs(Ra_val)
        ut, Tt = (u - u0) / (dt_v * t_fac), (T - T0) / (dt_v * t_fac)
        F = (ufl.div(u) * q * dxm + ufl.dot(ut, v) * dxm + ufl.dot(ufl.dot(ufl.grad(u), u), v) * dxm
            + c_visc * ufl.inner(ufl.grad(u), ufl.grad(v)) * dxm + p * ufl.div(v) * dxm
            + ufl.dot(c_buoy * T_buoy * gB, v) * dxm + ufl.dot(Tt, th) * dxm
            + c_cond * ufl.dot(ufl.grad(T), ufl.grad(th)) * dxm + ufl.dot(u, ufl.grad(T)) * th * dxm)

        prob = _mk_problem(F, w, bcs, ufl.derivative(F, w), "bouss", Ra)
        newt = NewtonSolver(msh.comm, prob)

        # Prevent MPI deadlocks if one rank fails
        _atol, _rtol = newton_tols("bouss", Ra)
        newt.atol, newt.rtol, newt.max_it, newt.report = _atol, _rtol, 50, False
        newt.convergence_criterion = "residual"    # dolfinx default, stated explicitly
        newt.error_on_nonconvergence = False

        ksp = newt.krylov_solver
        opts = PETSc.Options()
        opts[f"{ksp.getOptionsPrefix()}ksp_type"] = "preonly"
        opts[f"{ksp.getOptionsPrefix()}pc_type"] = "lu"
        opts[f"{ksp.getOptionsPrefix()}pc_factor_mat_solver_type"] = "mumps"
        ksp.setFromOptions()
        return prob, newt, _atol, _rtol

    prob, newt, _atol, _rtol = _build(Ra)

    return march(msh, W, newt, prob, w, w0, dt, dt_v, Tfinal,
                 member="bouss", nsub=3, atol=_atol, rtol=_rtol, Ra=Ra,
                 rebuild=(lambda Ra_val: _build(Ra_val)[:2]))

# ------------------- Saving & 3D/2D Plotting -------------------
def save_and_plot_3d(out_dir, msh, wc, wb, L, res, save_p_raw: int, save_plot: int = 1):
    def get_local_data(w_full, is_comp):
        # We preserve Velocity as P2 here so the saved numpy arrays retain max resolution
        u = w_full.sub(0).collapse()
        Tlike = w_full.sub(1).collapse()
        if is_comp: rho, p = w_full.sub(2).collapse(), w_full.sub(3).collapse()
        else: rho, p = None, w_full.sub(2).collapse()

        ux, uy, uz = u.sub(0).collapse(), u.sub(1).collapse(), u.sub(2).collapse()

        data = {
            "Cux": ux.function_space.tabulate_dof_coordinates()[:, :3], "Uux": ux.x.array,
            "Cuy": uy.function_space.tabulate_dof_coordinates()[:, :3], "Uuy": uy.x.array,
            "Cuz": uz.function_space.tabulate_dof_coordinates()[:, :3], "Uuz": uz.x.array,
            "CT":  Tlike.function_space.tabulate_dof_coordinates()[:, :3], "UT":  Tlike.x.array,
            "Cp":  p.function_space.tabulate_dof_coordinates()[:, :3], "Up":  p.x.array,
        }
        if rho is not None:
            data["Crho"] = rho.function_space.tabulate_dof_coordinates()[:, :3]
            data["Urho"] = rho.x.array
        return data

    # C3 skip_comp: wc is None when the compressible solve was skipped.  The
    # gathers below iterate over data_c_loc.items(), so an empty dict issues no
    # collective for the compressible member -- uniformly on every rank, since
    # skip_comp is a CLI flag with the same value everywhere.
    have_comp = wc is not None
    data_c_loc = get_local_data(wc, is_comp=True) if have_comp else {}
    data_b_loc = get_local_data(wb, is_comp=False)

    data_c_parts = {k: comm.gather(v, root=0) for k, v in data_c_loc.items()}
    data_b_parts = {k: comm.gather(v, root=0) for k, v in data_b_loc.items()}

    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)

        def process_gathered(parts_dict):
            out = {}
            for k, parts in parts_dict.items():
                is_coords = k.startswith("C")
                clean_parts = [p for p in parts if p is not None and getattr(p, "size", 0) > 0]
                if not clean_parts: out[k] = np.empty((0, 3) if is_coords else 0, dtype=float)
                else: out[k] = np.vstack(clean_parts) if is_coords else np.concatenate(clean_parts)
            return out

        data_c = process_gathered(data_c_parts)
        data_b = process_gathered(data_b_parts)

        if have_comp:
            Pcomp_raw = data_c["Up"].copy()
            Pcomp_pert = Pcomp_raw - Pcomp_raw.mean()
            Pcomp_pert01 = minmax01(Pcomp_pert)
            data_c["Up"] = Pcomp_pert01
        Pbq_raw = data_b["Up"].copy()
        Pbq_pert = Pbq_raw - Pbq_raw.mean()
        Pbq_pert01 = minmax01(Pbq_pert)
        data_b["Up"] = Pbq_pert01

        if have_comp:
            np.save(f"{out_dir}/coords_ux_comp.npy", data_c["Cux"]); np.save(f"{out_dir}/ux_comp.npy", data_c["Uux"])
            np.save(f"{out_dir}/coords_uy_comp.npy", data_c["Cuy"]); np.save(f"{out_dir}/uy_comp.npy", data_c["Uuy"])
            np.save(f"{out_dir}/coords_uz_comp.npy", data_c["Cuz"]); np.save(f"{out_dir}/uz_comp.npy", data_c["Uuz"])
            np.save(f"{out_dir}/coords_T_comp.npy",  data_c["CT"]);  np.save(f"{out_dir}/T_comp.npy",  data_c["UT"])
            np.save(f"{out_dir}/coords_p_comp.npy",  data_c["Cp"]);  np.save(f"{out_dir}/p_comp.npy",  Pcomp_pert01)
            np.save(f"{out_dir}/coords_rho_comp.npy", data_c["Crho"]); np.save(f"{out_dir}/rho_comp.npy", data_c["Urho"])

        np.save(f"{out_dir}/coords_ux_bouss.npy", data_b["Cux"]); np.save(f"{out_dir}/ux_bouss.npy", data_b["Uux"])
        np.save(f"{out_dir}/coords_uy_bouss.npy", data_b["Cuy"]); np.save(f"{out_dir}/uy_bouss.npy", data_b["Uuy"])
        np.save(f"{out_dir}/coords_uz_bouss.npy", data_b["Cuz"]); np.save(f"{out_dir}/uz_bouss.npy", data_b["Uuz"])
        np.save(f"{out_dir}/coords_T_bouss.npy",  data_b["CT"]);  np.save(f"{out_dir}/T_bouss.npy",  data_b["UT"])
        np.save(f"{out_dir}/coords_p_bouss.npy",  data_b["Cp"]);  np.save(f"{out_dir}/p_bouss.npy",  Pbq_pert01)

        if int(save_p_raw) == 1:
            # v5 fix 6.  The released generator stores ONLY the per-sample
            # min-max-normalised pressure, which destroys the scale and the
            # offset: 0 of the 1394 shipped sample directories contain any
            # p_*_raw.npy, so no stored 3D state can be put back into a residual
            # and no independent steady-state check of the shipped data is
            # possible.  paper.tex subsec:fno_datasets claims dataset-wide
            # normalisation -- the opposite of the code.
            if have_comp:
                np.save(f"{out_dir}/p_comp_raw.npy", Pcomp_raw)
                np.save(f"{out_dir}/p_comp_pert_raw.npy", Pcomp_pert)
            np.save(f"{out_dir}/p_bouss_raw.npy", Pbq_raw)
            np.save(f"{out_dir}/p_bouss_pert_raw.npy", Pbq_pert)

        if int(save_plot) == 1:
            def filter_midplane_z(coords, values, slice_z=0.5):
                if len(coords) == 0: return np.empty((0,2)), np.empty(0)
                closest_z = coords[np.argmin(np.abs(coords[:, 2] - slice_z)), 2]
                midplane_idxs = np.isclose(coords[:, 2], closest_z, atol=1e-5)
            
                c_slice = coords[midplane_idxs][:, :2]
                v_slice = values[midplane_idxs]
            
                # Remove duplicate coordinates gathered across MPI boundaries.
                _, unq_idx = np.unique(np.round(c_slice, decimals=5), axis=0, return_index=True)
                return c_slice[unq_idx], v_slice[unq_idx]

            f_keys = ["Uux", "Uuy", "Uuz", "UT", "Up"] 
            c_keys = ["Cux", "Cuy", "Cuz", "CT", "Cp"] 

            slices_b = {fk: filter_midplane_z(data_b[ck], data_b[fk], slice_z=0.5 * L) for fk, ck in zip(f_keys, c_keys)}
            slices_c = ({fk: filter_midplane_z(data_c[ck], data_c[fk], slice_z=0.5 * L) for fk, ck in zip(f_keys, c_keys)}
                        if have_comp else None)

            nrow = 4 if have_comp else 2
            fig = plt.figure(figsize=(26, 20 if have_comp else 10), dpi=150, constrained_layout=True)
            sample_name = os.path.basename(out_dir)
            fig.suptitle((f"Paired 3D + 2D Slice Fields Visualization — {sample_name}"
                          if have_comp else
                          f"Boussinesq 3D + 2D Slice Fields — {sample_name}"), fontsize=18)

            fields_all = ["Uux", "Uuy", "Uuz", "UT", "Up"]
            cmaps = ["viridis", "viridis", "viridis", "bwr", "cool"]
            base_titles = ["$u_x$", "$u_y$", "$u_z$", "$T$", "$p$"]

            # Added dynamic s and alpha parameter ingestion
            def plot_3d_sub(ax, c, v, vmin, vmax, title, cmap, L=1.0, s=30, alpha=0.35):
                if len(c) == 0: return
            
                sc = ax.scatter(c[:,0], c[:,1], c[:,2], c=v, cmap=cmap, vmin=vmin, vmax=vmax, s=s, alpha=alpha, edgecolors='none')
            
                cube_corners = np.array([
                    [0, 0, 0], [L, 0, 0], [L, L, 0], [0, L, 0],
                    [0, 0, L], [L, 0, L], [L, L, L], [0, L, L]
                ])
                edges = [[0, 1], [1, 2], [2, 3], [3, 0], 
                         [4, 5], [5, 6], [6, 7], [7, 4],  
                         [0, 4], [1, 5], [2, 6], [3, 7]]  
                for edge in edges:
                    ax.plot3D(*cube_corners[edge].T, 'gray', linewidth=1.5, alpha=0.5)
                
                ax.set_title(title, fontsize=14)
                pad = 0.05 * L
                ax.set_xlim(-pad, L + pad); ax.set_ylim(-pad, L + pad); ax.set_zlim(-pad, L + pad)
                ax.view_init(elev=20, azim=45)
                ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
                ax.grid(False); ax.axis('off')
            
                cb = plt.colorbar(sc, ax=ax, shrink=0.5, pad=0.02)
                cb.ax.tick_params(labelsize=9)

            def plot_2d_slice_sub(ax, c_xy, v, vmin, vmax, title, cmap, L=1.0):
                if len(c_xy) == 0: return None
            
                grid_res = max(100, res * 4) 
                xi = np.linspace(0, L, grid_res)
                yi = np.linspace(0, L, grid_res)
                X, Y = np.meshgrid(xi, yi)
            
                try:
                    Z = griddata(c_xy, v, (X, Y), method='linear')
                    if np.isnan(Z).any():
                        Z_near = griddata(c_xy, v, (X, Y), method='nearest')
                        Z[np.isnan(Z)] = Z_near[np.isnan(Z)]
                except Exception:
                    Z = griddata(c_xy, v, (X, Y), method='nearest')
                
                im = ax.imshow(Z, extent=[0, L, 0, L], origin='lower', cmap=cmap, vmin=vmin, vmax=vmax, aspect='equal')
            
                ax.set_title(title, fontsize=14)
                ax.set_xlim(0, L); ax.set_ylim(0, L)
                ax.grid(False); ax.axis('off')
                return im

            def safe_min(arr): return np.nanmin(arr) if len(arr) > 0 else np.inf
            def safe_max(arr): return np.nanmax(arr) if len(arr) > 0 else -np.inf

            for col in range(5):
                fk = fields_all[col]
                cmap = cmaps[col]
            
                # Since velocity (P2) has ~8x more points than T/p (P1), we scale the scatter size and transparency down 
                # for the first three columns to ensure they visually match the density of the last two.
                is_velocity = col < 3
                plot_s = 5 if is_velocity else 30
                plot_alpha = 0.1 if is_velocity else 0.4
            
                vmin_b = min(safe_min(data_b[fk]), safe_min(slices_b[fk][1]))
                vmax_b = max(safe_max(data_b[fk]), safe_max(slices_b[fk][1]))
                if vmax_b - vmin_b < 1e-12: vmin_b, vmax_b = vmin_b - 0.1, vmax_b + 0.1

                if have_comp:
                    vmin_c = min(safe_min(data_c[fk]), safe_min(slices_c[fk][1]))
                    vmax_c = max(safe_max(data_c[fk]), safe_max(slices_c[fk][1]))
                    if vmax_c - vmin_c < 1e-12: vmin_c, vmax_c = vmin_c - 0.1, vmax_c + 0.1

                # Render Row 1 (3D Boussinesq)
                ax_r1 = fig.add_subplot(nrow, 5, col + 1, projection='3d')
                plot_3d_sub(ax_r1, data_b[c_keys[col]], data_b[fk], vmin_b, vmax_b, "Boussinesq " + base_titles[col], cmap, L=L, s=plot_s, alpha=plot_alpha)
            
                # Render Row 2 (2D Boussinesq)
                ax_r2 = fig.add_subplot(nrow, 5, col + 6)
                plot_2d_slice_sub(ax_r2, slices_b[fk][0], slices_b[fk][1], vmin_b, vmax_b, "Boussinesq " + base_titles[col] + " $(z=0.5)$", cmap, L=L)

                if have_comp:
                    # Render Row 3 (3D Compressible)
                    ax_r3 = fig.add_subplot(4, 5, col + 11, projection='3d')
                    plot_3d_sub(ax_r3, data_c[c_keys[col]], data_c[fk], vmin_c, vmax_c, "Compressible " + base_titles[col], cmap, L=L, s=plot_s, alpha=plot_alpha)

                    # Render Row 4 (2D Compressible)
                    ax_r4 = fig.add_subplot(4, 5, col + 16)
                    plot_2d_slice_sub(ax_r4, slices_c[fk][0], slices_c[fk][1], vmin_c, vmax_c, "Compressible " + base_titles[col] + " $(z=0.5)$", cmap, L=L)

            fig.savefig(f"{out_dir}/" + ("paired_fields_3d_slice_4x5.png" if have_comp
                                         else "bouss_fields_3d_slice_2x5.png"),
                        dpi=200, bbox_inches="tight", facecolor='white')
            plt.close(fig)

    comm.barrier()

# ------------------- Ra/Ma randomization -------------------
def draw_Ra_loguniform(rng, ra_min, ra_max):
    a, b = np.log10(float(ra_min)), np.log10(float(ra_max))
    return float(10.0 ** (a + (b - a) * rng.random()))

def default_powerlaw_Ma(Ra, Ra_ref=1e4, Ma_ref=8.27e-4, expo=0.5):
    return float(Ma_ref * (float(Ra) / float(Ra_ref)) ** float(expo))

def map_Ra_to_Ma(Ra, map_mode, fixed_Ma, Ra_min, Ra_max, Ma_min, Ma_max):
    if fixed_Ma is not None and fixed_Ma > 0: return float(fixed_Ma)
    mode = (map_mode or "loglog").lower()
    Ra = float(Ra)
    if mode == "linear":
        t = float(np.clip((Ra - float(Ra_min)) / (float(Ra_max) - float(Ra_min) + 1e-30), 0.0, 1.0))
        return float(Ma_min + t * (Ma_max - Ma_min))

    lRa, lRa0, lRa1 = np.log10(max(Ra, 1e-300)), np.log10(float(Ra_min)), np.log10(float(Ra_max))
    t = float(np.clip((lRa - lRa0) / (lRa1 - lRa0 + 1e-30), 0.0, 1.0))
    lMa0, lMa1 = np.log10(max(float(Ma_min), 1e-300)), np.log10(max(float(Ma_max), 1e-300))
    return float(10.0 ** (lMa0 + t * (lMa1 - lMa0)))

# ------------------- One sample run -------------------
def warm_comp_ic_3d(msh, Wc, wc0, wb, Ra, T_init, dT):
    # Overwrite the production compressible IC with the converted Boussinesq
    # steady state, MASS-CORRECTED (results/c3/driver_opt/wave2_integrate.md):
    # u_ff = u_B/sqrt(Ra*Pr), e = T_B, rho = c/T_B,
    # p = c*(p_B/(Ra*Pr) + (0.5 - y)/Fr^2) (hydrostatic ramp, rho ~ c).
    # The closed cavity conserves total mass from the IC; the naive L3
    # recipe rho = 1/T_B hands the march a gas ~6-19 % heavier whose
    # steady state is a genuinely different certified attractor (that, not
    # the zero-iteration guard, was the bench_levers.md L3 failure: gate
    # 7.0e-2/1.9e-1 naive -> 5.0e-7/3.0e-8 mass-corrected at Ra 562/1e4).
    # c matches the DISCRETE mass: M1 integrates the P1 interpolant of
    # 1/T_B (the field actually handed to the march), not the smooth
    # expression -- the two differ by O(h^2) ~ 5e-4 at res 12, which alone
    # fails the 1e-6 gate.
    Pr = 0.71
    Fr = float(fr_value(T_init, dT, FR_MODE))
    Fr2 = Fr * Fr
    sc = 1.0 / np.sqrt(float(Ra) * Pr)
    ub = wb.sub(0).collapse()
    Tb = wb.sub(1).collapse()
    pb = wb.sub(2).collapse()
    x = ufl.SpatialCoordinate(msh)
    Vu = Wc.sub(0).collapse()[0]
    Ve = Wc.sub(1).collapse()[0]
    Vr = Wc.sub(2).collapse()[0]
    Vp = Wc.sub(3).collapse()[0]
    r0 = wc0.sub(2).collapse()          # production comp IC density
    M0 = msh.comm.allreduce(fem.assemble_scalar(
        fem.form(r0 * ufl.dx)), op=MPI.SUM)
    rn = fem.Function(Vr)
    rn.interpolate(fem.Expression(
        1.0 / Tb, Vr.element.interpolation_points()))
    M1 = msh.comm.allreduce(fem.assemble_scalar(
        fem.form(rn * ufl.dx)), op=MPI.SUM)
    c = float(M0) / float(M1)
    wc0.sub(0).interpolate(fem.Expression(
        ub * sc, Vu.element.interpolation_points()))
    wc0.sub(1).interpolate(fem.Expression(
        Tb, Ve.element.interpolation_points()))
    wc0.sub(2).interpolate(fem.Expression(
        c / Tb, Vr.element.interpolation_points()))
    wc0.sub(3).interpolate(fem.Expression(
        c * (pb / (float(Ra) * Pr) + (0.5 - x[1]) / Fr2),
        Vp.element.interpolation_points()))
    wc0.x.scatter_forward()
    return c


def run_sample(out_dir, args, idx, attempt, Ra, Ma, seed_bc, wall_cfg):
    MARCH_INFO.clear()
    msh = create_mesh_3d(args.length, args.res)
    Wc, Wb = space_comp_3d(msh), space_bq_3d(msh)
    wc, wc0 = fem.Function(Wc), fem.Function(Wc)
    wb, wb0 = fem.Function(Wb), fem.Function(Wb)

    bcs_c, wc0, meta_bc_c = ICBC_comp_3d(msh, Wc, wc0, args.length, args.T_init, args.dT, seed_bc, wall_cfg)
    bcs_b, wb0, meta_bc_b = ICBC_bq_3d(msh, Wb, wb0, args.length, args.T_init, args.dT, seed_bc, wall_cfg)

    # TIMING START: Solvers
    t_solver_start = time.time()
    
    # C3 skip_comp (the 2D bouss_fixed pattern): Wc/wc/wc0 and ICBC_comp_3d
    # above were built unconditionally, so skipping the compressible SOLVE
    # changes neither the RNG stream (make_voronoi_wall_T_3d seeds its own
    # Generator per wall from seed_bc) nor the Boussinesq BCs; the bitwise
    # RNG-invariance gate (results/c3/v5_3d/bqpilot_build.md) proves the
    # Boussinesq member is unchanged.
    # v5_opt warm start: only in steady mode with the comp member solved.
    _warm = (str(OPT.get("warm", "off")) == "on"
             and int(args.skip_comp) == 0 and str(STOPPING) == "steady")
    if int(args.skip_comp) == 1:
        ok_c = True
    elif _warm:
        ok_b = solve_bq_3d(msh, Wb, wb, wb0, bcs_b, Ra, args.time_bq, args.dt,
                           T_init=args.T_init, dT=args.dT)
        if not ok_b: return False
        warm_comp_ic_3d(msh, Wc, wc0, wb, Ra, args.T_init, args.dT)
        ok_c = solve_comp_3d(msh, Wc, wc, wc0, bcs_c, Ra, Ma, args.time,
                             float(OPT.get("warm_dt0", 1.0)),
                             T_init=args.T_init, dT=args.dT)
    else:
        ok_c = solve_comp_3d(msh, Wc, wc, wc0, bcs_c, Ra, Ma, args.time, args.dt,
                             T_init=args.T_init, dT=args.dT)
    if not ok_c: return False

    if not _warm:
        ok_b = solve_bq_3d(msh, Wb, wb, wb0, bcs_b, Ra, args.time_bq, args.dt,
                           T_init=args.T_init, dT=args.dT)
        if not ok_b: return False
    
    # TIMING END: Solvers
    t_solver_end = time.time()
    if rank == 0:
        mprint(f"      [Timing] Solvers finished in {t_solver_end - t_solver_start:.2f} s")

    if int(args.save_results) == 1:
        # TIMING START: Saving & Plotting
        t_save_start = time.time()
        
        save_and_plot_3d(out_dir, msh,
                         None if int(args.skip_comp) == 1 else wc, wb,
                         args.length, args.res,
                         save_p_raw=args.save_p_raw, save_plot=args.save_plot)

        if rank == 0:
            meta = dict(
                id=int(idx), attempt=int(attempt), seed=int(seed_bc),
                Ra=float(Ra), Ma=float(Ma), res=int(args.res), length=float(args.length),
                dt=float(args.dt), time_comp=float(args.time), time_bq=float(args.time_bq), T_init=float(args.T_init), dT=float(args.dT),
                wall_cfg=wall_cfg,
                bc_comp=meta_bc_c, bc_bouss=meta_bc_b,
                # ---- C3 v5-3D: what the solve ACTUALLY achieved ----------
                march=dict(MARCH_INFO),
                buoyancy=str(args.buoyancy),
                bouss_scaling=str(BOUSS_SCALING),
                wall_rule=str(args.wall_rule),
                wall_split_bias=float(args.wall_split_bias),
                wall_split_bias_max=float(args.wall_split_bias_max),
                wall_split_bias_realized=float(WALL_SPLIT_BIAS),
                blur_guard=str(args.blur_guard),
                fr_mode=str(args.fr_mode),
                fr=float(fr_value(args.T_init, args.dT, args.fr_mode)),
                newton_mode=str(args.newton_mode),
                newton_seed=str(args.newton_seed),
                stopping=str(args.stopping),
                steady_tol=float(args.steady_tol),
                steady_dt_ramp=str(args.steady_dt_ramp),
                ra_cap=str(args.ra_cap),
                ra_cap_used=float(ra_cap_for(args)),
                save_p_raw=int(args.save_p_raw),
                save_plot=int(args.save_plot),
                skip_comp=int(args.skip_comp),
                opt=dict(OPT),
                genData_version="c3-v5-3d",
            )
            with open(os.path.join(out_dir, "meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
                
        # TIMING END: Saving & Plotting
        t_save_end = time.time()
        if rank == 0:
            mprint(f"      [Timing] Saving & plotting finished in {t_save_end - t_save_start:.2f} s")

    return True

# ------------------- Main loop -------------------
def main(args):
    global WALL_SPLIT_BIAS
    apply_cli_settings(args)
    os.makedirs(args.out_root, exist_ok=True)
    if args.Ma_min is None: args.Ma_min = default_powerlaw_Ma(args.Ra_min, args.Ra_ref, args.Ma_ref, args.Ma_expo)
    if args.Ma_max is None: args.Ma_max = default_powerlaw_Ma(args.Ra_max, args.Ra_ref, args.Ma_ref, args.Ma_expo)

    if rank == 0:
        mprint(f"==> out_root={args.out_root} | samples: {args.nsamples}")
        mprint(f"==> 3D box, Ra log-uniform in [{args.Ra_min}, {args.Ra_max}]")
        mprint("==> 4x5 3D+2D Sliced smoothed Field Visualizer enabled.")
        mprint(f"==> BUOYANCY: {args.buoyancy} "
               f"({'Pr*Ra*T (released, Ra_eff=1.2*Ra)' if args.buoyancy == 'legacy' else 'Pr*Ra*(T-T_init)/dT (Ra_eff=Ra)'})")
        mprint(f"==> WALL RULE: {args.wall_rule} | split_bias={args.wall_split_bias} "
               f"| split_bias_max={args.wall_split_bias_max} (spectrum) | blur_guard={args.blur_guard} "
               f"| T_blur_radius={args.T_blur_radius}")
        mprint(f"==> Fr: {args.fr_mode} = {fr_value(args.T_init, args.dT, args.fr_mode):.10g} "
               f"(dT={args.dT}, T_init={args.T_init})")
        mprint(f"==> NEWTON: mode={args.newton_mode} seed={args.newton_seed} "
               f"(comp atol={newton_tols('comp', 1e4)[0]:.3g} at Ra=1e4, "
               f"bouss atol={newton_tols('bouss', 1e4)[0]:.3g} at Ra=1e4, "
               f"rtol={newton_tols('comp', 1e4)[1]:.3g})")
        mprint(f"==> STOPPING: {args.stopping} (steady_tol={args.steady_tol:g}, "
               f"growth={args.steady_growth}, zero_guard={args.steady_zero_guard}, "
               f"dt_ramp={args.steady_dt_ramp})")
        mprint(f"==> Ra CAP: {args.ra_cap} -> draw on "
               f"[{args.Ra_min:g}, {ra_cap_for(args):g}] "
               f"(24^3 resolution ceiling {RA_HARD_CEILING_3D:g})")
        mprint(f"==> save_p_raw={args.save_p_raw} save_plot={args.save_plot} "
               f"skip_comp={args.skip_comp}")
        if int(args.max_tries) > 1:
            mprint(f"==> WARNING: max_tries={args.max_tries} > 1 redraws the seed AND "
                   f"the Rayleigh number on failure, which is what censored the "
                   f"shipped Ra distributions.  v5 defaults to 1.")

    ok_all = True
    for k in range(args.nsamples):
        idx = args.start_id + k
        tag = f"sample_{idx:06d}"
        out_dir = os.path.join(args.out_root, tag)

        if int(args.skip_existing) == 1 and os.path.isdir(out_dir) and looks_complete(out_dir, args.save_p_raw, args.save_plot, args.skip_comp):
            if rank == 0: mprint(f"[skip] {tag} complete")
            continue

        base_seed = int(args.seed0 + 10007 * idx)
        success = False

        for attempt in range(int(args.max_tries)):
            seed_bc = base_seed + int(args.seed_stride) * attempt + 4242
            rng = np.random.default_rng(seed_bc)

            # SPECTRUM RULE: per-sample beta ~ U(0, --wall_split_bias_max),
            # drawn ONCE from the per-sample stream BEFORE the wall-cfg and
            # Ra draws (see draw_split_bias).  At the default 0.0 no draw
            # happens and the stream layout is untouched (bitwise-inert).
            _beta = draw_split_bias(rng, args.wall_split_bias_max)
            if _beta is not None:
                WALL_SPLIT_BIAS = _beta

            wall_cfg, legacy = sample_wall_cfg_3d(rng, args)
            # v5 fix 10: the cap moves only the UPPER LIMIT.
            # draw_Ra_loguniform consumes exactly one uniform either way, so the
            # RNG stream layout is untouched and --ra_cap off reproduces the
            # released draw.
            ra_hi = ra_cap_for(args)
            Ra = draw_Ra_loguniform(rng, args.Ra_min, ra_hi)
            if attempt > 0 and int(args.redraw_Ra_on_retry) == 0:
                Ra = draw_Ra_loguniform(np.random.default_rng(base_seed + 4242), args.Ra_min, ra_hi)
            Ma = map_Ra_to_Ma(Ra, args.map_mode, args.fixed_Ma, args.Ra_min, args.Ra_max, args.Ma_min, args.Ma_max)

            wipe_dir_rank0(out_dir)

            local_success = False
            elapsed_time = 0.0
            
            try:
                start_time = time.time()  
                local_success = run_sample(out_dir, args, idx, attempt, Ra, Ma, seed_bc, wall_cfg)
                elapsed_time = time.time() - start_time  
            except Exception as e:
                local_success = False
                if rank == 0: mprint(f"[WARN] {tag} crashed: {repr(e)}")

            # Ensure ALL MPI ranks know if the run crashed or failed to converge.
            success = comm.allreduce(local_success, op=MPI.LAND)

            comm.barrier()

            if success and (not int(args.save_results) or looks_complete(out_dir, args.save_p_raw, args.save_plot, args.skip_comp)):
                if rank == 0: mprint(f"[OK] {tag} completed successfully in {elapsed_time:.2f} seconds.")
                break

            if rank == 0: mprint(f"[FAIL] {tag} attempt {attempt+1} failed; retrying...")

        if not success:
            ok_all = False
            if rank == 0:
                mprint(f"[ERROR] {tag} failed after {args.max_tries} tries")
                # v5 fix 9: failures are RECORDED, never silently redrawn.  The
                # released driver redraws the seed, the wall configuration AND
                # the Rayleigh number, recording only the survivor's attempt
                # counter; 45-49 % of all draws were discarded that way, which
                # censored the shipped Ra distributions (0 of 120 OOD samples
                # above 5.34e5 against a claimed [1e2, 1e7]; P = 4.9e-16).
                try:
                    rec = dict(id=int(idx), tag=tag, seed=int(seed_bc),
                               Ra=float(Ra), Ma=float(Ma),
                               n_cells=int(wall_cfg["x0"]["n_cells"]),
                               ra_cap_used=float(ra_cap_for(args)),
                               max_tries=int(args.max_tries),
                               march=dict(MARCH_INFO))
                    with open(os.path.join(args.out_root, "failures.jsonl"), "a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                except Exception as exc:
                    mprint(f"[WARN] could not record the failure of {tag}: {exc!r}")

    return ok_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", type=str, default="./dataset_pair_3D")
    ap.add_argument("--nsamples", type=int, default=50)
    ap.add_argument("--start_id", type=int, default=0)
    ap.add_argument("--seed0", type=int, default=17777)
    ap.add_argument("--skip_existing", type=int, default=1)
    ap.add_argument("--length", type=float, default=1.0)
    ap.add_argument("--res", type=int, default=24) 
    ap.add_argument("--time", type=float, default=20.0)
    ap.add_argument("--time_bq", type=float, default=20.0, help="Total time specifically for the Boussinesq solver")
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--T_init", type=float, default=1.0)
    ap.add_argument("--dT", type=float, default=1.2)
    ap.add_argument("--n_cells_x_min", type=int, default=1)
    ap.add_argument("--n_cells_x_max", type=int, default=5)
    ap.add_argument("--T_corr_length_frac", type=float, default=0.15, help="Fraction of unit wall height/width that Nearby Voronoi seeds are spatially correlated over. 0 disables smoothing.")
    ap.add_argument("--T_blur_radius", type=float, default=0.2,
                    help="Blur radius to smooth temperature transitions between "
                         "boundary regions.  v5 default 0.2 -- the value recorded "
                         "in all 1394 shipped meta.json.  The released default "
                         "0.08 makes the +1e-12 weight guard dominate and "
                         "collapses wall temperatures to ~0 on 70.5 % of samples "
                         "(see --blur_guard).")
    ap.add_argument("--Ra_min", type=float, default=1e3)
    ap.add_argument("--Ra_max", type=float, default=1e5,
                    help="v5 default 1e5 (was 1e6): the 24^3 RESOLUTION ceiling. "
                         "The Ma(Ra) law is invariant to this endpoint under "
                         "--map_mode loglog.")
    ap.add_argument("--map_mode", type=str, default="loglog")   
    ap.add_argument("--fixed_Ma", type=float, default=-1.0)     
    ap.add_argument("--Ma_min", type=float, default=None)
    ap.add_argument("--Ma_max", type=float, default=None)
    ap.add_argument("--Ra_ref", type=float, default=1e4)
    ap.add_argument("--Ma_ref", type=float, default=8.27e-4)
    ap.add_argument("--Ma_expo", type=float, default=0.5)
    ap.add_argument("--save_results", type=int, default=1)
    ap.add_argument("--save_p_raw", type=int, default=1,
                    help="v5 default 1: store p_comp_raw.npy / p_bouss_raw.npy "
                         "and their mean-removed variants next to the per-sample "
                         "min-max channels.")
    ap.add_argument("--save_plot", type=int, default=1,
                    help="render the 4x5 panel figure (released behaviour).  0 "
                         "skips it; looks_complete() then stops requiring it.")
    ap.add_argument("--skip_comp", type=int, default=0,
                    help="1: build the compressible spaces, ICs and BCs (every "
                         "RNG draw still executes, so the stream layout is "
                         "untouched) but do not SOLVE the compressible member "
                         "-- the 2D bouss_fixed pattern.  Bitwise no-op for the "
                         "Boussinesq member; gates in "
                         "results/c3/v5_3d/bqpilot_build.md.")
    ap.add_argument("--max_tries", type=int, default=1,
                    help="v5 default 1.  >1 redraws the SEED, the wall dials AND "
                         "the Rayleigh number on failure, which is what censored "
                         "the shipped Ra distributions; failures are appended to "
                         "<out_root>/failures.jsonl instead.")
    ap.add_argument("--seed_stride", type=int, default=1000000)
    ap.add_argument("--redraw_Ra_on_retry", type=int, default=1)

    # ================= C3 v5-3D flags ====================================
    # Every "off" value below restores the shipped code path verbatim; the full
    # released combination is the bitwise control of results/c3/v5_3d/build.md S2.
    ap.add_argument("--buoyancy", type=str, default="shifted",
                    choices=["shifted", "legacy"],
                    help="shifted: Pr*Ra*(T-T_init)/dT (Ra_eff = Ra).  legacy: "
                         "the released Pr*Ra*T, which runs the Boussinesq member "
                         "at Ra_eff = 1.2*Ra.")
    ap.add_argument("--wall_rule", type=str, default="band",
                    choices=["band", "shipped"],
                    help="band: warm wall's cell temperatures from [T0, Tmax], "
                         "cool wall's from [Tmin, T0], warm side chosen per "
                         "sample from an independent rng stream.  shipped: both "
                         "walls i.i.d. over the full band, whose mean split "
                         "averages away as 0.4899/sqrt(n_cells).")
    ap.add_argument("--wall_split_bias", type=float, default=0.0,
                    help="Band-rule split bias beta: warm wall cell temps "
                         "drawn from U(T0 + beta*dT/2, T0 + dT/2), cold wall "
                         "from U(T0 - dT/2, T0 - beta*dT/2).  0.0 (default) "
                         "is bitwise identical to the unpatched band rule.")
    ap.add_argument("--wall_split_bias_max", type=float, default=0.0,
                    help="SPECTRUM RULE: when > 0, each sample draws its own "
                         "split bias beta = rng.uniform(0, this) ONCE from "
                         "the per-sample rng stream, before the wall-cfg and "
                         "Ra draws, and records it in meta.json as "
                         "wall_split_bias_realized.  0.0 (default): no draw, "
                         "rng stream untouched, bitwise identical to the "
                         "probe driver at --wall_split_bias 0.0.  Mutually "
                         "exclusive with a nonzero --wall_split_bias.")
    ap.add_argument("--blur_guard", type=str, default="argmin",
                    choices=["argmin", "released"],
                    help="argmin: where the RBF weight sum underflows, fall back "
                         "to the nearest seed.  released: divide by "
                         "(sum + 1e-12), which collapses the wall temperature to "
                         "~0 at small --T_blur_radius.")
    ap.add_argument("--fr_mode", type=str, default="derived",
                    choices=["derived", "literal"],
                    help="derived: Fr = sqrt(dT/T_init).  literal: the released "
                         "hard-coded 1.095.")

    # ---- Newton tolerance -------------------------------------------------
    ap.add_argument("--newton_mode", type=str, default="scale_aware",
                    choices=["scale_aware", "released"],
                    help="scale_aware: rtol = 0 (dolfinx's relative exit inherits "
                         "b_0 from the previous solve and fires at iteration 0) "
                         "and atol scaled to each member's residual scale.  "
                         "released: 1e-9/1e-9 (comp), 1e-7/1e-7 (bouss).")
    ap.add_argument("--atol_scale", type=float, default=1.0,
                    help="TEST DIAL: multiplies the computed atol.  A large value "
                         "makes the zero-Newton-iteration trap fire on demand.")
    ap.add_argument("--newton_seed", type=str, default="w0",
                    choices=["w0", "zero"],
                    help="w0: seed the Boussinesq Newton solve from the previous "
                         "state, as the compressible one already does.  zero: the "
                         "released behaviour -- every step starts from T = 0.")

    # ---- steady-state stopping -------------------------------------------
    ap.add_argument("--stopping", type=str, default="steady",
                    choices=["steady", "fixed"],
                    help="steady: integrate until the per-step relative change of "
                         "the non-pressure fields falls below --steady_tol with dt "
                         "free to grow.  fixed: the released march, "
                         "int(round(--time / --dt)) steps at --dt.")
    ap.add_argument("--steady_tol", type=float, default=1e-6)
    ap.add_argument("--steady_growth", type=float, default=1.5)
    ap.add_argument("--steady_max_steps", type=int, default=4000)
    ap.add_argument("--steady_max_retries", type=int, default=40)
    ap.add_argument("--steady_dt_min", type=float, default=1e-9)
    ap.add_argument("--steady_dt_max_b", type=float, default=5.0)
    ap.add_argument("--steady_dt_max_c", type=float, default=200.0)
    ap.add_argument("--steady_t_max_b", type=float, default=5.0e3)
    ap.add_argument("--steady_t_max_c", type=float, default=5.0e5)
    ap.add_argument("--steady_zero_guard", type=int, default=1,
                    help="1: a zero-Newton-iteration step never certifies steady "
                         "state on its own (its per-step change is exactly 0 "
                         "because the state was not advanced).  0: the naive rule, "
                         "kept only so the guard can be shown to fire.")
    ap.add_argument("--steady_zero_accept", type=float, default=1e-3,
                    help="largest per-step change a VERIFIED zero-iteration exit "
                         "may have decayed to before it")
    ap.add_argument("--steady_floor_safety", type=float, default=3.0,
                    help="compfix: the zero-iteration guard may tighten atol "
                         "down to this multiple of the MEASURED round-off "
                         "floor (results/c3/v5_3d/build.md S3.5).  30.0 "
                         "reproduces the shipped stopping, which freezes the "
                         "compressible member ~5e-5 from the attractor at "
                         "the res-24 anchor; 3.0 is the verified compfix "
                         "setting.")
    ap.add_argument("--steady_tighten_max", type=int, default=12,
                    help="compfix: max zero-iteration atol tightenings "
                         "(shipped: 4)")
    ap.add_argument("--steady_tighten_clip", type=int, default=1,
                    help="compfix: 1 = the last tightening is clipped ONTO "
                         "the floor guard instead of refused when a full "
                         "10x step would cross it")
    ap.add_argument("--steady_tighten_maxit", type=int, default=8,
                    help="compfix: > 0 = Newton max_it while marching at a "
                         "tightened atol, bounding the factorisations an "
                         "unreachable tolerance can burn before the revert "
                         "guard fires (shipped: 0 = keep 50)")
    ap.add_argument("--steady_tighten_revert", type=int, default=1,
                    help="compfix: 1 = a Newton failure at a tightened atol "
                         "restores the last met level and blocks further "
                         "tightening instead of entering the dt-halving "
                         "retry ladder")
    ap.add_argument("--steady_dt_ramp", type=str, default="freefall",
                    choices=["freefall", "off"],
                    help="freefall: start the Boussinesq march at "
                         "min(--dt, c/sqrt(Ra*Pr)), the buoyant crossing time.  "
                         "off: start at --dt, the released 0.1, which is 270x the "
                         "crossing time at Ra = 2e5 -- where the released march "
                         "was measured to diverge.")
    ap.add_argument("--steady_dt_start_freefall", type=float, default=1.0,
                    help="the c in c/sqrt(Ra*Pr)")

    # ---- Rayleigh cap -----------------------------------------------------
    ap.add_argument("--ra_cap", type=str, default="v5_3d",
                    choices=["v5_3d", "off"],
                    help="v5_3d: clamp the draw at --ra_hard_ceiling, the 24^3 "
                         "resolution wall.  off: draw on the full "
                         "[Ra_min, Ra_max].")
    ap.add_argument("--ra_hard_ceiling", type=float, default=1.0e5,
                    help="1e5 keeps the dataset-carried wall-flux error near 2 %% "
                         "(measured -1.97 %%); 5e5 buys the 5 %% band.")

    # ---- v5_opt Boussinesq levers (3D port of the 2D-accepted set) --------
    # Defaults are ON for the Boussinesq member and OFF for the compressible
    # member (2D gating: results/c3/driver_opt/dev2d.md; 3D port gates:
    # results/c3/driver_opt/port3d.md).  "off"/"-1" everywhere restores the
    # production v5-3D solve path; in --stopping fixed mode the levers are
    # disabled wholesale so the released/bitwise combinations are untouched.
    ap.add_argument("--lag", type=str, default=str(OPT_DEFAULTS["lag"]),
                    choices=["off", "bouss", "comp", "both"],
                    help="frozen-Jacobian modified Newton (the 3D-accepted lagb "
                         "recipe): keep the MUMPS factorisation across time "
                         "steps; refresh when a step needs > --lag_thresh its "
                         "or fails; a failed lagged solve is restored and "
                         "retried once with a fresh Jacobian.")
    ap.add_argument("--lag_thresh", type=int,
                    default=int(OPT_DEFAULTS["lag_thresh"]))
    ap.add_argument("--lag_ra_max", type=float,
                    default=float(OPT_DEFAULTS["lag_ra_max"]),
                    help="lag auto-disables above this Ra: in 2D the frozen "
                         "Jacobian needs > 3 its/step at Ra = 1e6, which blocks "
                         "the dt ramp and cancels the win (dev2d.md).")
    ap.add_argument("--growth_b", type=float,
                    default=float(OPT_DEFAULTS["growth_b"]),
                    help="Boussinesq-ONLY dt growth factor; <= 0 means off "
                         "(use --steady_growth).  The compressible member "
                         "always keeps --steady_growth.")
    ap.add_argument("--predictor", type=str,
                    default=str(OPT_DEFAULTS["predictor"]),
                    choices=["off", "bouss", "comp", "both"],
                    help="Newton initial guess by linear time extrapolation "
                         "2 w^n - w^{n-1}, guarded: falls back to w^n at the "
                         "same dt if the extrapolated solve fails or returns "
                         "0 iterations.")
    ap.add_argument("--predictor_mode", type=str,
                    default=str(OPT_DEFAULTS["predictor_mode"]),
                    choices=["extrap2", "extrap_dt"])
    ap.add_argument("--warm", type=str, default=str(OPT_DEFAULTS["warm"]),
                    choices=["off", "on"],
                    help="march the Boussinesq member first and start the "
                         "compressible march from its converted steady state "
                         "(u_ff = u_B/sqrt(Ra*Pr), e = T_B, rho = c/T_B, "
                         "p = c*(p_B/(Ra*Pr) + hydrostatic ramp), with c "
                         "matching the discrete production-IC mass) at "
                         "dt0 = --warm_dt0.  Gated at 1e-6 against the "
                         "cold-start compfix baseline in results/c3/"
                         "driver_opt/wave2_integrate.md; requires the "
                         "compfix stopping AND the exact-mass conversion "
                         "(the naive rho=1/T_B recipe fails the gate at "
                         "7e-2 -- bench_levers.md L3 -- because it changes "
                         "the conserved cavity mass).  Steady mode only.")
    ap.add_argument("--warm_dt0", type=float,
                    default=float(OPT_DEFAULTS["warm_dt0"]))
    ap.add_argument("--ladder", type=str, default=str(OPT_DEFAULTS["ladder"]),
                    choices=["off", "bouss", "comp", "both"],
                    help="robustness ladder on newton_failed, replacing the "
                         "relaxation ratchet on the FAILURE path only: halve "
                         "dt + refresh Jacobian -> backtracking Armijo Newton "
                         "-> 0.7*Ra continuation.  Bitwise-inert on runs in "
                         "which Newton never fails.")

    args = ap.parse_args()
    sys.exit(0 if main(args) else 1)