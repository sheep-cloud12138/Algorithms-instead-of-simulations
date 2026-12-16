#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
genData_stochastic_fourierBC.py

Fourier-based stochastic wall-temperature generator (2D), updated from the
piecewise-constant version. Each ACTIVE wall carries a SMOOTH random Dirichlet
temperature built from a truncated random Fourier series; the complexity dial
n ("number of temperatures") sets the number of Fourier modes (m = n - 1).

Rule set (legacy subset and adiabatic walls preserved):

1) Each wall is controlled by n = "number of temperatures":
   - Left/Right are ALWAYS Dirichlet (n >= 1).
   - Top/Bottom: n == 0 => adiabatic (no Dirichlet BC); n > 0 => smooth Dirichlet.

2) Per active wall with dial n (smooth Fourier construction):
   - n == 1 : constant wall at a random in-band temperature (0 Fourier modes).
   - n >= 2 : (n-1) smooth Fourier modes with spectral decay k^{-alpha}.
   The mean (mu) and amplitude (A) are drawn so the trace stays INSIDE
   [T_init - dT/2, T_init + dT/2] POINTWISE (no clamping projection):
       A  ~ U(0, dT/2),  mu ~ U(Tmin + A, Tmax - A),  T(s) = mu + A * Shat(s),
   with |Shat| <= 1 (zero-mean, unit-sup-norm normalized series).
   Smooth traces are in H^{1/2}, so the variational problem is well posed.

3) Legacy/old dataset realized as a STRICT SUBSET:
   - ONLY when (n_left == 1 AND n_right == 1):
       * Left  = constant hot  (T_init + dT/2)
       * Right = constant cold (T_init - dT/2)
       * Top/Bottom forced adiabatic (n_top := 0, n_bot := 0 in effect)
   - In this legacy case ONLY, left > right is enforced by construction.

4) Otherwise (non-legacy):
   - NO ordering constraint between Left and Right; each wall is an independent
     smooth Fourier draw. Top/Bottom: smooth Dirichlet if n>0, else adiabatic.

NOTE (pressure sign correction): the Boussinesq pressure term in solve_bq() has
been corrected from '+ p*div(v)' to '- p*div(v)' to match the compressible solver
(solve_comp) and the paper's weak form  -∫ P (∇·v) dΩ.  This only flips the SIGN/
orientation of the stored Boussinesq PRESSURE channel; velocity and temperature
are mathematically unaffected (p is a pinned Lagrange multiplier here). Since you
are regenerating the 2D data anyway, this is the right moment to fix it so the
Boussinesq and compressible pressure channels share the same orientation. To
revert, change the single line marked '# PRESSURE-SIGN FIX' back to '+ p*...'.

Weak forms / solvers are otherwise unchanged from the mixedBC version.

C3 BUOYANCY FIX (2026-08-27) -- the ONLY functional change in this file
-----------------------------------------------------------------------
The Boussinesq member of every stored 2D pair was run with the body force

    + ufl.dot(Pr * Ra * T * gB, v) * dxm

where the code variable T is T/T_init in [T_init - dT/2, T_init + dT/2].
Writing T = T_init * (1 + (dT/T_init) * T_star) with the paper's
T_star = (T - T_init)/dT and T_init = 1, dT = 1.2:

    Pr*Ra*T = Pr*Ra  +  1.2 * Pr*Ra * T_star,

i.e. a uniform body force (absorbed by the pressure as a hydrostatic ramp,
because p is pinned at a single vertex) PLUS an effective Rayleigh number
Ra_eff = (dT/T_init) * Ra = 1.2 * Ra.  The compressible member of the pair
runs at the nominal Ra, so the two members of every pair sat at Rayleigh
numbers differing by exactly 1.2.

This file replaces that term by

    + ufl.dot(Pr * Ra * (T - T_init)/dT * gB, v) * dxm     [= Pr*Ra*T_star]

selectable with --buoyancy {legacy,shifted} (default: shifted).  Everything
else -- mesh, spaces, ICs, BCs, wall-profile RNG, energy form, pressure sign
('+ p*div(v)' is KEPT), Newton and linear solver settings, time stepping --
is byte-identical to the original generator.

Two further flags, both purely operational:
  --skip_comp 1  : do not run the compressible solve (we regenerate only the
                   Boussinesq member).  The compressible spaces/ICs/BCs are
                   still built, so no RNG draw and no BC construction changes.
  --save_plot 0  : do not write the diagnostic PNG.

Outputs per sample directory:
  - coords_*.npy and field_*.npy
  - paired_fields_2x4.png  (bouss_fields_1x4.png when --skip_comp 1)
  - meta.json

C3 v5 (2026-08-30) -- built from genData_v4.py by c3/make_genData_v5.py
-----------------------------------------------------------------------
Four changes, all flag-selectable and all defaulting to the fixed behaviour:

  --newton_mode scale_aware  rtol = 0 (the dolfinx "residual" criterion's
        relative exit inherits b_0 from the previous solve() and fires at
        iteration 0 -- results/v1/cmesh/NEWTON_TOLERANCE_DEFECT.md; the 1e-30
        that document prescribes still fires after a DIVERGENT solve, whose
        inherited b_0 is astronomically large), and an
        ABSOLUTE tolerance that scales with each member's own residual scale:
            atol_C = 1e-8  * (1e4/Ra)   ~ the pressure offset 1/(gamma Ma^2)
            atol_B = 1e-10 * (Ra/1e4)   ~ the 1.66e-17*Ra^0.98 round-off floor
        rtol is 0, not 1e-30: after a DIVERGENT solve the inherited reference
        norm is large enough that even 1e-30 lets the spurious exit fire.
        "released" restores 1e-9/1e-9 (comp) and 1e-7/1e-7 (bouss).

  --newton_seed w0           seed the Boussinesq Newton solve with the previous
        state, as the compressible one already does.  The released solve_bq
        starts every step from the ZERO vector (T = 0), whose buoyancy force is
        proportional to Ra and points the wrong way; at Ra = 1.5e6 that makes
        Newton hit max_it at every dt from 0.05 down to 1e-9.  "zero" restores
        the released behaviour.

  --steady_dt_ramp freefall  start the Boussinesq march at
        min(--dt, 1/sqrt(Ra*Pr)), the buoyant crossing time of the cavity, then
        let dt grow.  The released --dt = 0.05 is forty times larger than that at
        Ra = 1e6 and cold-starts nothing above Ra ~ 5e5: measured at Ra = 1e6,
        dt0 = 0.05 hits max_it at every dt the retry ladder reaches, while
        dt0 = 1e-3 reaches steady state in 25 steps.  "off" restores --dt.

  --stopping steady          integrate until the per-step relative change of
        the non-pressure fields falls below --steady_tol (1e-6) with dt free to
        grow, instead of marching a fixed t* = --time at fixed --dt (above
        Ra ~ 1e5 that march leaves the compressible member 4.7 % out of
        hot/cold wall-flux balance, i.e. the stored target is a transient).
        A zero-Newton-iteration step leaves the state untouched and produces a
        per-step change of EXACTLY zero, which trips any steady test; v5 never
        accepts one without an independent decay check and a residual check.
        "fixed" restores the released march.

  --save_p_raw 1 (default)   store p_comp_raw.npy AND p_bouss_raw.npy (plus the
        mean-removed variants) next to the min-max-normalised channels, so the
        pressure comparison needs no reconstruction ruler.

  --ra_cap v5                cap Ra per sample: 3e6 when both horizontal dials
        are 0 (adiabatic), 2e6 when any horizontal wall is Dirichlet (the
        conducting-wall Hopf bifurcation sits at 2.08e6), never above 3e6 (the
        64x64 resolution wall).

and one protocol change: --max_tries defaults to 1 and failures are appended to
<out_root>/failures.jsonl instead of being retried under a redrawn seed.
"""

import os, sys, glob, json, time, argparse, warnings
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
from scipy.interpolate import griddata
from scipy.spatial import QhullError


# ---------------- MPI / logging ----------------
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
set_log_level(LogLevel.WARNING)

def mprint(*a):
    if rank == 0:
        print(*a, flush=True)


# ---------------- Utilities -------------------
def _interp(coords, vals, Nx=256, Ny=256, method="linear"):
    coords = np.asarray(coords, float)
    vals = np.asarray(vals, float)
    if coords.size == 0:
        Xg, Yg = np.meshgrid(np.linspace(0, 1, 2), np.linspace(0, 1, 2))
        return Xg, Yg, np.zeros_like(Xg)

    x, y = coords[:, 0], coords[:, 1]
    Xg, Yg = np.meshgrid(
        np.linspace(x.min(), x.max(), Nx),
        np.linspace(y.min(), y.max(), Ny),
        indexing="xy",
    )
    try:
        Z = griddata(coords[:, :2], vals, (Xg, Yg), method=method)
    except QhullError:
        Z = None

    if Z is None or np.isnan(Z).any():
        Z2 = griddata(coords[:, :2], vals, (Xg, Yg), method="nearest")
        Z = Z if Z is not None else Z2
        Z = np.where(np.isnan(Z), Z2, Z)
    return Xg, Yg, Z

def minmax01(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    amin = float(np.min(a))
    amax = float(np.max(a))
    den = amax - amin
    if not np.isfinite(den) or den < 1e-14:
        return np.zeros_like(a)
    return (a - amin) / den

def looks_complete(out_dir: str, skip_comp: int = 0, save_plot: int = 1,
                   save_p_raw: int = 0) -> bool:
    need = [
        os.path.join(out_dir, "p_bouss.npy"),
    ]
    if not int(skip_comp):
        need += [
            os.path.join(out_dir, "rho_comp.npy"),
            os.path.join(out_dir, "p_comp.npy"),
        ]
    if int(save_p_raw):
        # v5 fix 5: the raw pressure is a stored channel, not a diagnostic, so a
        # sample that lacks it is NOT complete and must not be skipped.
        need += [os.path.join(out_dir, "p_bouss_raw.npy")]
        if not int(skip_comp):
            need += [os.path.join(out_dir, "p_comp_raw.npy")]
    if int(save_plot):
        need += [
            os.path.join(out_dir,
                         "bouss_fields_1x4.png" if int(skip_comp) else "paired_fields_2x4.png"),
        ]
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
    lo = int(lo); hi = int(hi)
    if hi < lo:
        lo, hi = hi, lo
    return int(rng.integers(lo, hi + 1))


# ------------------- FEniCS Setup -------------------
def create_mesh(L, res):
    nx = int(round(float(res) * float(ASPECT)))
    return mesh.create_rectangle(
        comm,
        [np.array([0.0, 0.0]), np.array([L * float(ASPECT), L])],
        [nx, int(res)],
        cell_type=CellType.triangle,
    )

def space_comp(msh):
    P2 = ufl.VectorElement("Lagrange", msh.ufl_cell(), 2)
    P1 = ufl.FiniteElement("Lagrange", msh.ufl_cell(), 1)
    # Comp: u, e, rho, p
    return fem.FunctionSpace(msh, ufl.MixedElement([P2, P1, P1, P1]))

def space_bq(msh):
    P2 = ufl.VectorElement("Lagrange", msh.ufl_cell(), 2)
    P1 = ufl.FiniteElement("Lagrange", msh.ufl_cell(), 1)
    # Bouss: u, T, p
    return fem.FunctionSpace(msh, ufl.MixedElement([P2, P1, P1]))

def locate_walls(msh, L, atol=1e-12):
    fdim = msh.topology.dim - 1
    Lx = float(L) * float(ASPECT)

    def all_walls(x):
        return (np.isclose(x[0], 0.0, atol=atol) |
                np.isclose(x[0], Lx,  atol=atol) |
                np.isclose(x[1], 0.0, atol=atol) |
                np.isclose(x[1], L,   atol=atol))

    def left(x):   return np.isclose(x[0], 0.0, atol=atol)
    def right(x):  return np.isclose(x[0], Lx,  atol=atol)
    def bottom(x): return np.isclose(x[1], 0.0, atol=atol)
    def top(x):    return np.isclose(x[1], L,   atol=atol)

    w_all = mesh.locate_entities_boundary(msh, fdim, all_walls)
    w_L   = mesh.locate_entities_boundary(msh, fdim, left)
    w_R   = mesh.locate_entities_boundary(msh, fdim, right)
    w_B   = mesh.locate_entities_boundary(msh, fdim, bottom)
    w_T   = mesh.locate_entities_boundary(msh, fdim, top)
    return fdim, w_all, w_L, w_R, w_B, w_T


# ------------------- Smooth Fourier wall temperature -------------------
# ---------------- C3 v4 wall-mean rule (set from the CLI in main) ----------
# "shipped"    : mu ~ U(Tmin+A, Tmax-A) per wall, independently  (original)
# "antithetic" : mu_warm/mu_cool placed symmetrically about T0   (v4 default)
WALL_RULE = "antithetic"
WALL_LAM = 1.0          # fraction of the admissible mean separation used
WALL_AMP_FRAC = 1.0     # A ~ U(0, WALL_AMP_FRAC * half)
ASPECT = 1.0            # domain [0, ASPECT*L] x [0, L]; Ra still uses --length (height)


def _wall_mu(rng, Tmin, Tmax, A, role):
    """Wall-mean under the active rule.  T0 = (Tmin+Tmax)/2 == T_init."""
    if WALL_RULE == "shipped" or role == "free":
        return float(rng.uniform(Tmin + A, Tmax - A))
    T0 = 0.5 * (Tmin + Tmax)
    lam = float(WALL_LAM)
    if role == "warm":
        return float(T0 + lam * (Tmax - A - T0))
    if role == "cool":
        return float(T0 - lam * (T0 - Tmin - A))
    return float(T0)          # "neutral": Dirichlet top/bottom walls


def make_fourier_wall_T(
    Vscalar,
    L: float,
    Tmin: float,
    Tmax: float,
    seed: int,
    n: int,          # complexity dial ("number of temperatures")
    axis: str,       # "y" for left/right, "x" for top/bottom
    alpha: float = 1.5,
    role: str = "free",   # "warm" | "cool" | "neutral" | "free"
    shared_A: float = None,  # side walls share one A so mu_L+mu_R = 2*T0 exactly
):
    """
    Smooth random temperature profile along a wall via a truncated random
    Fourier series.

    The complexity dial n maps to m = n - 1 Fourier modes:
      - n <= 1 : constant wall at a random in-band temperature (0 modes)
      - n >= 2 : (n-1) smooth Fourier modes with spectral decay k^{-alpha}

    - axis="y": parameter s = y/L  (left/right walls)
    - axis="x": parameter s = x/L  (top/bottom walls)

    Mean (mu) and amplitude (A) are drawn so the trace lies in [Tmin, Tmax]
    POINTWISE, with no clamping projection:
        A  ~ U(0, (Tmax - Tmin)/2)
        mu ~ U(Tmin + A, Tmax - A)
        T(s) = mu + A * Shat(s),   |Shat(s)| <= 1.
    """
    n = int(n)
    Tw = fem.Function(Vscalar)
    rng = np.random.default_rng(int(seed))

    half = 0.5 * (float(Tmax) - float(Tmin))   # admissible half-band
    m = max(n - 1, 0)                          # number of Fourier modes

    # --- constant wall (0 modes): n <= 1 ---
    if m == 0:
        _A_mu = 0.0 if (shared_A is None or WALL_RULE == "shipped") else float(shared_A)
        mu = _wall_mu(rng, float(Tmin), float(Tmax), _A_mu, role)
        Tw.interpolate(lambda X: np.full((1, X.shape[1]), mu))
        return Tw, {"n": int(n), "nmodes": 0, "mu": mu, "A": 0.0,
                    "alpha": float(alpha)}

    # --- random Fourier coefficients with spectral decay ---
    a = rng.standard_normal(m).astype(np.float64)
    b = rng.standard_normal(m).astype(np.float64)
    ks = np.arange(1, m + 1, dtype=np.float64)
    decay = ks ** (-float(alpha))

    # mesh-independent centering + unit-sup-norm normalization on a fixed grid
    s_ref = np.linspace(0.0, 1.0, 4001)
    base_ref = (a * decay) @ np.cos(2.0 * np.pi * np.outer(ks, s_ref)) \
             + (b * decay) @ np.sin(2.0 * np.pi * np.outer(ks, s_ref))
    Sbar = float(base_ref.mean())                       # wall-mean (centering)
    nrm = float(np.max(np.abs(base_ref - Sbar)) + 1e-15)  # sup-norm (normalize)

    # in-range mean/amplitude (replaces clamping)
    amp_hi = half if WALL_RULE == "shipped" else float(WALL_AMP_FRAC) * half
    A = float(rng.uniform(0.0, amp_hi))          # drawn always: stream layout fixed
    if shared_A is not None and WALL_RULE != "shipped":
        A = float(shared_A)                      # both side walls share it
    mu = _wall_mu(rng, float(Tmin), float(Tmax), A, role)

    def Tw_fun(X):
        s = (X[1] / L) if axis == "y" else (X[0] / (L * float(ASPECT)))
        s = np.clip(s, 0.0, 1.0)
        S = (a * decay) @ np.cos(2.0 * np.pi * np.outer(ks, s)) \
          + (b * decay) @ np.sin(2.0 * np.pi * np.outer(ks, s))
        Shat = (S - Sbar) / nrm                 # zero-mean, |Shat| <= 1
        out = mu + A * Shat                      # in [mu-A, mu+A] subset [Tmin,Tmax]
        return out.reshape(1, -1)

    Tw.interpolate(Tw_fun)
    return Tw, {"n": int(n), "nmodes": int(m), "mu": mu, "A": A,
                "alpha": float(alpha)}


# ------------------- IC/BC builders -------------------
def ICBC_comp(
    msh, W, w0, L,
    T_init, dT,
    seed_bc: int,
    numT_left: int, numT_right: int,
    numT_top: int, numT_bot: int,
    alpha: float,
):
    Vu, _ = W.sub(0).collapse()
    Ve, _ = W.sub(1).collapse()

    # init
    w0.x.array[:] = 0.0
    w0.sub(0).interpolate(lambda X: np.zeros((msh.geometry.dim, X.shape[1])))
    w0.sub(1).interpolate(lambda X: np.full((1, X.shape[1]), float(T_init)))
    w0.sub(2).interpolate(lambda X: np.full((1, X.shape[1]), 1.0 / float(T_init)))  # rho ~ 1/T
    w0.sub(3).interpolate(lambda X: np.zeros((1, X.shape[1])))

    fdim, w_all, wL, wR, wB, wT = locate_walls(msh, L)

    # no-slip on all walls
    dof_u = fem.locate_dofs_topological((W.sub(0), Vu), fdim, w_all)
    u_bc = fem.Function(Vu); u_bc.x.array[:] = 0.0
    bcs = [fem.dirichletbc(u_bc, dof_u, W.sub(0))]

    # Dirichlet temperature dofs
    dofL = fem.locate_dofs_topological((W.sub(1), Ve), fdim, wL)
    dofR = fem.locate_dofs_topological((W.sub(1), Ve), fdim, wR)

    Th = float(T_init + 0.5 * dT)
    Tc = float(T_init - 0.5 * dT)
    Tmin, Tmax = Tc, Th

    # Legacy condition: ONLY when left==1 AND right==1
    legacy = (int(numT_left) == 1 and int(numT_right) == 1)

    meta = {
        "legacy": bool(legacy),
        "Tmin": float(Tmin), "Tmax": float(Tmax),
        "Th": float(Th), "Tc": float(Tc),
        "alpha": float(alpha),
        "numT_left": int(numT_left), "numT_right": int(numT_right),
        "numT_top": int(numT_top), "numT_bot": int(numT_bot),
        "walls": {},
    }

    if legacy:
        # classic: left hot, right cold; TB forced adiabatic
        e_hot  = fem.Function(Ve); e_hot.x.array[:]  = Th
        e_cold = fem.Function(Ve); e_cold.x.array[:] = Tc
        bcs.append(fem.dirichletbc(e_hot,  dofL, W.sub(1)))
        bcs.append(fem.dirichletbc(e_cold, dofR, W.sub(1)))

        meta["walls"]["left"]  = {"type": "constant", "value": Th}
        meta["walls"]["right"] = {"type": "constant", "value": Tc}
        meta["walls"]["top"]   = {"type": "adiabatic_forced_legacy", "n": 0}
        meta["walls"]["bottom"]= {"type": "adiabatic_forced_legacy", "n": 0}
        return bcs, w0, meta

    # Non-legacy: left/right independent smooth Fourier walls, NO ordering constraint
    nL = max(int(numT_left), 1)
    nR = max(int(numT_right), 1)

    # warm side from its own stream: identical in both members, and it
    # perturbs none of the per-wall streams above.
    _warm_left = bool(np.random.default_rng(int(seed_bc) + 9001).integers(2))
    # ONE amplitude for both side walls, so mu_L + mu_R = 2*T0 EXACTLY
    # (|mu_L - mu_R| = 2*half - 2A, so shape trades against drive one-for-one).
    _A_shared = float(np.random.default_rng(int(seed_bc) + 9002).uniform(
        0.0, float(WALL_AMP_FRAC) * 0.5 * (float(Tmax) - float(Tmin))))
    TL, metaL = make_fourier_wall_T(
        Ve, L=L, Tmin=Tmin, Tmax=Tmax,
        seed=int(seed_bc) + 1001, n=nL, axis="y", alpha=alpha,
        role=("warm" if _warm_left else "cool"), shared_A=_A_shared
    )
    TR, metaR = make_fourier_wall_T(
        Ve, L=L, Tmin=Tmin, Tmax=Tmax,
        seed=int(seed_bc) + 2001, n=nR, axis="y", alpha=alpha,
        role=("cool" if _warm_left else "warm"), shared_A=_A_shared
    )
    bcs.append(fem.dirichletbc(TL, dofL, W.sub(1)))
    bcs.append(fem.dirichletbc(TR, dofR, W.sub(1)))
    meta["walls"]["left"]  = {"type": "fourier_random", **metaL}
    meta["walls"]["right"] = {"type": "fourier_random", **metaR}

    # Top/Bottom: n==0 => adiabatic; n>0 => smooth Dirichlet
    if int(numT_bot) > 0:
        TB, metaB = make_fourier_wall_T(
            Ve, L=L, Tmin=Tmin, Tmax=Tmax,
            seed=int(seed_bc) + 3001, n=int(numT_bot), axis="x", alpha=alpha,
            role="neutral"
        )
        dofB = fem.locate_dofs_topological((W.sub(1), Ve), fdim, wB)
        bcs.append(fem.dirichletbc(TB, dofB, W.sub(1)))
        meta["walls"]["bottom"] = {"type": "fourier_random", **metaB}
    else:
        meta["walls"]["bottom"] = {"type": "adiabatic", "n": 0}

    if int(numT_top) > 0:
        TT, metaT = make_fourier_wall_T(
            Ve, L=L, Tmin=Tmin, Tmax=Tmax,
            seed=int(seed_bc) + 4001, n=int(numT_top), axis="x", alpha=alpha,
            role="neutral"
        )
        dofT = fem.locate_dofs_topological((W.sub(1), Ve), fdim, wT)
        bcs.append(fem.dirichletbc(TT, dofT, W.sub(1)))
        meta["walls"]["top"] = {"type": "fourier_random", **metaT}
    else:
        meta["walls"]["top"] = {"type": "adiabatic", "n": 0}

    return bcs, w0, meta


def ICBC_bq(
    msh, W, w0, L,
    T_init, dT,
    seed_bc: int,
    numT_left: int, numT_right: int,
    numT_top: int, numT_bot: int,
    alpha: float,
):
    Vu, _ = W.sub(0).collapse()
    VT, _ = W.sub(1).collapse()
    Vp, _ = W.sub(2).collapse()

    # init
    w0.x.array[:] = 0.0
    w0.sub(0).interpolate(lambda X: np.zeros((msh.geometry.dim, X.shape[1])))
    w0.sub(1).interpolate(lambda X: np.full((1, X.shape[1]), float(T_init)))
    w0.sub(2).interpolate(lambda X: np.zeros((1, X.shape[1])))

    fdim, w_all, wL, wR, wB, wT = locate_walls(msh, L)

    # no-slip on all walls
    dof_u = fem.locate_dofs_topological((W.sub(0), Vu), fdim, w_all)
    u_bc = fem.Function(Vu); u_bc.x.array[:] = 0.0
    bcs = [fem.dirichletbc(u_bc, dof_u, W.sub(0))]

    # Dirichlet temperature dofs
    dofL = fem.locate_dofs_topological((W.sub(1), VT), fdim, wL)
    dofR = fem.locate_dofs_topological((W.sub(1), VT), fdim, wR)

    Th = float(T_init + 0.5 * dT)
    Tc = float(T_init - 0.5 * dT)
    Tmin, Tmax = Tc, Th

    legacy = (int(numT_left) == 1 and int(numT_right) == 1)

    meta = {
        "legacy": bool(legacy),
        "Tmin": float(Tmin), "Tmax": float(Tmax),
        "Th": float(Th), "Tc": float(Tc),
        "alpha": float(alpha),
        "numT_left": int(numT_left), "numT_right": int(numT_right),
        "numT_top": int(numT_top), "numT_bot": int(numT_bot),
        "walls": {},
    }

    if legacy:
        T_hot  = fem.Function(VT); T_hot.x.array[:]  = Th
        T_cold = fem.Function(VT); T_cold.x.array[:] = Tc
        bcs.append(fem.dirichletbc(T_hot,  dofL, W.sub(1)))
        bcs.append(fem.dirichletbc(T_cold, dofR, W.sub(1)))

        meta["walls"]["left"]  = {"type": "constant", "value": Th}
        meta["walls"]["right"] = {"type": "constant", "value": Tc}
        meta["walls"]["top"]   = {"type": "adiabatic_forced_legacy", "n": 0}
        meta["walls"]["bottom"]= {"type": "adiabatic_forced_legacy", "n": 0}
    else:
        nL = max(int(numT_left), 1)
        nR = max(int(numT_right), 1)

        # warm side from its own stream: identical in both members, and it
        # perturbs none of the per-wall streams above.
        _warm_left = bool(np.random.default_rng(int(seed_bc) + 9001).integers(2))
        # ONE amplitude for both side walls, so mu_L + mu_R = 2*T0 EXACTLY
        # (|mu_L - mu_R| = 2*half - 2A, so shape trades against drive one-for-one).
        _A_shared = float(np.random.default_rng(int(seed_bc) + 9002).uniform(
            0.0, float(WALL_AMP_FRAC) * 0.5 * (float(Tmax) - float(Tmin))))
        TL, metaL = make_fourier_wall_T(
            VT, L=L, Tmin=Tmin, Tmax=Tmax,
            seed=int(seed_bc) + 1001, n=nL, axis="y", alpha=alpha,
            role=("warm" if _warm_left else "cool"), shared_A=_A_shared
        )
        TR, metaR = make_fourier_wall_T(
            VT, L=L, Tmin=Tmin, Tmax=Tmax,
            seed=int(seed_bc) + 2001, n=nR, axis="y", alpha=alpha,
            role=("cool" if _warm_left else "warm"), shared_A=_A_shared
        )
        bcs.append(fem.dirichletbc(TL, dofL, W.sub(1)))
        bcs.append(fem.dirichletbc(TR, dofR, W.sub(1)))
        meta["walls"]["left"]  = {"type": "fourier_random", **metaL}
        meta["walls"]["right"] = {"type": "fourier_random", **metaR}

        if int(numT_bot) > 0:
            TB, metaB = make_fourier_wall_T(
                VT, L=L, Tmin=Tmin, Tmax=Tmax,
                seed=int(seed_bc) + 3001, n=int(numT_bot), axis="x", alpha=alpha,
                role="neutral"
            )
            dofB = fem.locate_dofs_topological((W.sub(1), VT), fdim, wB)
            bcs.append(fem.dirichletbc(TB, dofB, W.sub(1)))
            meta["walls"]["bottom"] = {"type": "fourier_random", **metaB}
        else:
            meta["walls"]["bottom"] = {"type": "adiabatic", "n": 0}

        if int(numT_top) > 0:
            TT, metaT = make_fourier_wall_T(
                VT, L=L, Tmin=Tmin, Tmax=Tmax,
                seed=int(seed_bc) + 4001, n=int(numT_top), axis="x", alpha=alpha,
                role="neutral"
            )
            dofT = fem.locate_dofs_topological((W.sub(1), VT), fdim, wT)
            bcs.append(fem.dirichletbc(TT, dofT, W.sub(1)))
            meta["walls"]["top"] = {"type": "fourier_random", **metaT}
        else:
            meta["walls"]["top"] = {"type": "adiabatic", "n": 0}

    # pressure pin at (0,0) to avoid nullspace
    vtx0 = mesh.locate_entities_boundary(
        msh, 0, lambda x: (np.isclose(x[0], 0.0) & np.isclose(x[1], 0.0))
    )
    pdofs = fem.locate_dofs_topological((W.sub(2), Vp), 0, vtx0)
    p0_bc = fem.Function(Vp); p0_bc.x.array[:] = 0.0
    bcs.append(fem.dirichletbc(p0_bc, pdofs, W.sub(2)))

    return bcs, w0, meta


# ------------------- Solvers (weak forms unchanged except Bouss pressure sign) -------------------
# ===================== C3 v5 solver policy ================================
# All of these are module globals set from the CLI by apply_cli_settings().
# The values below are the v5 production defaults.

NEWTON_MODE = "scale_aware"    # "scale_aware" | "released"
ATOL_SCALE = 1.0               # test dial: multiplies the computed atol
STOPPING = "steady"            # "steady" | "fixed"
RA_CAP = "v5"                  # "v5" | "off"

# 64x64 resolution wall.  The pipeline Nusselt number departs from the
# mesh-converged value by 1 % at Ra = 6.1e5 and permanently from 3.8e6, and a
# converged 256^2 solution stored on the 64x64 grid already reads Nu 16.6 %
# high at 1e7.  Never exceeded while RA_CAP != "off".
RA_HARD_CEILING = 3.0e6

# --- Newton absolute tolerances -------------------------------------------
# Released values, kept verbatim for the bitwise control.
ATOL_RELEASED = {"comp": 1e-9, "bouss": 1e-7}

# Scale-aware values.  Both members test an ABSOLUTE residual whose natural
# scale is a strong function of Ra, in OPPOSITE directions:
#   compressible -- dominated by the pressure offset 1/(gamma Ma^2), which under
#     Ma = Ma_ref*(Ra/Ra_ref)^0.5 falls like 1/Ra (1.0e8 at Ra=1e2, 1.0e6 at
#     1e4, 1.0e4 at 1e6).  atol = 1e-8*(1e4/Ra) holds atol/offset = 1e-14
#     constant and reproduces the measured working values (1e-6 at Ra=1e2,
#     1e-7 at Ra=1e3; results/c3/failure_map/sweep.md S6c).
#   Boussinesq -- the assembled residual has a round-off floor measured at
#     1.66e-17*Ra^0.98 (results/c3/high_ra/boussinesq.md S4).  atol =
#     1e-10*(Ra/1e4) tracks that law to within 5 % over the range and holds the
#     headroom atol/floor at ~7e2 everywhere.
ATOL_C_REF = 1e-8              # compressible atol at Ra = 1e4
ATOL_B_REF = 1e-10             # Boussinesq   atol at Ra = 1e4

# rtol = 0, NOT the 1e-30 that NEWTON_TOLERANCE_DEFECT.md prescribes.  Measured
# here (results/c3/v5/build.md S3b): after a Newton solve that DIVERGES, the
# inherited reference norm b_0 is astronomically large, so the ratio
# ||b||/||b_0|| can fall below 1e-30 as well, and the spurious exit fires again.
# Boussinesq, Ra = 1.5e6, from the rest state, identical in every other respect:
#     rtol = 1e-30  ->  two divergent solves, then "steady" at iteration 0 on the
#                       UNTOUCHED state (res 7.83e3 -> 2.37e2, u = 0)
#     rtol = 0.0    ->  honest newton_failed at every dt down to dt_min
# Zero disables the relative test outright: ||b||/||b_0|| >= 0 is never < 0.
RTOL_FIXED = 0.0

# --- Newton initial guess --------------------------------------------------
# solve_comp seeds Newton with the previous state (w <- w0 on entry); solve_bq
# does NOT, so every Boussinesq time step starts from the ZERO vector, i.e. from
# T = 0 rather than T = T_init.  The buoyancy term there is Pr*Ra*(0-T_init)/dT,
# a body force proportional to Ra pointing the wrong way, which is why the
# released fixed-dt march "failed on half of all attempts above Ra = 4.5e5".
# Measured: at Ra = 1.5e6 Newton hits max_it at EVERY dt from 0.05 down to
# 1e-9 with the zero seed, and converges normally when seeded from w0.
NEWTON_SEED = "w0"             # "w0" | "zero" (zero = the released behaviour)

# --- the arithmetic floor, MEASURED ---------------------------------------
# Assembling the same residual two ways that agree in exact arithmetic (one
# compiled form vs term-by-term summed smallest-first) samples the round-off
# noise directly.  Measured with c3/v5_atol_measure.py on this generator's own
# converged states, res = 64, dT = 1.2 (results/c3/v5/build.md S3a):
#     bouss  Ra = 1e3    floor = 1.52e-14      Ra = 1e5   floor = 5.10e-13
#     comp   Ra = 1e3    floor = 4.20e-11      Ra = 1e5   floor = 3.26e-13
# The Boussinesq floor sits within 5 % of the published 1.66e-17*Ra^0.98 at
# Ra = 1e3; the compressible one falls like 1/Ra, as the pressure offset
# 1/(gamma Ma^2) does.  Both laws below are used ONLY as a lower bound on how
# far the guard may tighten atol -- never to loosen it.
# --- v6: velocity scale of the BOUSSINESQ member ------------------------------
#   diffusive : U = alpha/L            coefficients  Pr, Pr*Ra, 1            (v5 and earlier)
#   freefall  : U = sqrt(g beta dT L)  coefficients  sqrt(Pr/Ra), 1, 1/sqrt(Ra*Pr)
#               -- the SAME velocity scale as the compressible member, so both members of a pair
#               leave the solver in one unit system (derivation: c3/appendix_freefall.pdf, verified
#               against the diffusive solver in results/v1/).  u_ff = u_B/sqrt(Ra*Pr),
#               p_ff = p_B/(Ra*Pr), T unchanged.  The march keeps its time variables in diffusive
#               units (dt_ff = sqrt(Ra*Pr)*dt_B enters the weak form), so the sequence of physical
#               instants, the step control and the stopping rule are identical in both scalings.
BOUSS_SCALING = os.environ.get("BOUSS_SCALING", "freefall")
BOUSS_PR = 0.71      # Prandtl number; --Pr overrides it (4.38 = water at 20 C, 0.71 = air)


def _bouss_res_scale(Ra):
    """Factor by which the Boussinesq residual norm (and its round-off floor) shrinks in free-fall units.

    With k = sqrt(Ra*Pr) the momentum block of the residual scales by 1/k^2 and the energy and continuity
    blocks by 1/k, so the norm and its round-off floor shrink by at least 1/k.  The Newton absolute
    tolerance and the floor guard are therefore divided by k: the energy block keeps exactly the
    relative tolerance of the diffusive solve, the momentum block a tighter one.  (Dividing by k^2 was
    tried first: it is below the energy block's round-off floor above Ra ~ 1.7e6 and Newton then cannot
    reach the tolerance.)"""
    return float(np.sqrt(float(Ra) * BOUSS_PR)) if str(BOUSS_SCALING) == "freefall" else 1.0


def atol_floor(member, Ra):
    Ra = float(Ra)
    if member == "comp":
        return 4.2e-11 * (1.0e3 / Ra)
    return max(1.66e-17 * Ra ** 0.98, 6.8e-17 * Ra ** 0.76) / _bouss_res_scale(Ra)


ATOL_FLOOR_SAFETY = 30.0       # atol is never tightened below 30x the floor
ATOL_TIGHTEN_FACTOR = 0.1
ATOL_TIGHTEN_MAX = 4

# --- steady-state stopping -------------------------------------------------
STEADY = dict(
    tol=1e-6,             # per-step relative change that defines "steady"
    growth=1.5,           # dt growth factor when Newton takes <= 3 iterations
    max_steps=4000,
    max_retries=40,
    dt_min=1e-9,
    dt_max_b=5.0,         # proven in results/c3/failure_map/failure_map_cell.py
    dt_max_c=200.0,       # (the compressible time unit is 1/sqrt(Ra*Pr) smaller)
    t_max_b=5.0e3,
    t_max_c=5.0e5,
    zero_guard=1,         # reject zero-Newton-iteration "steady" exits
    zero_accept=1e-3,     # the largest per-step change a verified zero-iteration
                          # exit may have decayed to
    dt_ramp="freefall",   # startup step for the Boussinesq member (see below)
    dt_start_freefall=1.0,
)


def dt_start(member, Ra, dt0, cfg):
    """The FIRST time step.

    The Boussinesq member's velocity scale is sqrt(Ra*Pr) in these units, so the
    convective crossing time of the cavity is 1/sqrt(Ra*Pr) and the released
    dt = 0.05 stops resolving the very first buoyant transient above Ra ~ 5e5.
    Measured at Ra = 1e6, res 64, cold start, everything else identical:
        dt0 = 0.05   -> Newton hits max_it at every dt the retry ladder reaches
        dt0 = 1e-3   -> steady in 25 steps at the production atol
        dt0 = 1e-5   -> steady in 33 steps
    dt then grows by --steady_growth as usual, so the cost is a handful of extra
    steps, not a smaller dt throughout.  This is the mechanism behind "the
    fixed-dt march failed on half of all attempts above Ra = 4.5e5" and it is
    why the shipped dataset tops out at 1.75e6 rather than by design.

    The compressible member's velocity scale is O(1) in ITS units, and dt = 0.05
    is measured to cold-start it at Ra = 1.5e6, so it keeps dt0.
    """
    dt = float(dt0)
    if (member == "bouss" and str(cfg.get("dt_ramp", "freefall")) == "freefall"
            and Ra):
        dt = min(dt, float(cfg["dt_start_freefall"]) / np.sqrt(float(Ra) * BOUSS_PR))
    return dt

# Per-member march record for the sample currently being solved; copied into
# meta.json by run_sample() and into failures.jsonl by main().
MARCH_INFO = {}


def apply_cli_settings(args):
    """Bind every CLI-driven module global.

    The `global` statement lives in a FUNCTION body, which is legal.  The v4
    builder had to assign at module scope instead, because a module-scope
    `global` placed after the defining assignments raises SyntaxError in the
    symbol-table pass -- a pass ast.parse() does not run, which is how that bug
    reached a "verified" patch.  py_compile catches it; ast.parse does not.
    """
    global WALL_RULE, WALL_LAM, WALL_AMP_FRAC
    global NEWTON_MODE, ATOL_SCALE, STOPPING, RA_CAP, STEADY, NEWTON_SEED, BOUSS_PR
    WALL_RULE = str(args.wall_rule)
    WALL_LAM = float(args.wall_lam)
    global ASPECT
    ASPECT = float(getattr(args, "aspect", 1.0))
    WALL_AMP_FRAC = float(args.wall_amp_frac)
    NEWTON_MODE = str(args.newton_mode)
    ATOL_SCALE = float(args.atol_scale)
    BOUSS_PR = float(getattr(args, "Pr", 0.71))
    STOPPING = str(args.stopping)
    RA_CAP = str(args.ra_cap)
    NEWTON_SEED = str(args.newton_seed)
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
        dt_ramp=str(args.steady_dt_ramp),
        dt_start_freefall=float(args.steady_dt_start_freefall),
    )


def ra_cap_for(args, numT_top: int, numT_bot: int) -> float:
    """Upper limit of the log-uniform Ra draw for THIS sample's wall dials.

    Only the LIMIT changes -- draw_Ra_loguniform still consumes exactly one
    uniform, so the RNG stream layout is identical to v4 and --ra_cap off
    reproduces it exactly.
    """
    if str(RA_CAP) == "off":
        return float(args.Ra_max)
    adiabatic_horizontal = (int(numT_top) == 0 and int(numT_bot) == 0)
    hi = float(args.ra_max_adiabatic) if adiabatic_horizontal else float(args.ra_max_dirichlet)
    return float(min(float(args.Ra_max), hi, float(RA_HARD_CEILING)))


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
    EXACTLY zero whatever the state is worth.  compressible.md S6's
    discriminator: the accepted steps BEFORE it must have been decaying.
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
          atol, rtol, Ra=None, Ma=None):
    """Advance the solution and RECORD what was actually achieved.

    "fixed"  : the released march -- int(round(Tfinal/dt0)) steps at dt0.
    "steady" : march until the per-step relative change of the non-pressure
               sub-fields falls below STEADY["tol"], with dt free to grow.

    Returns bool ok; the full record lands in MARCH_INFO[member], so no call
    site's signature changes.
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
        atol_min = float(ATOL_FLOOR_SAFETY) * atol_floor(member, Ra if Ra else 1.0e4)
        t = 0.0
        step = 0
        retries = 0
        zero_it_steps = 0
        tightenings = 0
        guard_fired = 0
        guard_reason = None
        relax = 1.0
        hist_rel, hist_its, hist_dt = [], [], []
        r = float("nan")
        r_p = float("nan")
        status = "max_steps"
        prev = w0.x.array.copy()
        try:                       # let a failure come back as ok=False
            solver.error_on_nonconvergence = False
        except Exception:
            pass
        while step < int(cfg["max_steps"]) and t < t_max:
            if not isinstance(dt_sym, float):
                dt_sym.value = dt
            try:
                its, ok = solver.solve(w)
            except Exception as exc:            # PETSc / Newton blow-up
                its, ok = -1, False
                mprint(f"    [{member}] Newton exception at t={t:.6g} dt={dt:.4g}: {exc!r}")
            ok = bool(comm.allreduce(bool(ok), op=MPI.LAND))
            fin = bool(comm.allreduce(bool(np.all(np.isfinite(w.x.array))), op=MPI.LAND))
            if (not ok) or (not fin):
                w.x.array[:] = prev
                w.x.scatter_forward()
                dt *= 0.5
                retries += 1
                # after a few halvings, damp Newton as well before giving up
                # (proven in results/c3/failure_map/failure_map_cell.py)
                if retries % 4 == 0 and relax > 0.2:
                    relax = max(0.2, relax * 0.5)
                    solver.relaxation_parameter = relax
                    # NOTE: failure_map_cell.py also multiplies dt by 8 here, on
                    # the grounds that a damped Newton can afford a larger step.
                    # Combined with the halving above that lets dt fall by only
                    # 2x per FOUR retries, so the ladder never reaches a small
                    # step: at Ra = 1e6 it bottomed out at dt ~ 5e-5 after all 40
                    # retries instead of reaching dt_min.  v5 halves monotonically.
                if dt < float(cfg["dt_min"]) or retries > int(cfg["max_retries"]):
                    status = "newton_failed"
                    break
                continue
            cur = w.x.array.copy()
            r = max(_rel_change(cur, prev, dofs[i], n_owned) for i in range(nsub - 1))
            r_p = _rel_change(cur, prev, dofs[nsub - 1], n_owned, demean=True)
            t += dt
            step += 1
            hist_rel.append(float(r)); hist_its.append(int(its)); hist_dt.append(float(dt))
            w0.x.array[:] = cur
            w0.x.scatter_forward()
            prev = cur
            if int(its) <= 0:
                # THE ZERO-ITERATION TRAP.  Newton did not touch the state, so
                # r is identically 0 and carries no information about it: it
                # only says that the steady residual is already below atol.
                zero_it_steps += 1
                if int(cfg["zero_guard"]):
                    guard_fired = 1
                    adv = _last_advanced(hist_rel, hist_its)
                    # If the per-step change has NOT yet reached the target, the
                    # obstacle is atol, not the physics: tighten it (never below
                    # ATOL_FLOOR_SAFETY x the measured round-off floor) and march
                    # on.  Only when there is no room left do we fall back to
                    # certifying the exit by its decay history.
                    if ((adv is None or adv >= tol)
                            and tightenings < int(ATOL_TIGHTEN_MAX)
                            and atol_cur * float(ATOL_TIGHTEN_FACTOR) >= atol_min):
                        atol_cur *= float(ATOL_TIGHTEN_FACTOR)
                        solver.atol = atol_cur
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
                dt = min(dt * float(cfg["growth"]), dt_max)
                if relax < 1.0:
                    relax = min(1.0, relax * 1.5)
                    solver.relaxation_parameter = relax
        ok = status.startswith("steady")
        achieved = _last_advanced(hist_rel, hist_its)
        # loop_status is what the MARCHING LOOP concluded; status may still be
        # overridden below by a measurement of the final state.  Keeping both
        # makes it visible when a guard rejected the loop's own verdict.
        info["loop_status"] = status
        info.update(status=status, steps=int(step), t_final=float(t),
                    dt_start=float(dt_first), dt_final=float(dt),
                    dt_max_used=(max(hist_dt) if hist_dt else float(dt0)),
                    retries=int(retries), zero_it_steps=int(zero_it_steps),
                    atol_tightenings=int(tightenings), atol_final=float(atol_cur),
                    atol_floor_guard=float(atol_min), relaxation_final=float(relax),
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
        # Two state-level rejections, both from compressible.md S6's checklist.
        # These are measurements OF THE FINAL STATE and can overrule the loop.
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


def solve_comp(msh, W, w, w0, bcs, Ra, Ma, Tfinal, dt, Fr=None):
    # Fr is the gravity/compressibility broken-symmetry knob.  The released
    # value 1.095 equals sqrt(dT/T0) at T_init=1, dT=1.2.  For any other
    # (T_init, dT) pair the consistent value is Fr = sqrt(dT/T0); pinning it
    # at 1.095 while moving T0/dT is what made the temperature axis look
    # non-monotone.  Default None reproduces the released behaviour exactly.
    Fr = float(1.095 if Fr is None else Fr)
    Pr, gamma = BOUSS_PR, 1.4
    Re = (Ra / Pr) ** 0.5
    dxm = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 4})

    w.x.array[:] = w0.x.array
    u, e, rho, p = ufl.split(w)
    u0, e0, rho0, p0 = ufl.split(w0)
    v, we, wr, q = ufl.TestFunctions(W)

    dt_v = dt_symbol(msh, dt)      # the Python float itself in "fixed" mode
    ut       = (u   - u0)   / dt_v
    rho_t    = (rho - rho0) / dt_v
    rhoU_t   = (rho * u - rho0 * u0) / dt_v

    alpha_ke = 0.5 * gamma * (gamma - 1) * (Ma ** 2)
    E  = e  + alpha_ke * ufl.dot(u,  u)
    E0 = e0 + alpha_ke * ufl.dot(u0, u0)
    rhoE_t = (rho * E - rho0 * E0) / dt_v

    g = fem.Constant(msh, np.array([0.0, -1.0], dtype=np.float64))

    sigma = (
        ufl.nabla_grad(u) + ufl.nabla_grad(u).T
        - (2.0 / 3.0) * ufl.div(u) * ufl.Identity(u.ufl_shape[0])
    )
    P_work = (gamma - 1) * (gamma * (Ma ** 2) * p + 1.0)

    F = (
        rho_t * q * dxm
        + ufl.dot(ufl.div(rho * u), q) * dxm
        + ufl.dot(rhoU_t, v) * dxm
        + ufl.dot(ufl.div(ufl.outer(rho * u, u)), v) * dxm
        - p * ufl.div(v) * dxm
        + (1 / Re) * ufl.inner(sigma, ufl.nabla_grad(v)) * dxm
        - (1.0 / (Fr ** 2)) * ufl.dot(rho * g, v) * dxm
        + ufl.dot(rhoE_t, we) * dxm
        + ufl.dot(ufl.div(rho * E * u), we) * dxm
        + (gamma / (Re * Pr)) * ufl.dot(ufl.grad(e), ufl.grad(we)) * dxm
        - ufl.dot(P_work * u, ufl.grad(we)) * dxm
        + (gamma * (gamma - 1) * (Ma ** 2) / Re)
          * ufl.inner(ufl.dot(sigma, u), ufl.grad(we)) * dxm
        - (gamma * (gamma - 1) * (Ma ** 2) / (Fr ** 2))
          * ufl.dot(rho * g, u) * we * dxm
        + ((gamma * (Ma ** 2) * p + 1.0) - rho * e) * wr * dxm
    )

    J = ufl.derivative(F, w)
    prob = NonlinearProblem(F, w, bcs, J)
    snes = NewtonSolver(msh.comm, prob)
    _atol, _rtol = newton_tols("comp", Ra)
    snes.atol, snes.rtol, snes.max_it, snes.report = _atol, _rtol, 50, False
    snes.convergence_criterion = "residual"    # dolfinx default, stated explicitly
    ksp = snes.krylov_solver
    opts = PETSc.Options()
    pref = ksp.getOptionsPrefix()
    opts[f"{pref}ksp_type"] = "preonly"
    opts[f"{pref}pc_type"] = "lu"
    opts[f"{pref}pc_factor_mat_solver_type"] = "mumps"
    ksp.setFromOptions()

    return march(msh, W, snes, prob, w, w0, dt, dt_v, Tfinal,
                 member="comp", nsub=4, atol=_atol, rtol=_rtol, Ra=Ra, Ma=Ma)

def solve_bq(msh, W, w, w0, bcs, Ra, Tfinal, dt,
             T_init: float = 1.0, dT: float = 1.2, buoyancy: str = "shifted"):
    Pr = BOUSS_PR
    if str(NEWTON_SEED) == "w0":
        # solve_comp does exactly this on entry; solve_bq did not, so every
        # Boussinesq step started Newton from the ZERO vector -- T = 0, hence a
        # buoyancy body force Pr*Ra*(0 - T_init)/dT proportional to Ra and
        # pointing the wrong way.  At Ra = 1.5e6 that makes Newton hit max_it at
        # EVERY dt from 0.05 down to 1e-9; seeded from w0 it converges normally.
        w.x.array[:] = w0.x.array
        w.x.scatter_forward()
    u, T, p = ufl.split(w)
    u0, T0, p0 = ufl.split(w0)
    v, th, q = ufl.TestFunctions(W)
    dt_v = dt_symbol(msh, dt)      # the Python float itself in "fixed" mode
    if str(BOUSS_SCALING) == "freefall":
        k_ff = float(np.sqrt(float(Ra) * Pr))          # U_ff / U_B
        c_visc, c_buoy, c_cond, t_fac = Pr / k_ff, 1.0, 1.0 / k_ff, k_ff     # sqrt(Pr/Ra), 1, 1/sqrt(Ra Pr)
    elif str(BOUSS_SCALING) == "diffusive":
        c_visc, c_buoy, c_cond, t_fac = Pr, Pr * Ra, 1.0, 1.0
    else:
        raise ValueError(f"unknown BOUSS_SCALING {BOUSS_SCALING!r} (use 'freefall' or 'diffusive')")
    ut, Tt = (u - u0) / (dt_v * t_fac), (T - T0) / (dt_v * t_fac)
    dxm = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 4})

    gB = fem.Constant(msh, np.array([0.0, -1.0], dtype=np.float64))

    # ---- C3 BUOYANCY FIX -------------------------------------------------
    # legacy : Pr*Ra*T with T = T/T_init  ->  Ra_eff = (dT/T_init)*Ra = 1.2*Ra
    # shifted: Pr*Ra*T_star, T_star = (T - T_init)/dT  ->  Ra_eff = Ra
    if str(buoyancy) == "legacy":
        T_buoy = T
    elif str(buoyancy) == "shifted":
        T_buoy = (T - float(T_init)) / float(dT)
    else:
        raise ValueError(f"unknown --buoyancy {buoyancy!r} (use 'legacy' or 'shifted')")

    F = (
        + ufl.div(u) * q * dxm
        + ufl.dot(ut, v) * dxm
        + ufl.dot(ufl.dot(ufl.grad(u), u), v) * dxm
        + c_visc * ufl.inner(ufl.grad(u), ufl.grad(v)) * dxm
        + p * ufl.div(v) * dxm                       # PRESSURE-SIGN FIX (was + p*div(v))
        + ufl.dot(c_buoy * T_buoy * gB, v) * dxm
        + ufl.dot(Tt, th) * dxm
        + c_cond * ufl.dot(ufl.grad(T), ufl.grad(th)) * dxm
        + ufl.dot(u, ufl.grad(T)) * th * dxm
    )

    J = ufl.derivative(F, w)
    prob = NonlinearProblem(F, w, bcs, J)
    newt = NewtonSolver(msh.comm, prob)
    _atol, _rtol = newton_tols("bouss", Ra)
    newt.atol, newt.rtol, newt.max_it, newt.report = _atol, _rtol, 50, False
    newt.convergence_criterion = "residual"    # dolfinx default, stated explicitly
    ksp = newt.krylov_solver
    opts = PETSc.Options()
    pref = ksp.getOptionsPrefix()
    opts[f"{pref}ksp_type"] = "preonly"
    opts[f"{pref}pc_type"] = "lu"
    opts[f"{pref}pc_factor_mat_solver_type"] = "mumps"
    ksp.setFromOptions()

    return march(msh, W, newt, prob, w, w0, dt, dt_v, Tfinal,
                 member="bouss", nsub=3, atol=_atol, rtol=_rtol, Ra=Ra)


# ------------------- Saving -------------------
def save_and_plot(out_dir, msh, wc, wb, save_p_raw: int, save_plot: int = 1):
    def get_local_data(w_full, is_comp):
        u = w_full.sub(0).collapse()
        Tlike = w_full.sub(1).collapse()
        if is_comp:
            rho = w_full.sub(2).collapse()
            p = w_full.sub(3).collapse()
        else:
            rho = None
            p = w_full.sub(2).collapse()

        ux, uy = u.sub(0).collapse(), u.sub(1).collapse()

        data = {
            "Cux": ux.function_space.tabulate_dof_coordinates()[:, :2], "Uux": ux.x.array,
            "Cuy": uy.function_space.tabulate_dof_coordinates()[:, :2], "Uuy": uy.x.array,
            "CT":  Tlike.function_space.tabulate_dof_coordinates()[:, :2], "UT":  Tlike.x.array,
            "Cp":  p.function_space.tabulate_dof_coordinates()[:, :2], "Up":  p.x.array,
        }
        if rho is not None:
            data["Crho"] = rho.function_space.tabulate_dof_coordinates()[:, :2]
            data["Urho"] = rho.x.array
        return data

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
                if not clean_parts:
                    out[k] = np.empty((0, 2) if is_coords else 0, dtype=float)
                else:
                    out[k] = np.vstack(clean_parts) if is_coords else np.concatenate(clean_parts)
            return out

        data_c = process_gathered(data_c_parts)
        data_b = process_gathered(data_b_parts)

        if have_comp:
            Pcomp_raw = data_c["Up"].copy()
            Pcomp_pert = Pcomp_raw - Pcomp_raw.mean()
            Pcomp_pert01 = minmax01(Pcomp_pert)
        Pbq_raw   = data_b["Up"].copy()
        Pbq_pert   = Pbq_raw   - Pbq_raw.mean()
        Pbq_pert01   = minmax01(Pbq_pert)

        if have_comp:
            np.save(f"{out_dir}/coords_ux_comp.npy", data_c["Cux"]); np.save(f"{out_dir}/ux_comp.npy", data_c["Uux"])
            np.save(f"{out_dir}/coords_uy_comp.npy", data_c["Cuy"]); np.save(f"{out_dir}/uy_comp.npy", data_c["Uuy"])
            np.save(f"{out_dir}/coords_T_comp.npy",  data_c["CT"]);  np.save(f"{out_dir}/T_comp.npy",  data_c["UT"])
            np.save(f"{out_dir}/coords_p_comp.npy",  data_c["Cp"]);  np.save(f"{out_dir}/p_comp.npy", Pcomp_pert01)
            np.save(f"{out_dir}/coords_rho_comp.npy", data_c["Crho"]); np.save(f"{out_dir}/rho_comp.npy", data_c["Urho"])

        np.save(f"{out_dir}/coords_ux_bouss.npy", data_b["Cux"]); np.save(f"{out_dir}/ux_bouss.npy", data_b["Uux"])
        np.save(f"{out_dir}/coords_uy_bouss.npy", data_b["Cuy"]); np.save(f"{out_dir}/uy_bouss.npy", data_b["Uuy"])
        np.save(f"{out_dir}/coords_T_bouss.npy",  data_b["CT"]);  np.save(f"{out_dir}/T_bouss.npy",  data_b["UT"])
        np.save(f"{out_dir}/coords_p_bouss.npy",  data_b["Cp"]);  np.save(f"{out_dir}/p_bouss.npy", Pbq_pert01)

        if int(save_p_raw) == 1:
            if have_comp:
                np.save(f"{out_dir}/p_comp_raw.npy", Pcomp_raw)
                np.save(f"{out_dir}/p_comp_pert_raw.npy", Pcomp_pert)
            np.save(f"{out_dir}/p_bouss_raw.npy", Pbq_raw)
            np.save(f"{out_dir}/p_bouss_pert_raw.npy", Pbq_pert)

        if int(save_plot):
            _, _, UxB = _interp(data_b["Cux"], data_b["Uux"])
            _, _, UyB = _interp(data_b["Cuy"], data_b["Uuy"])
            _, _, TB  = _interp(data_b["CT"],  data_b["UT"])
            _, _, pB  = _interp(data_b["Cp"],  Pbq_pert01)

            sample_name = os.path.basename(out_dir)
            cmaps = ["RdBu_r", "RdBu_r", "coolwarm", "cool"]
            data_top   = [UxB, UyB, TB, pB]
            titles_top = ["Boussinesq ux", "Boussinesq uy", "Boussinesq T", "Boussinesq p"]

            if have_comp:
                _, _, UxC = _interp(data_c["Cux"], data_c["Uux"])
                _, _, UyC = _interp(data_c["Cuy"], data_c["Uuy"])
                _, _, TC  = _interp(data_c["CT"],  data_c["UT"])
                _, _, pC  = _interp(data_c["Cp"],  Pcomp_pert01)

                fig, axs = plt.subplots(2, 4, figsize=(18, 8), dpi=150, constrained_layout=True)
                fig.suptitle(f"Paired Fields Comparison ({sample_name})", fontsize=16)

                data_bot   = [UxC, UyC, TC, pC]
                titles_bot = ["Compressible ux", "Compressible uy", "Compressible T", "Compressible p"]

                for j, (im_data, title, cmap) in enumerate(zip(data_top, titles_top, cmaps)):
                    ax = axs[0, j]
                    im = ax.imshow(im_data, origin="lower", aspect="equal", cmap=cmap)
                    ax.set_title(title, fontsize=10)
                    ax.axis("off")
                    plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)

                for j, (im_data, title, cmap) in enumerate(zip(data_bot, titles_bot, cmaps)):
                    ax = axs[1, j]
                    im = ax.imshow(im_data, origin="lower", aspect="equal", cmap=cmap)
                    ax.set_title(title, fontsize=10)
                    ax.axis("off")
                    plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)

                fig.savefig(f"{out_dir}/paired_fields_2x4.png", dpi=200, bbox_inches="tight")
                plt.close(fig)
            else:
                fig, axs = plt.subplots(1, 4, figsize=(18, 4.4), dpi=150, constrained_layout=True)
                fig.suptitle(f"Boussinesq fields ({sample_name})", fontsize=16)
                for j, (im_data, title, cmap) in enumerate(zip(data_top, titles_top, cmaps)):
                    ax = axs[j]
                    im = ax.imshow(im_data, origin="lower", aspect="equal", cmap=cmap)
                    ax.set_title(title, fontsize=10)
                    ax.axis("off")
                    plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
                fig.savefig(f"{out_dir}/bouss_fields_1x4.png", dpi=200, bbox_inches="tight")
                plt.close(fig)

    comm.barrier()


# ------------------- Ra/Ma randomization -------------------
def draw_Ra_loguniform(rng: np.random.Generator, ra_min: float, ra_max: float) -> float:
    a = np.log10(float(ra_min))
    b = np.log10(float(ra_max))
    return float(10.0 ** (a + (b - a) * rng.random()))

def default_powerlaw_Ma(Ra: float, Ra_ref=1e4, Ma_ref=8.27e-4, expo=0.5) -> float:
    return float(Ma_ref * (float(Ra) / float(Ra_ref)) ** float(expo))

def map_Ra_to_Ma(Ra, map_mode, fixed_Ma, Ra_min, Ra_max, Ma_min, Ma_max) -> float:
    if fixed_Ma is not None and fixed_Ma > 0:
        return float(fixed_Ma)

    mode = (map_mode or "loglog").lower()
    Ra = float(Ra)

    if mode == "linear":
        t = (Ra - float(Ra_min)) / (float(Ra_max) - float(Ra_min) + 1e-30)
        t = float(np.clip(t, 0.0, 1.0))
        return float(Ma_min + t * (Ma_max - Ma_min))

    lRa = np.log10(max(Ra, 1e-300))
    lRa0 = np.log10(float(Ra_min))
    lRa1 = np.log10(float(Ra_max))
    t = (lRa - lRa0) / (lRa1 - lRa0 + 1e-30)
    t = float(np.clip(t, 0.0, 1.0))
    lMa0 = np.log10(max(float(Ma_min), 1e-300))
    lMa1 = np.log10(max(float(Ma_max), 1e-300))
    lMa = lMa0 + t * (lMa1 - lMa0)
    return float(10.0 ** lMa)


# ------------------- One sample run -------------------
def run_sample(out_dir: str, args, idx: int, attempt: int, Ra: float, Ma: float, seed_bc: int,
               nL: int, nR: int, nT: int, nB: int) -> bool:
    MARCH_INFO.clear()
    msh = create_mesh(args.length, args.res)
    Wc, Wb = space_comp(msh), space_bq(msh)

    wc, wc0 = fem.Function(Wc), fem.Function(Wc)
    wb, wb0 = fem.Function(Wb), fem.Function(Wb)

    bcs_c, wc0, meta_bc_c = ICBC_comp(
        msh, Wc, wc0, args.length,
        args.T_init, args.dT,
        seed_bc,
        nL, nR, nT, nB,
        args.alpha,
    )
    bcs_b, wb0, meta_bc_b = ICBC_bq(
        msh, Wb, wb0, args.length,
        args.T_init, args.dT,
        seed_bc,
        nL, nR, nT, nB,
        args.alpha,
    )

    # NOTE: Wc/wc/wc0 and ICBC_comp above are built unconditionally, so skipping
    # the compressible SOLVE changes neither the RNG stream (make_fourier_wall_T
    # seeds its own Generator per wall from seed_bc) nor the Boussinesq BCs.
    _fr = (float(args.fr) if args.fr is not None else
           (1.095 if str(args.fr_mode) == "literal"
            else float(np.sqrt(float(args.dT) / float(args.T_init)))))
    if int(args.skip_comp) == 1:
        ok_c = True
    else:
        ok_c = solve_comp(msh, Wc, wc, wc0, bcs_c, Ra, Ma, args.time, args.dt,
                          Fr=_fr)
    if not ok_c:
        return False

    ok_b = solve_bq(msh, Wb, wb, wb0, bcs_b, Ra, args.time, args.dt,
                    T_init=args.T_init, dT=args.dT, buoyancy=args.buoyancy)
    if not ok_b:
        return False

    if int(args.save_results) == 1:
        save_and_plot(out_dir, msh,
                      None if int(args.skip_comp) == 1 else wc, wb,
                      save_p_raw=args.save_p_raw, save_plot=args.save_plot)

        if rank == 0:
            meta = dict(
                id=int(idx),
                attempt=int(attempt),
                seed=int(seed_bc),
                Ra=float(Ra),
                Ma=float(Ma),
                res=int(args.res),
                length=float(args.length),
                dt=float(args.dt),
                time=float(args.time),
                T_init=float(args.T_init),
                dT=float(args.dT),
                fr_mode=str(args.fr_mode),
                fr_used=float(_fr),
                alpha=float(args.alpha),
                Pr=float(BOUSS_PR),

                # C3 v5 additions -- what the solve ACTUALLY achieved
                march=dict(MARCH_INFO),
                newton_mode=str(args.newton_mode),
                newton_seed=str(args.newton_seed),
                stopping=str(args.stopping),
                steady_tol=float(args.steady_tol),
                ra_cap=str(args.ra_cap),
                ra_cap_used=float(ra_cap_for(args, nT, nB)),
                save_p_raw=int(args.save_p_raw),
                wall_rule=str(args.wall_rule),
                wall_lam=float(args.wall_lam),
                wall_amp_frac=float(args.wall_amp_frac),

                # C3 additions
                buoyancy=str(args.buoyancy),
                bouss_scaling=str(BOUSS_SCALING),
                skip_comp=int(args.skip_comp),
                generator=os.path.basename(__file__),

                # actual numT used for THIS sample
                numT_left=int(nL),
                numT_right=int(nR),
                numT_top=int(nT),
                numT_bot=int(nB),

                # ranges used
                numT_left_min=int(args.numT_left_min),
                numT_left_max=int(args.numT_left_max),
                numT_right_min=int(args.numT_right_min),
                numT_right_max=int(args.numT_right_max),
                numT_top_min=int(args.numT_top_min),
                numT_top_max=int(args.numT_top_max),
                numT_bot_min=int(args.numT_bot_min),
                numT_bot_max=int(args.numT_bot_max),

                bc_comp=meta_bc_c,
                bc_bouss=meta_bc_b,

                map_mode=str(args.map_mode),
                fixed_Ma=float(args.fixed_Ma),
                Ra_min=float(args.Ra_min),
                Ra_max=float(args.Ra_max),
                Ma_min=float(args.Ma_min),
                Ma_max=float(args.Ma_max),
            )
            with open(os.path.join(out_dir, "meta.json"), "w") as f:
                json.dump(meta, f, indent=2)

    return True


# ------------------- Main loop -------------------
def main(args):
    apply_cli_settings(args)
    os.makedirs(args.out_root, exist_ok=True)

    if args.Ma_min is None:
        args.Ma_min = default_powerlaw_Ma(args.Ra_min, args.Ra_ref, args.Ma_ref, args.Ma_expo)
    if args.Ma_max is None:
        args.Ma_max = default_powerlaw_Ma(args.Ra_max, args.Ra_ref, args.Ma_ref, args.Ma_expo)

    if rank == 0:
        mprint(f"==> out_root={args.out_root}")
        mprint(f"==> samples: start_id={args.start_id}, nsamples={args.nsamples}, res={args.res}")
        mprint(f"==> Ra log-uniform in [{args.Ra_min}, {args.Ra_max}] | dt={args.dt} | time={args.time}")
        mprint(f"==> Ma mapping: mode={args.map_mode}, fixed_Ma={args.fixed_Ma}")
        mprint(f"==> Ma endpoints: Ma_min={args.Ma_min:.6g}, Ma_max={args.Ma_max:.6g}")
        mprint(f"==> Fourier walls: alpha(spectral decay)={args.alpha}; dial n -> (n-1) modes; n=1 -> constant")
        mprint(f"==> numT ranges: L=[{args.numT_left_min},{args.numT_left_max}] "
               f"R=[{args.numT_right_min},{args.numT_right_max}] "
               f"T=[{args.numT_top_min},{args.numT_top_max}] "
               f"B=[{args.numT_bot_min},{args.numT_bot_max}]")
        mprint("==> Legacy occurs ONLY when (numT_left==1 and numT_right==1): LR hot/cold constants; TB forced adiabatic.")
        mprint(f"==> retries: max_tries={args.max_tries}, seed_stride={args.seed_stride}, redraw_Ra_on_retry={args.redraw_Ra_on_retry}")
        mprint(f"==> NEWTON: mode={args.newton_mode} seed={args.newton_seed} "
               f"(comp atol={newton_tols('comp', 1e4)[0]:.3g} at Ra=1e4, "
               f"bouss atol={newton_tols('bouss', 1e4)[0]:.3g} at Ra=1e4, "
               f"rtol={newton_tols('comp', 1e4)[1]:.3g})")
        mprint(f"==> STOPPING: {args.stopping} "
               f"(steady_tol={args.steady_tol:g}, growth={args.steady_growth}, "
               f"zero_guard={args.steady_zero_guard})")
        mprint(f"==> Ra CAP: {args.ra_cap} (adiabatic horizontal walls "
               f"<= {args.ra_max_adiabatic:g}, any Dirichlet horizontal wall "
               f"<= {args.ra_max_dirichlet:g}, hard ceiling {RA_HARD_CEILING:g})")
        mprint(f"==> save_p_raw={args.save_p_raw} (raw pressure for BOTH members)")
        if int(args.max_tries) > 1:
            mprint(f"==> WARNING: max_tries={args.max_tries} > 1 redraws the seed on "
                   f"failure, which is how the shipped dataset silently lost its "
                   f"high-Ra samples.  v5 defaults to 1.")
        mprint(f"==> BUOYANCY MODE: {args.buoyancy} "
               f"({'Pr*Ra*T (legacy, Ra_eff=1.2*Ra)' if args.buoyancy == 'legacy' else 'Pr*Ra*(T-T_init)/dT (shifted, Ra_eff=Ra)'})"
               f" | skip_comp={args.skip_comp} | save_plot={args.save_plot}")

    ok_all = True

    for k in range(args.nsamples):
        idx = args.start_id + k
        tag = f"sample_{idx:06d}"
        out_dir = os.path.join(args.out_root, tag)

        if int(args.skip_existing) == 1 and os.path.isdir(out_dir) and looks_complete(out_dir, args.skip_comp, args.save_plot, args.save_p_raw):
            if rank == 0:
                mprint(f"[skip] {tag} complete")
            continue

        base_seed = int(args.seed0 + 10007 * idx)
        success = False

        for attempt in range(int(args.max_tries)):
            seed_bc = base_seed + int(args.seed_stride) * attempt + 4242
            rng = np.random.default_rng(seed_bc)

            # Randomize numT per wall
            nL = randint_inclusive(rng, args.numT_left_min, args.numT_left_max)
            nR = randint_inclusive(rng, args.numT_right_min, args.numT_right_max)
            nT = randint_inclusive(rng, args.numT_top_min, args.numT_top_max)
            nB = randint_inclusive(rng, args.numT_bot_min, args.numT_bot_max)

            # If legacy condition hits, force TB adiabatic (regardless of sampled nT/nB)
            if int(nL) == 1 and int(nR) == 1:
                nT = 0
                nB = 0

            # v5: the cap depends on THIS sample's horizontal wall dials, and
            # it moves only the upper limit -- one uniform is drawn either way,
            # so the RNG stream is identical to v4 and --ra_cap off reproduces it.
            ra_hi = ra_cap_for(args, nT, nB)
            Ra = draw_Ra_loguniform(rng, args.Ra_min, ra_hi)
            if attempt > 0 and int(args.redraw_Ra_on_retry) == 0:
                rng0 = np.random.default_rng(base_seed + 4242)
                Ra = draw_Ra_loguniform(rng0, args.Ra_min, ra_hi)

            # Broken-symmetry axis: dT is drawn AFTER Ra, so with --dT_min
            # unset the stream is exactly the released one.  T_init is held at
            # --T_init, hence eps = dT/T_init is the one direction that moves the
            # compressible member while leaving the Boussinesq member bit-identical.
            if args.dT_min is not None:
                assert float(args.dT_max) < 2.0 * float(args.T_init), (
                    "need Tc = T_init - dT/2 > 0 for the ideal-gas EOS; "
                    f"got dT_max={args.dT_max}, T_init={args.T_init}")
                args.dT = float(rng.uniform(float(args.dT_min), float(args.dT_max)))

            Ma = map_Ra_to_Ma(
                Ra=Ra,
                map_mode=args.map_mode,
                fixed_Ma=args.fixed_Ma,
                Ra_min=args.Ra_min,
                Ra_max=args.Ra_max,
                Ma_min=args.Ma_min,
                Ma_max=args.Ma_max,
            )

            if rank == 0:
                mprint(f"\n==> {tag} attempt {attempt+1}/{args.max_tries}: seed={seed_bc}, "
                       f"numT(L,R,T,B)=({nL},{nR},{nT},{nB}), Ra={Ra:.6g}, Ma={Ma:.6g}, alpha={args.alpha}")

            wipe_dir_rank0(out_dir)

            try:
                success = run_sample(out_dir, args, idx, attempt, Ra, Ma, seed_bc, nL, nR, nT, nB)
            except Exception as e:
                success = False
                if rank == 0:
                    mprint(f"[WARN] {tag} crashed on attempt {attempt+1}: {repr(e)}")

            comm.barrier()

            if success and (not int(args.save_results) or looks_complete(out_dir, args.skip_comp, args.save_plot, args.save_p_raw)):
                if rank == 0:
                    mprint(f"[OK] {tag} done")
                break

            if rank == 0:
                mprint(f"[FAIL] {tag} attempt {attempt+1} failed; retrying...")

        if not success:
            ok_all = False
            if rank == 0:
                mprint(f"[ERROR] {tag} failed after {args.max_tries} tries")
                # v5: failures are RECORDED, never silently redrawn.  The released
                # driver's seed redraw is why the shipped dataset tops out at
                # 2.1e6 while the sweep it came from claimed 1e8.
                try:
                    rec = dict(id=int(idx), tag=tag, seed=int(seed_bc),
                               Ra=float(Ra), Ma=float(Ma),
                               numT=[int(nL), int(nR), int(nT), int(nB)],
                               ra_cap_used=float(ra_cap_for(args, nT, nB)),
                               max_tries=int(args.max_tries),
                               march=dict(MARCH_INFO))
                    with open(os.path.join(args.out_root, "failures.jsonl"), "a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                except Exception as exc:
                    mprint(f"[WARN] could not record the failure of {tag}: {exc!r}")

    return ok_all


if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    # dataset loop
    ap.add_argument("--out_root", type=str, default="./dataset_pair_fourierBC")
    ap.add_argument("--nsamples", type=int, default=200)
    ap.add_argument("--start_id", type=int, default=0)
    ap.add_argument("--seed0", type=int, default=12345)
    ap.add_argument("--skip_existing", type=int, default=1)

    # mesh / physics
    ap.add_argument("--length", type=float, default=1.0)
    ap.add_argument("--aspect", type=float, default=1.0,
                    help="domain width / height")
    ap.add_argument("--res", type=int, default=64)

    # time integration
    ap.add_argument("--time", type=float, default=30.0)
    ap.add_argument("--dt", type=float, default=0.05)

    # thermal setup
    ap.add_argument("--T_init", type=float, default=1.0)
    ap.add_argument("--dT", type=float, default=1.2)
    ap.add_argument("--dT_min", type=float, default=None,
                    help="If set, dT is drawn uniformly on [dT_min, dT_max] for THIS "
                         "sample from the same per-sample rng stream, immediately "
                         "after the Ra draw, so the Ra stream is untouched.  T_init "
                         "stays at --T_init, hence eps = dT/T_init is the "
                         "broken-symmetry axis of the compressible model: the "
                         "Boussinesq member is invariant to it to machine precision.  "
                         "Requires dT_max < 2*T_init.")
    ap.add_argument("--dT_max", type=float, default=None)
    ap.add_argument("--fr_mode", type=str, default="derived",
                    choices=["derived", "literal"],
                    help="Froude number of the compressible member.  In this "
                         "non-dimensionalisation Fr^2 = beta*dT = dT/T_init "
                         "IDENTICALLY, so Fr is NOT a free parameter: the released "
                         "literal 1.095 is sqrt(1.2), right only at dT=1.2, and at "
                         "dT=1.8 it silently runs the compressible member at "
                         "Ra_eff = 1.5*Ra.  Same options and same default as "
                         "genData_3d.py.  An explicit --fr overrides both.")
    ap.add_argument("--fr", type=float, default=None,
                    help="Froude number of the compressible member.  None => 1.095 "
                         "(the released hard-coded value).  Set explicitly to sweep the "
                         "gravity/compressibility broken-symmetry axis while keeping Ra, "
                         "Ma and the boundary conditions bit-identical.")

    # Fourier smoothness (spectral decay exponent, alpha > 1/2)
    ap.add_argument("--alpha", type=float, default=1.5)

    # Prandtl number of the working fluid (0.71 = air, the released default; 4.38 = water at 20 C)
    ap.add_argument("--Pr", type=float, default=0.71)

    # numT ("number of temperatures") ranges (inclusive)
    # For an active wall, dial n maps to (n-1) Fourier modes: n=1 -> constant wall.
    # Left/Right should be >=1 (Dirichlet always); we clamp in code.
    ap.add_argument("--numT_left_min", type=int, default=1)
    ap.add_argument("--numT_left_max", type=int, default=6)
    ap.add_argument("--numT_right_min", type=int, default=1)
    ap.add_argument("--numT_right_max", type=int, default=6)

    # Top/Bottom can be 0 (adiabatic) or >0 (smooth Dirichlet)
    ap.add_argument("--numT_top_min", type=int, default=0)
    ap.add_argument("--numT_top_max", type=int, default=6)
    ap.add_argument("--numT_bot_min", type=int, default=0)
    ap.add_argument("--numT_bot_max", type=int, default=6)

    # Ra randomization + Ma mapping
    ap.add_argument("--Ra_min", type=float, default=1e2)
    ap.add_argument("--Ra_max", type=float, default=3e6,
                    help="v5 default 3e6 (was 1e6).  The Ma(Ra) law is invariant "
                         "to this endpoint under --map_mode loglog.")
    ap.add_argument("--ra_cap", type=str, default="v5", choices=["v5", "off"],
                    help="v5: cap Ra per sample on the horizontal wall dials. "
                         "off: reproduce v4 (draw on the full [Ra_min, Ra_max]).")
    ap.add_argument("--ra_max_adiabatic", type=float, default=3e6,
                    help="cap when BOTH horizontal dials are 0 (adiabatic)")
    ap.add_argument("--ra_max_dirichlet", type=float, default=2e6,
                    help="cap when ANY horizontal wall is Dirichlet: the "
                         "conducting-wall Hopf bifurcation sits at 2.08e6")
    ap.add_argument("--map_mode", type=str, default="loglog")   # loglog | linear
    ap.add_argument("--fixed_Ma", type=float, default=-1.0)     # if >0 overrides mapping

    ap.add_argument("--Ma_min", type=float, default=None)
    ap.add_argument("--Ma_max", type=float, default=None)
    ap.add_argument("--Ra_ref", type=float, default=1e4)
    ap.add_argument("--Ma_ref", type=float, default=8.27e-4)
    ap.add_argument("--Ma_expo", type=float, default=0.5)

    # saving
    ap.add_argument("--save_results", type=int, default=1)
    ap.add_argument("--save_p_raw", type=int, default=1,
                    help="v5 default 1: store p_comp_raw.npy AND p_bouss_raw.npy "
                         "(plus the mean-removed variants) next to the min-max "
                         "normalised channels, so the pressure comparison needs "
                         "no reconstruction ruler.")
    ap.add_argument("--save_plot", type=int, default=1)

    # ---- C3 additions ----
    # buoyancy: 'shifted' = Pr*Ra*(T - T_init)/dT  (correct, Ra_eff = Ra)
    #           'legacy'  = Pr*Ra*T                (as released, Ra_eff = 1.2*Ra)
    # ---- v5: Newton tolerance -------------------------------------------
    ap.add_argument("--newton_mode", type=str, default="scale_aware",
                    choices=["scale_aware", "released"],
                    help="scale_aware: rtol=1e-30 (the relative exit is spurious) "
                         "and atol scaled to each member's residual scale "
                         "(comp 1e-8*(1e4/Ra), bouss 1e-10*(Ra/1e4)).  "
                         "released: 1e-9/1e-9 (comp), 1e-7/1e-7 (bouss).")
    ap.add_argument("--atol_scale", type=float, default=1.0,
                    help="TEST DIAL: multiplies the computed atol.  A large value "
                         "makes the zero-Newton-iteration trap fire on demand.")
    ap.add_argument("--newton_seed", type=str, default="w0",
                    choices=["w0", "zero"],
                    help="w0: seed the Boussinesq Newton solve with the previous "
                         "state, as the compressible one already does.  zero: the "
                         "released behaviour -- start every step from T = 0, whose "
                         "buoyancy force grows with Ra and breaks the solve above "
                         "Ra ~ 5e5.")

    # ---- v5: steady-state stopping ---------------------------------------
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
    ap.add_argument("--steady_dt_ramp", type=str, default="freefall",
                    choices=["freefall", "off"],
                    help="freefall: start the Boussinesq march at "
                         "min(--dt, c/sqrt(Ra*Pr)), the buoyant crossing time, "
                         "then grow.  off: start at --dt, the released value, "
                         "which cold-starts only up to Ra ~ 5e5.")
    ap.add_argument("--steady_dt_start_freefall", type=float, default=1.0,
                    help="the c in c/sqrt(Ra*Pr)")
    ap.add_argument("--steady_zero_accept", type=float, default=1e-3,
                    help="largest per-step change a VERIFIED zero-iteration exit "
                         "may have decayed to before it")

    ap.add_argument("--wall_rule", type=str, default="antithetic",
                    choices=["antithetic", "shipped"],
                    help="antithetic: mu placed symmetrically about T0 (v4). "
                         "shipped: the original independent per-wall draw.")
    ap.add_argument("--wall_lam", type=float, default=1.0,
                    help="fraction of the admissible mean separation used")
    ap.add_argument("--wall_amp_frac", type=float, default=1.0,
                    help="A ~ U(0, wall_amp_frac * dT/2).  1.0 keeps the shipped "
                         "rule's wall-shape amplitude; lowering it trades wall "
                         "shape for drive one-for-one.")
    ap.add_argument("--buoyancy", type=str, default="shifted", choices=["legacy", "shifted"])
    # skip_comp: 1 = build the compressible spaces/ICs/BCs but do not solve
    ap.add_argument("--skip_comp", type=int, default=0)

    # retries
    ap.add_argument("--max_tries", type=int, default=1,
                    help="v5 default 1.  >1 redraws the SEED on failure, which "
                         "silently deletes the hard samples from the dataset; "
                         "failures are appended to <out_root>/failures.jsonl.")
    ap.add_argument("--seed_stride", type=int, default=1000000)
    ap.add_argument("--redraw_Ra_on_retry", type=int, default=1)

    args = ap.parse_args()
    # v5: every CLI-driven global is bound by apply_cli_settings(), called at the
    # top of main().  It uses a `global` statement inside a FUNCTION body, which
    # is legal, instead of v4's module-scope assignment -- and it means an
    # importer that calls main(args) gets the same settings as the CLI does.
    ok = main(args)
    sys.exit(0 if ok else 1)