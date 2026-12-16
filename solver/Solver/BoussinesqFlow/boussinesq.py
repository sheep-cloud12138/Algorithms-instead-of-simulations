import sys
import os
import argparse
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import mesh, fem
from dolfinx.mesh import CellType
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.nls.petsc import NewtonSolver
from dolfinx.log import set_log_level, LogLevel
import ufl

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "VisualizeResults"))
import visualization as viz

# Global Config
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
set_log_level(LogLevel.WARNING)

def mprint(*args):
    if rank == 0:
        print(*args, flush=True)

# ============================================================================
# Mesh & Spaces
# ============================================================================
def create_mesh(L, res, ndim=2):

    if ndim == 2:
        return mesh.create_rectangle(
            comm, 
            [np.array([0.0, 0.0]), np.array([L, L])],
            [res, res], 
            cell_type=CellType.triangle
        )
    elif ndim == 3:
        return mesh.create_box(
            comm,
            [np.array([0.0, 0.0, 0.0]), np.array([L, L, L])],
            [res, res, res],
            cell_type=CellType.hexahedron
        )
    else:
        raise ValueError(f"ndim must be 2 or 3, got {ndim}")

def create_function_space(msh):
    P2_vec = ufl.VectorElement("Lagrange", msh.ufl_cell(), 2)
    P1_sca = ufl.FiniteElement("Lagrange", msh.ufl_cell(), 1)
    # Mixed Space: [u, T, p]
    mixed_el = ufl.MixedElement([P2_vec, P1_sca, P1_sca])
    return fem.FunctionSpace(msh, mixed_el)

# ============================================================================
# ICs & BCs
# ============================================================================
def setup_ics_bcs(msh, W, L, T_init, dT):
    
    Vu, _ = W.sub(0).collapse()
    VT, _ = W.sub(1).collapse()
    Vp, _ = W.sub(2).collapse()
    
    ndim = msh.geometry.dim
    
    # 1. Initial Conditions
    w0 = fem.Function(W)
    w0.sub(0).interpolate(lambda x: np.zeros((ndim, x.shape[1])))
    w0.sub(1).interpolate(lambda x: np.full((1, x.shape[1]), T_init))
    w0.sub(2).interpolate(lambda x: np.zeros((1, x.shape[1])))

    # 2. Boundary Conditions
    fdim = msh.topology.dim - 1
    
    # No-slip all walls
    if ndim == 2:
        facets_wall = mesh.locate_entities_boundary(msh, fdim, lambda x: 
            np.isclose(x[0], 0) | np.isclose(x[0], L) | np.isclose(x[1], 0) | np.isclose(x[1], L))
        # Hot/Cold walls
        facets_L = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], 0))
        facets_R = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], L))
    elif ndim == 3:
        facets_wall = mesh.locate_entities_boundary(msh, fdim, lambda x: 
            np.isclose(x[0], 0) | np.isclose(x[0], L) | 
            np.isclose(x[1], 0) | np.isclose(x[1], L) | 
            np.isclose(x[2], 0) | np.isclose(x[2], L))
        # Hot/Cold walls (x=0 is hot, x=L is cold)
        facets_L = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], 0))
        facets_R = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], L))
    
    dofs_u = fem.locate_dofs_topological((W.sub(0), Vu), fdim, facets_wall)
    bc_u = fem.dirichletbc(fem.Function(Vu), dofs_u, W.sub(0))

    # Temperature boundary conditions
    T_hot, T_cold = fem.Function(VT), fem.Function(VT)
    T_hot.x.array[:] = T_init + 0.5*dT
    T_cold.x.array[:] = T_init - 0.5*dT
    
    bc_TL = fem.dirichletbc(T_hot,  fem.locate_dofs_topological((W.sub(1), VT), fdim, facets_L), W.sub(1))
    bc_TR = fem.dirichletbc(T_cold, fem.locate_dofs_topological((W.sub(1), VT), fdim, facets_R), W.sub(1))

    # Pressure Point Constraint (to fix the nullspace)
    if ndim == 2:
        vtx0 = mesh.locate_entities_boundary(msh, 0, lambda x: np.isclose(x[0], 0) & np.isclose(x[1], 0))
    else:  # ndim == 3
        vtx0 = mesh.locate_entities_boundary(msh, 0, lambda x: np.isclose(x[0], 0) & np.isclose(x[1], 0) & np.isclose(x[2], 0))
    
    pdofs = fem.locate_dofs_topological((W.sub(2), Vp), 0, vtx0)
    bc_p = fem.dirichletbc(fem.Function(Vp), pdofs, W.sub(2))

    return [bc_u, bc_TL, bc_TR, bc_p], w0

# ============================================================================
# Solver
# ============================================================================
def solve_system(msh, W, w0, bcs, args, T_init=1.0, dT=1.2):
    """Boussinesq natural convection in the buoyancy (free-fall) scaling of the paper (Section 3.1, Appendix A):
    velocity scale U = sqrt(g*beta*dT*L), the same scale as the compressible solver, so that the two models share one
    unit system.  Non-dimensional coefficients: viscous sqrt(Pr/Ra) = 1/Re, buoyancy 1 (acting on (T - T_init)/dT),
    conduction 1/sqrt(Ra*Pr) = 1/(Re*Pr).  Time (--time, --dt) is in free-fall units L/U; the thermal-diffusion
    (de Vahl Davis) convention U = alpha/L is recovered by u * sqrt(Ra*Pr), p * Ra*Pr, t / sqrt(Ra*Pr)."""
    # Solver Parameters
    Ra, dt, T_final = args.Ra, args.dt, args.time
    Pr = 0.71
    k_ff = float(np.sqrt(Ra * Pr))                 # sqrt(Ra*Pr): U_freefall / U_diffusive
    c_visc, c_cond = Pr / k_ff, 1.0 / k_ff         # sqrt(Pr/Ra), 1/sqrt(Ra*Pr)
    
    ndim = msh.geometry.dim
    
    dx = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 4})
    w = fem.Function(W)
    w.x.array[:] = w0.x.array
    
    # Trial & Test Functions
    u, T, p = ufl.split(w)
    u0, T0, p0 = ufl.split(w0)
    v, th, q = ufl.TestFunctions(W)

    ut = (u - u0) / dt
    Tt = (T - T0) / dt
    
    if ndim == 2:
        gvec = fem.Constant(msh, np.array([0.0, -1.0], dtype=np.float64))
    else:  
        gvec = fem.Constant(msh, np.array([0.0, -1.0, 0.0], dtype=np.float64))

    # 1. Continuity (Mass)
    Fmass = -ufl.div(u) * q * dx
    
    # 2. Momentum (Boussinesq Approximation)
    Fmomentum = (ufl.dot(ut, v) * dx 
                 + ufl.dot(ufl.dot(ufl.grad(u), u), v) * dx 
                 + c_visc * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx 
                 - p * ufl.div(v) * dx 
                 + ufl.dot((T - T_init) / dT * gvec, v) * dx)     # buoyancy on the shifted temperature, coefficient 1
    
    # 3. Energy
    Fenergy = (Tt * th * dx 
               + c_cond * ufl.dot(ufl.grad(T), ufl.grad(th)) * dx 
               - ufl.dot(u * T, ufl.grad(th)) * dx)

    F = Fmass + Fmomentum + Fenergy

    # Nonlinear Solver Setup
    problem = NonlinearProblem(F, w, bcs, ufl.derivative(F, w))
    solver = NewtonSolver(msh.comm, problem)
    solver.rtol = 1e-9
    solver.atol = 1e-9 / k_ff          # the residual is 1/sqrt(Ra*Pr) smaller in free-fall units than in the diffusive ones
    
    ksp = solver.krylov_solver
    opts = PETSc.Options(); pref = ksp.getOptionsPrefix()
    opts[f"{pref}ksp_type"], opts[f"{pref}pc_type"] = "preonly", "lu"
    opts[f"{pref}pc_factor_mat_solver_type"] = "mumps"
    ksp.setFromOptions()

    # Loop
    num_steps = int(round(T_final / dt))
    mprint(f"  [Solving] {num_steps} steps...")
    for i in range(num_steps):
        solver.solve(w)
        w0.x.array[:] = w.x.array
    return w

# ============================================================================
# Main
# ============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ndim", type=int, default=2, help="Dimension (2 or 3)")
    parser.add_argument("--res", type=int, default=32)
    parser.add_argument("--Ra", type=float, default=1e4)
    parser.add_argument("--time", type=float, default=None,
                        help="final time in free-fall units L/U (default: 10 diffusive times, i.e. 10*sqrt(Ra*Pr))")
    parser.add_argument("--dt", type=float, default=None,
                        help="time step in free-fall units (default: 0.01 diffusive times, i.e. 0.01*sqrt(Ra*Pr))")
    parser.add_argument("--out_dir", type=str, default="results_bouss")
    args = parser.parse_args()

    # Validate dimension
    if args.ndim not in [2, 3]:
        raise ValueError(f"ndim must be 2 or 3, got {args.ndim}")

    k_ff = float(np.sqrt(args.Ra * 0.71))
    if args.time is None:
        args.time = 10.0 * k_ff
    if args.dt is None:
        args.dt = 0.01 * k_ff
    viz.clear_folder(args.out_dir)
    mprint(f"\n>>> Running {args.ndim}D Boussinesq (free-fall scaling): Ra={args.Ra:.1e}, time={args.time:.4g}, dt={args.dt:.4g}")

    msh = create_mesh(1.0, args.res, ndim=args.ndim)
    W = create_function_space(msh)
    bcs, w0 = setup_ics_bcs(msh, W, 1.0, 1.0, 1.2)
    
    w = solve_system(msh, W, w0, bcs, args)
    
    mprint(f"  [Output] Generating Boussinesq summary plot in {args.out_dir}")
    
    # Plot results based on dimension
    if args.ndim == 2:
        viz.save_bouss_2d(args.out_dir, w)
    elif args.ndim == 3:
        viz.save_bouss_3d(args.out_dir, w, args.Ra)
    
    mprint(">>> Done.")

if __name__ == "__main__":
    main()
