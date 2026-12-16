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

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
set_log_level(LogLevel.WARNING)

def mprint(*args):
    if rank == 0:
        print(*args, flush=True)

# ============================================================================
# Mesh creation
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
    """Create mixed function space [u, e, rho, p]."""
    P2_vec = ufl.VectorElement("Lagrange", msh.ufl_cell(), 2)
    P1_sca = ufl.FiniteElement("Lagrange", msh.ufl_cell(), 1)
    mixed_el = ufl.MixedElement([P2_vec, P1_sca, P1_sca, P1_sca])
    return fem.FunctionSpace(msh, mixed_el)

# ============================================================================
# Initial and boundary conditions
# ============================================================================
def setup_ics_bcs(msh, W, L, T_init, dT):
    Vu, _ = W.sub(0).collapse()
    Ve, _ = W.sub(1).collapse()
    
    ndim = msh.geometry.dim
    
    # Initial Conditions
    w0 = fem.Function(W)
    w0.sub(0).interpolate(lambda x: np.zeros((ndim, x.shape[1])))
    w0.sub(1).interpolate(lambda x: np.full((1, x.shape[1]), T_init))
    w0.sub(2).interpolate(lambda x: np.full((1, x.shape[1]), 1.0/T_init))
    w0.sub(3).interpolate(lambda x: np.zeros((1, x.shape[1])))

    fdim = msh.topology.dim - 1
    
    # No-slip boundary condition on all walls
    if ndim == 2:
        facets_wall = mesh.locate_entities_boundary(
            msh, fdim, 
            lambda x: np.isclose(x[0], 0) | np.isclose(x[0], L) | 
                      np.isclose(x[1], 0) | np.isclose(x[1], L)
        )
        # Hot/Cold walls (x=0 is hot, x=L is cold)
        facets_L = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], 0))
        facets_R = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], L))
        
    elif ndim == 3:
        facets_wall = mesh.locate_entities_boundary(
            msh, fdim,
            lambda x: np.isclose(x[0], 0) | np.isclose(x[0], L) |
                      np.isclose(x[1], 0) | np.isclose(x[1], L) |
                      np.isclose(x[2], 0) | np.isclose(x[2], L)
        )
        # Hot/Cold walls (x=0 is hot, x=L is cold)
        facets_L = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], 0))
        facets_R = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], L))
    
    dofs_u = fem.locate_dofs_topological((W.sub(0), Vu), fdim, facets_wall)
    bc_u = fem.dirichletbc(fem.Function(Vu), dofs_u, W.sub(0))

    # Temperature boundary conditions
    T_hot, T_cold = fem.Function(Ve), fem.Function(Ve)
    T_hot.x.array[:] = T_init + 0.5*dT
    T_cold.x.array[:] = T_init - 0.5*dT
    
    bc_TL = fem.dirichletbc(
        T_hot,
        fem.locate_dofs_topological((W.sub(1), Ve), fdim, facets_L),
        W.sub(1)
    )
    bc_TR = fem.dirichletbc(
        T_cold,
        fem.locate_dofs_topological((W.sub(1), Ve), fdim, facets_R),
        W.sub(1)
    )

    return [bc_u, bc_TL, bc_TR], w0

# ============================================================================
# Solver
# ============================================================================
def solve_system(msh, W, w0, bcs, args):
    # Solver Parameters
    Ra, Ma, dt, T_final = args.Ra, args.Ma, args.dt, args.time
    Pr, gamma, Fr = 0.71, 1.4, 1.095
    Re = (Ra / Pr)**0.5
    
    ndim = msh.geometry.dim
    
    dx = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 4})
    w = fem.Function(W)
    w.x.array[:] = w0.x.array
    
    # Trial & Test Functions
    u, e, rho, p = ufl.split(w)
    u0, e0, rho0, p0 = ufl.split(w0)
    v, we, wr, q = ufl.TestFunctions(W)

    rhot, rhoUt = (rho-rho0)/dt, (rho*u-rho0*u0)/dt
    alpha_ke = 0.5 * gamma * (gamma-1) * (Ma**2)
    rhoEt = (rho*(e+alpha_ke*ufl.dot(u,u)) - rho0*(e0+alpha_ke*ufl.dot(u0,u0))) / dt
    
    if ndim == 2:
        gvec = fem.Constant(msh, np.array([0.0, -1.0], dtype=np.float64))
        sigma = (ufl.nabla_grad(u) + ufl.nabla_grad(u).T) - (2.0/3.0)*ufl.div(u)*ufl.Identity(2)
    else:  # ndim == 3
        gvec = fem.Constant(msh, np.array([0.0, -1.0, 0.0], dtype=np.float64))
        sigma = (ufl.nabla_grad(u) + ufl.nabla_grad(u).T) - (2.0/3.0)*ufl.div(u)*ufl.Identity(3)
    
    Pwork = (gamma-1) * (gamma*(Ma**2)*p + 1.0)

    # 1. Mass
    Fmass = rhot*q*dx + ufl.dot(ufl.div(rho*u), q)*dx
    # 2. Momentum
    Fmomentum = (ufl.dot(rhoUt, v)*dx + ufl.dot(ufl.div(ufl.outer(rho*u, u)), v)*dx 
                 - p*ufl.div(v)*dx + (1/Re)*ufl.inner(sigma, ufl.nabla_grad(v))*dx 
                 - (1.0/Fr**2)*ufl.dot(rho*gvec, v)*dx)
    # 3. Energy
    Fenergy = (ufl.dot(rhoEt, we)*dx + ufl.dot(ufl.div(rho*(e+alpha_ke*ufl.dot(u,u))*u), we)*dx 
               + (gamma/(Re*Pr))*ufl.dot(ufl.grad(e), ufl.grad(we))*dx 
               - ufl.dot(Pwork*u, ufl.grad(we))*dx 
               + (gamma*(gamma-1)*(Ma**2)/Re)*ufl.inner(ufl.dot(sigma, u), ufl.grad(we))*dx 
               - (gamma*(gamma-1)*(Ma**2)/Fr**2)*ufl.dot(rho*gvec, u)*we*dx)
    # 4. EOS
    Fstate = ((gamma*(Ma**2)*p + 1.0) - rho*e)*wr*dx

    F = Fmass + Fmomentum + Fenergy + Fstate

    # Nonlinear Solver Setup
    problem = NonlinearProblem(F, w, bcs, ufl.derivative(F, w))
    solver = NewtonSolver(msh.comm, problem)
    solver.atol = solver.rtol = 1e-9
    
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
    parser = argparse.ArgumentParser(description="Compressible flow solver")
    parser.add_argument("--ndim", type=int, default=2, help="Dimension (2 or 3)")
    parser.add_argument("--res", type=int, default=32, help="Mesh resolution")
    parser.add_argument("--Ra", type=float, default=1e4, help="Rayleigh number")
    parser.add_argument("--Ma", type=float, default=8.27e-4, help="Mach number")
    parser.add_argument("--time", type=float, default=0.1, help="Total simulation time")
    parser.add_argument("--dt", type=float, default=0.05, help="Time step")
    parser.add_argument("--out_dir", type=str, default="results", help="Output directory")
    
    args = parser.parse_args()

    # Validate dimension
    if args.ndim not in [2, 3]:
        raise ValueError(f"ndim must be 2 or 3, got {args.ndim}")

    # Clear output directory
    viz.clear_folder(args.out_dir)
    
    mprint(f"\n>>> Running {args.ndim}D Compressible: Ra={args.Ra:.1e}, Ma={args.Ma:.1e}")

    mprint(f"Creating {args.ndim}D mesh...")
    msh = create_mesh(1.0, args.res, ndim=args.ndim)
    
    mprint("Creating function spaces...")
    W = create_function_space(msh)
    
    mprint("Setting up initial and boundary conditions...")
    bcs, w0 = setup_ics_bcs(msh, W, 1.0, 1.0, 1.2)
    
    mprint("Solving system...")
    w = solve_system(msh, W, w0, bcs, args)
    
    mprint(f"[Output] Generating Compressible summary plot in {args.out_dir}")
    
    # Plot results 
    if args.ndim == 2:
        viz.save_comp_2d(args.out_dir, w)
    elif args.ndim == 3:
        viz.save_comp_3d(args.out_dir, w, args.Ra)
    
    mprint("Done!")

if __name__ == "__main__":
    main()
