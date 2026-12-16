import os, sys, glob, argparse, warnings
warnings.filterwarnings("ignore")

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import mesh, fem
from dolfinx.mesh import CellType
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.nls.petsc import NewtonSolver
from dolfinx.log import set_log_level, LogLevel
import ufl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.spatial import QhullError

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
set_log_level(LogLevel.WARNING)

def mprint(*a):
    if rank == 0:
        print(*a, flush=True)

def clear_folder(folder_name):
    if rank == 0:
        os.makedirs(folder_name, exist_ok=True)
        for f in glob.glob(os.path.join(folder_name, "*")):
            try: os.remove(f)
            except Exception: pass
    comm.barrier()

def _interp(coords, vals, Nx=256, Ny=256, method="linear"):
    coords = np.asarray(coords, float)
    vals = np.asarray(vals, float)
    if coords.size == 0:
        Xg, Yg = np.meshgrid(np.linspace(0,1,2), np.linspace(0,1,2))
        return Xg, Yg, np.zeros_like(Xg)

    x, y = coords[:,0], coords[:,1]
    Xg, Yg = np.meshgrid(np.linspace(x.min(), x.max(), Nx),
                         np.linspace(y.min(), y.max(), Ny), indexing="xy")
    try:
        Z = griddata(coords[:,:2], vals, (Xg, Yg), method=method)
    except QhullError:
        Z = None

    if Z is None or np.isnan(Z).any():
        Z2 = griddata(coords[:,:2], vals, (Xg, Yg), method="nearest")
        Z = Z if Z is not None else Z2
        Z = np.where(np.isnan(Z), Z2, Z)
    return Xg, Yg, Z


def create_mesh(L, res):
    return mesh.create_rectangle(comm, [np.array([0.0, 0.0]), np.array([L, L])],
                                 [res, res], cell_type=CellType.triangle)

def space_comp(msh):
    P2 = ufl.VectorElement("Lagrange", msh.ufl_cell(), 2)
    P1 = ufl.FiniteElement("Lagrange", msh.ufl_cell(), 1)
    return fem.FunctionSpace(msh, ufl.MixedElement([P2, P1, P1, P1]))

def space_bq(msh):
    P2 = ufl.VectorElement("Lagrange", msh.ufl_cell(), 2)
    P1 = ufl.FiniteElement("Lagrange", msh.ufl_cell(), 1)
    return fem.FunctionSpace(msh, ufl.MixedElement([P2, P1, P1]))

def _rand_wall_1D(Tspace, axis, base, eps, seed, N_modes, decay=0.6):
    eps = float(np.clip(eps, 0.0, 0.5))
    rng = np.random.default_rng(int(seed))
    k = np.arange(1, N_modes + 1, dtype=float)
    a, b = rng.standard_normal(N_modes), rng.standard_normal(N_modes)
    phi, psi = 2 * np.pi * rng.random(N_modes), 2 * np.pi * rng.random(N_modes)
    def Tw_fun(X):
        s = X[1] if axis == "y" else X[0]
        Ks = 2 * np.pi * np.outer(s, k)
        series = (a * np.cos(Ks + phi) + b * np.sin(Ks + psi)) / (k ** decay)
        g = np.sum(series, axis=1)
        g -= g.mean()
        g /= (np.max(np.abs(g)) + 1e-15)
        return (base * (1.0 + eps * g)).reshape(1, -1)
    Tw = fem.Function(Tspace)
    Tw.interpolate(Tw_fun)
    return Tw

def make_wall_Ts(Tspace, msh, L, Tbase, dT, seed, modes, le, re, te, be):
    TL = _rand_wall_1D(Tspace, "y", Tbase, le, seed + 11, modes)
    TR = _rand_wall_1D(Tspace, "y", Tbase, re, seed + 29, modes)
    TB = _rand_wall_1D(Tspace, "x", Tbase, be, seed + 53, modes)
    TT = _rand_wall_1D(Tspace, "x", Tbase, te, seed + 71, modes)
    Tmin, Tmax = Tbase - 0.5 * dT, Tbase + 0.5 * dT
    for Tw in (TL, TR, TB, TT): np.clip(Tw.x.array, Tmin, Tmax, out=Tw.x.array)
    coords = Tspace.tabulate_dof_coordinates()
    ctol = 1e-12
    for cx, cy in [(0, 0), (0, L), (L, 0), (L, L)]:
        sel = np.where(np.isclose(coords[:, 0], cx, atol=ctol) & np.isclose(coords[:, 1], cy, atol=ctol))[0]
        if sel.size:
            v = np.mean([Tw.x.array[sel[0]] for Tw in (TL, TR, TB, TT)])
            for Tw in (TL, TR, TB, TT): Tw.x.array[sel] = float(np.clip(v, Tmin, Tmax))
    return TL, TR, TB, TT

def ICBC_comp(msh, W, w0, L, T_init, dT, seed, modes, le, re, te, be):
    Vu, _ = W.sub(0).collapse()
    Ve, _ = W.sub(1).collapse()
    w0.x.array[:] = 0.0
    w0.sub(0).interpolate(lambda X: np.zeros((msh.geometry.dim, X.shape[1])))
    w0.sub(1).interpolate(lambda X: np.full((1, X.shape[1]), float(T_init)))
    w0.sub(2).interpolate(lambda X: np.full((1, X.shape[1]), 1.0 / float(T_init))) # rho ~ 1/T
    w0.sub(3).interpolate(lambda X: np.zeros((1, X.shape[1])))
    def walls(x): return (np.isclose(x[0], 0, 1e-12) | np.isclose(x[0], L, 1e-12) |
                          np.isclose(x[1], 0, 1e-12) | np.isclose(x[1], L, 1e-12))
    fdim = msh.topology.dim - 1
    wfac = mesh.locate_entities_boundary(msh, fdim, walls)
    dof_u = fem.locate_dofs_topological((W.sub(0), Vu), fdim, wfac)
    u_bc = fem.Function(Vu); u_bc.x.array[:] = 0.0
    bc_u = fem.dirichletbc(u_bc, dof_u, W.sub(0))
    TL, TR, TB, TT = make_wall_Ts(Ve, msh, L, float(T_init), dT, seed, modes, le, re, te, be)
    bcs = [bc_u]
    for Tw, loc_fn in [(TL, lambda x: np.isclose(x[0], 0, 1e-12)),
                       (TR, lambda x: np.isclose(x[0], L, 1e-12)),
                       (TB, lambda x: np.isclose(x[1], 0, 1e-12)),
                       (TT, lambda x: np.isclose(x[1], L, 1e-12))]:
        dof = fem.locate_dofs_topological((W.sub(1), Ve), fdim, mesh.locate_entities_boundary(msh, fdim, loc_fn))
        bcs.append(fem.dirichletbc(Tw, dof, W.sub(1)))
    return bcs, w0

def ICBC_bq(msh, W, w0, L, T_init, dT, seed, modes, le, re, te, be):
    Vu, _ = W.sub(0).collapse()
    VT, _ = W.sub(1).collapse()
    Vp, _ = W.sub(2).collapse()
    w0.x.array[:] = 0.0
    w0.sub(0).interpolate(lambda X: np.zeros((msh.geometry.dim, X.shape[1])))
    w0.sub(1).interpolate(lambda X: np.full((1, X.shape[1]), float(T_init)))
    w0.sub(2).interpolate(lambda X: np.zeros((1, X.shape[1])))
    def walls(x): return (np.isclose(x[0], 0, 1e-12) | np.isclose(x[0], L, 1e-12) |
                          np.isclose(x[1], 0, 1e-12) | np.isclose(x[1], L, 1e-12))
    fdim = msh.topology.dim - 1
    wall = mesh.locate_entities_boundary(msh, fdim, walls)
    dof_u = fem.locate_dofs_topological((W.sub(0), Vu), fdim, wall)
    u_bc = fem.Function(Vu); u_bc.x.array[:] = 0.0
    bc_u = fem.dirichletbc(u_bc, dof_u, W.sub(0))
    TL, TR, TB, TT = make_wall_Ts(VT, msh, L, float(T_init), dT, seed, modes, le, re, te, be)
    bcs = [bc_u]
    for Tw, loc_fn in [(TL, lambda x: np.isclose(x[0], 0, 1e-12)),
                       (TR, lambda x: np.isclose(x[0], L, 1e-12)),
                       (TB, lambda x: np.isclose(x[1], 0, 1e-12)),
                       (TT, lambda x: np.isclose(x[1], L, 1e-12))]:
        dof = fem.locate_dofs_topological((W.sub(1), VT), fdim, mesh.locate_entities_boundary(msh, fdim, loc_fn))
        bcs.append(fem.dirichletbc(Tw, dof, W.sub(1)))
    vtx0 = mesh.locate_entities_boundary(msh, 0, lambda x: np.isclose(x[0], 0) & np.isclose(x[1], 0))
    pdofs = fem.locate_dofs_topological((W.sub(2), Vp), 0, vtx0)
    p0_bc = fem.Function(Vp); p0_bc.x.array[:] = 0.0
    bcs.append(fem.dirichletbc(p0_bc, pdofs, W.sub(2)))
    return bcs, w0

def solve_comp(msh, W, w, w0, bcs, Ra, Ma, Tfinal, dt):
    Fr, Pr, gamma = 1.095, 0.71, 1.4
    Re = (Ra / Pr) ** 0.5
    dxm = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 4})

    w.x.array[:] = w0.x.array
    u, e, rho, p = ufl.split(w)
    u0, e0, rho0, p0 = ufl.split(w0)
    v, we, wr, q = ufl.TestFunctions(W)

    ut       = (u   - u0)   / dt
    rho_t    = (rho - rho0) / dt
    rhoU_t   = (rho * u - rho0 * u0) / dt

    alpha_ke = 0.5 * gamma * (gamma - 1) * (Ma ** 2)
    E  = e  + alpha_ke * ufl.dot(u,  u)
    E0 = e0 + alpha_ke * ufl.dot(u0, u0)
    rhoE_t = (rho * E - rho0 * E0) / dt

    # Gravity DOWNWARD (y negative)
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
    snes.atol, snes.rtol, snes.max_it, snes.report = 1e-9, 1e-9, 50, False
    ksp = snes.krylov_solver
    opts = PETSc.Options(); pref = ksp.getOptionsPrefix()
    opts[f"{pref}ksp_type"] = "preonly"
    opts[f"{pref}pc_type"] = "lu"
    opts[f"{pref}pc_factor_mat_solver_type"] = "mumps"
    ksp.setFromOptions()

    nsteps = int(round(Tfinal / dt))
    mprint(f"  [comp] Solving for {nsteps} steps...")
    for i in range(nsteps):
        _, ok = snes.solve(w)
        if not ok and rank == 0:
            mprint(f"    [WARN] Comp Newton failed at step {i+1}")
        w0.x.array[:] = w.x.array

def solve_bq(msh, W, w, w0, bcs, Ra, Tfinal, dt):
    Pr = 0.71
    u, T, p = ufl.split(w)
    u0, T0, p0 = ufl.split(w0)
    v, th, q = ufl.TestFunctions(W)
    ut, Tt = (u - u0) / dt, (T - T0) / dt
    dxm = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 4})

    gB = fem.Constant(msh, np.array([0.0, -1.0], dtype=np.float64))

    F = (
        - ufl.div(u) * q * dxm
        + ufl.dot(ut, v) * dxm
        + ufl.dot(ufl.dot(ufl.grad(u), u), v) * dxm
        + Pr * ufl.inner(ufl.grad(u), ufl.grad(v)) * dxm
        - p * ufl.div(v) * dxm
        + ufl.dot(Pr * Ra * T * gB, v) * dxm 
        + ufl.dot(Tt, th) * dxm
        + ufl.dot(ufl.grad(T), ufl.grad(th)) * dxm
        - ufl.dot(u * T, ufl.grad(th)) * dxm
    )

    J = ufl.derivative(F, w)
    prob = NonlinearProblem(F, w, bcs, J)
    newt = NewtonSolver(msh.comm, prob)
    newt.atol, newt.rtol, newt.max_it, newt.report = 1e-7, 1e-7, 50, False
    ksp = newt.krylov_solver
    opts = PETSc.Options(); pref = ksp.getOptionsPrefix()
    opts[f"{pref}ksp_type"] = "preonly"
    opts[f"{pref}pc_type"] = "lu"
    opts[f"{pref}pc_factor_mat_solver_type"] = "mumps"
    ksp.setFromOptions()

    nsteps = int(round(Tfinal / dt))
    mprint(f"  [bq] Solving for {nsteps} steps...")
    for i in range(nsteps):
        it, ok = newt.solve(w)
        if not ok and rank == 0:
            mprint(f"    [WARN] Bq Newton failed at step {i+1}")
        w0.x.array[:] = w.x.array

def save_and_plot(out_dir, msh, Wc, wc, Wb, wb):
    mprint(f"  [save] Gathering fields from all {comm.Get_size()} ranks...")

    def get_local_data(w_full, is_comp):
        u = w_full.sub(0).collapse()
        T = w_full.sub(1).collapse()
        if is_comp:
            # Comp: [u, e, rho, p]
            # indices: 0, 1, 2, 3
            rho = w_full.sub(2).collapse()
            p = w_full.sub(3).collapse()
        else:
            # Bouss: [u, T, p]
            rho = None
            p = w_full.sub(2).collapse()
            
        ux, uy = u.sub(0).collapse(), u.sub(1).collapse()
        
        data = {
            "Cux": ux.function_space.tabulate_dof_coordinates()[:, :2], "Uux": ux.x.array,
            "Cuy": uy.function_space.tabulate_dof_coordinates()[:, :2], "Uuy": uy.x.array,
            "CT":  T.function_space.tabulate_dof_coordinates()[:, :2], "UT":  T.x.array,
            "Cp":  p.function_space.tabulate_dof_coordinates()[:, :2], "Up":  p.x.array,
        }
        if rho is not None:
             data["Crho"] = rho.function_space.tabulate_dof_coordinates()[:, :2]
             data["Urho"] = rho.x.array
        return data

    data_c_loc = get_local_data(wc, is_comp=True)
    data_b_loc = get_local_data(wb, is_comp=False)

    data_c_parts = {k: comm.gather(v, root=0) for k, v in data_c_loc.items()}
    data_b_parts = {k: comm.gather(v, root=0) for k, v in data_b_loc.items()}

    if rank == 0:
        mprint("  [save] Rank 0 processing and saving results...")
        os.makedirs(out_dir, exist_ok=True)

        def process_gathered(parts_dict):
            out = {}
            for k, parts in parts_dict.items():
                is_coords = k.startswith("C")
                clean_parts = [p for p in parts if p is not None and p.size > 0]
                if not clean_parts:
                    out[k] = np.empty((0, 2) if is_coords else 0, dtype=float)
                else:
                    out[k] = np.vstack(clean_parts) if is_coords else np.concatenate(clean_parts)
            return out

        data_c = process_gathered(data_c_parts)
        data_b = process_gathered(data_b_parts)


        Pcomp_pert = data_c["Up"] - data_c["Up"].mean()
        Pbq_pert   = data_b["Up"] - data_b["Up"].mean()

        np.save(f"{out_dir}/coords_ux_comp.npy", data_c["Cux"]); np.save(f"{out_dir}/ux_comp.npy", data_c["Uux"])
        np.save(f"{out_dir}/coords_uy_comp.npy", data_c["Cuy"]); np.save(f"{out_dir}/uy_comp.npy", data_c["Uuy"])
        np.save(f"{out_dir}/coords_T_comp.npy",  data_c["CT"]);  np.save(f"{out_dir}/T_comp.npy",  data_c["UT"])
        np.save(f"{out_dir}/coords_p_comp.npy",  data_c["Cp"]);  np.save(f"{out_dir}/p_comp_pert.npy", Pcomp_pert)
        np.save(f"{out_dir}/coords_rho_comp.npy", data_c["Crho"]); np.save(f"{out_dir}/rho_comp.npy", data_c["Urho"])

        np.save(f"{out_dir}/coords_ux_bouss.npy", data_b["Cux"]); np.save(f"{out_dir}/ux_bouss.npy", data_b["Uux"])
        np.save(f"{out_dir}/coords_uy_bouss.npy", data_b["Cuy"]); np.save(f"{out_dir}/uy_bouss.npy", data_b["Uuy"])
        np.save(f"{out_dir}/coords_T_bouss.npy",  data_b["CT"]);  np.save(f"{out_dir}/T_bouss.npy",  data_b["UT"])
        np.save(f"{out_dir}/coords_p_bouss.npy",  data_b["Cp"]);  np.save(f"{out_dir}/p_bouss_pert.npy", Pbq_pert)

        _, _, UxB = _interp(data_b["Cux"], data_b["Uux"])
        _, _, UyB = _interp(data_b["Cuy"], data_b["Uuy"])
        _, _, TB  = _interp(data_b["CT"],  data_b["UT"])
        _, _, pB  = _interp(data_b["Cp"],  Pbq_pert)

        _, _, UxC = _interp(data_c["Cux"], data_c["Uux"])
        _, _, UyC = _interp(data_c["Cuy"], data_c["Uuy"])
        _, _, TC  = _interp(data_c["CT"],  data_c["UT"])
        _, _, pC  = _interp(data_c["Cp"],  Pcomp_pert)

        fig, axs = plt.subplots(2, 4, figsize=(18, 8), dpi=150, constrained_layout=True)
        sample_name = os.path.basename(out_dir)
        fig.suptitle(f"Paired Fields Comparison ({sample_name})", fontsize=16)

        data_top   = [UxB, UyB, TB, pB]
        titles_top = ["Boussinesq ux", "Boussinesq uy", "Boussinesq T", "Boussinesq p'"]
        data_bot   = [UxC, UyC, TC, pC]
        titles_bot = ["Compressible ux", "Compressible uy", "Compressible T", "Compressible p'"]
        cmaps = ["RdBu_r", "RdBu_r", "coolwarm", "PuOr_r"]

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

        plot_filename = f"{out_dir}/paired_fields_2x4.png"
        fig.savefig(plot_filename, dpi=200, bbox_inches="tight")
        plt.close(fig)
        mprint(f"  [save] ✓ Saved fields (+density) and plot to {plot_filename}")

    comm.barrier()

def main(args):
    clear_folder("Results_time")
    if args.steps is not None: args.time = args.dt * int(args.steps)
    mprint(f"\n>>> Running simulation: seed={args.rand_seed}, Ra={args.Ra}, Ma={args.Ma}, res={args.num_elements}")
    msh = create_mesh(args.length, args.num_elements)
    Wc, Wb = space_comp(msh), space_bq(msh)
    wc, wc0 = fem.Function(Wc), fem.Function(Wc)
    wb, wb0 = fem.Function(Wb), fem.Function(Wb)
    seed = args.rand_seed + 4242
    bcs_c, wc0 = ICBC_comp(msh, Wc, wc0, args.length, args.T_init, args.dT, seed, args.wall_modes, args.left_eps, args.right_eps, args.top_eps, args.bot_eps)
    bcs_b, wb0 = ICBC_bq(msh, Wb, wb0, args.length, args.T_init, args.dT, seed, args.wall_modes, args.left_eps, args.right_eps, args.top_eps, args.bot_eps)
    solve_comp(msh, Wc, wc, wc0, bcs_c, args.Ra, args.Ma, args.time, args.dt)
    solve_bq(msh, Wb, wb, wb0, bcs_b, args.Ra, args.time, args.dt)
    if args.save_results:
        out_dir = args.out_dir or "dataset_pair"
        save_and_plot(out_dir, msh, Wc, wc, Wb, wb)
    mprint(f">>> ✓ Simulation complete for seed={args.rand_seed}")
    return True

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=float, default=1.0)
    ap.add_argument("--num_elements", type=int, default=32)
    ap.add_argument("--Ra", type=float, default=1.0e4)
    ap.add_argument("--Ma", type=float, default=8.27e-4)
    ap.add_argument("--T_init", type=float, default=4.0)
    ap.add_argument("--dT", type=float, default=5.0)
    ap.add_argument("--time", type=float, default=20.0)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--rand_seed", type=int, default=12345)
    ap.add_argument("--wall_modes", type=int, default=8)
    ap.add_argument("--left_eps", type=float, default=0.30)
    ap.add_argument("--right_eps", type=float, default=0.30)
    ap.add_argument("--top_eps", type=float, default=0.30)
    ap.add_argument("--bot_eps", type=float, default=0.30)
    ap.add_argument("--save_results", type=int, default=1)
    ap.add_argument("--out_dir", type=str, default=None)
    sys.exit(0 if main(ap.parse_args()) else 1)
