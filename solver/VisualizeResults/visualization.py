import os
import glob
import numpy as np
from mpi4py import MPI
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import griddata
from scipy.spatial import QhullError

try:
    from dolfinx import fem
    import ufl
except ImportError:
    fem, ufl = None, None

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

def mprint(*a):
    if rank == 0: print(*a, flush=True)

def clear_folder(folder_name: str):
    if rank == 0:
        if not os.path.exists(folder_name):
            os.makedirs(folder_name, exist_ok=True)
        else:
            for f in glob.glob(os.path.join(folder_name, "*")):
                try:
                    if os.path.isfile(f): os.remove(f)
                    elif os.path.isdir(f): 
                        import shutil
                        shutil.rmtree(f)
                except Exception: pass
    comm.barrier()

def _gather_field(func_subspace):
    coords_loc = func_subspace.function_space.tabulate_dof_coordinates()
    vals_loc = func_subspace.x.array
    cs = comm.gather(coords_loc, root=0)
    vs = comm.gather(vals_loc, root=0)

    if rank == 0:
        valid_c = [x for x in cs if x is not None and x.size > 0]
        valid_v = [x for x in vs if x is not None and x.size > 0]
        if not valid_c: 
            return None, None
        coords_all = np.vstack(valid_c)
        vals_all = np.concatenate(valid_v)
        return coords_all, vals_all
    return None, None

def _compute_vel_mag(u_subspace):
    dim = u_subspace.function_space.mesh.geometry.dim
    ux = u_subspace.sub(0).collapse()
    uy = u_subspace.sub(1).collapse()
    vx = ux.x.array
    vy = uy.x.array
    if dim == 3:
        uz = u_subspace.sub(2).collapse()
        vz = uz.x.array
        mag = np.sqrt(vx**2 + vy**2 + vz**2)
    else:
        mag = np.sqrt(vx**2 + vy**2)
    return mag, ux.function_space.tabulate_dof_coordinates()

# --- Plotting Helpers ---

def _interp_2d(coords, vals, Nx=256, Ny=256):
    if coords is None or vals is None: return None, None, None
    x, y = coords[:, 0], coords[:, 1]
    Xg, Yg = np.meshgrid(np.linspace(x.min(), x.max(), Nx), 
                         np.linspace(y.min(), y.max(), Ny), indexing="xy")
    try: 
        Z = griddata(coords[:, :2], vals, (Xg, Yg), method="linear")
    except QhullError: 
        Z = None
    if Z is None or np.isnan(Z).any(): 
        Z = griddata(coords[:, :2], vals, (Xg, Yg), method="nearest")
    return Xg, Yg, Z

def _plot_slice_z_midplane(fig, ax, coords, vals, title, cmap):
    if coords is None or vals is None: return
    z_mid = 0.5
    tol = 0.1 
    mask = np.abs(coords[:, 2] - z_mid) < tol
    c_slice = coords[mask]
    v_slice = vals[mask]
    if len(c_slice) == 0: return

    grid_res = 200
    xi = np.linspace(0, 1, grid_res)
    yi = np.linspace(0, 1, grid_res)
    X, Y = np.meshgrid(xi, yi)
    try:
        Z = griddata(c_slice[:, :2], v_slice, (X, Y), method='linear')
    except QhullError:
        Z = griddata(c_slice[:, :2], v_slice, (X, Y), method='nearest')
    
    if np.isnan(Z).any():
        Z_near = griddata(c_slice[:, :2], v_slice, (X, Y), method='nearest')
        Z[np.isnan(Z)] = Z_near[np.isnan(Z)]

    im = ax.imshow(Z, origin='lower', extent=[0,1,0,1], cmap=cmap, aspect='equal')
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    plt.colorbar(im, ax=ax, shrink=0.7)

def _plot_3d_point_cloud(out_path, coords, vals, title, cmap, subsample=2):
    if subsample > 1:
        idx = np.arange(0, len(coords), subsample)
        coords = coords[idx]
        vals = vals[idx]
    
    vmin, vmax = np.nanmin(vals), np.nanmax(vals)
    norm_vals = (vals - vmin) / (vmax - vmin + 1e-12)

    fig = plt.figure(figsize=(10, 8), dpi=300)
    ax = fig.add_subplot(111, projection='3d')

    p = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                   c=norm_vals, cmap=cmap, s=40, alpha=0.5, edgecolors='none')
    
    corners = np.array([[0,0,0], [1,0,0], [1,1,0], [0,1,0],
                        [0,0,1], [1,0,1], [1,1,1], [0,1,1]])
    edges = [[0,1], [1,2], [2,3], [3,0], [4,5], [5,6], [6,7], [7,4], 
             [0,4], [1,5], [2,6], [3,7]]
    for edge in edges:
        ax.plot3D(*corners[edge].T, 'k', lw=0.5, alpha=0.3)

    ax.set_title(f"{title}\nRange: [{vmin:.3e}, {vmax:.3e}]", fontsize=12)
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_zlim(0,1)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.view_init(elev=25, azim=-45)
    
    mappable = plt.cm.ScalarMappable(cmap=cmap)
    mappable.set_array(vals)
    mappable.set_clim(vmin, vmax)
    plt.colorbar(mappable, ax=ax, shrink=0.6, pad=0.1)

    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close(fig)


def save_comp_2d(out_dir, w):
    u_c, T_c, rho_c, p_c = w.sub(0).collapse(), w.sub(1).collapse(), w.sub(2).collapse(), w.sub(3).collapse()
    
    mag_loc, c_u_loc = _compute_vel_mag(u_c)
    cs = comm.gather(c_u_loc, root=0); vs = comm.gather(mag_loc, root=0)
    c_u, v_m = (None, None)
    if rank == 0:
        c_u = np.vstack([x for x in cs if x is not None and x.size>0])
        v_m = np.concatenate([x for x in vs if x is not None and x.size>0])

    c_T, v_T = _gather_field(T_c)
    c_r, v_r = _gather_field(rho_c)
    c_p, v_p = _gather_field(p_c)

    if rank == 0:
        if not os.path.exists(out_dir): os.makedirs(out_dir, exist_ok=True)
        _, _, Z_m = _interp_2d(c_u, v_m)
        _, _, Z_T = _interp_2d(c_T, v_T)
        _, _, Z_r = _interp_2d(c_r, v_r)
        
        # Pressure Perturbation
        p_mean = v_p.mean() if v_p is not None else 0.0
        _, _, Z_p = _interp_2d(c_p, v_p - p_mean)

        fig, axs = plt.subplots(2, 2, figsize=(12, 10), dpi=150, constrained_layout=True)
        plots = [(Z_m, "Vel Mag", "viridis"), (Z_T, "Temp", "coolwarm"), 
                 (Z_r, "Density", "magma"), (Z_p, "Pres", "RdBu_r")]
        
        for ax, (grid, title, cmap) in zip(axs.flat, plots):
            if grid is not None:
                im = ax.imshow(grid, origin="lower", aspect="equal", cmap=cmap, extent=[0,1,0,1])
                ax.set_title(title); ax.axis("off"); plt.colorbar(im, ax=ax, shrink=0.8)
        fig.savefig(f"{out_dir}/summary_comp_2x2.png"); plt.close(fig)
    comm.barrier()

def save_bouss_2d(out_dir, w):
    u_c, T_c, p_c = w.sub(0).collapse(), w.sub(1).collapse(), w.sub(2).collapse()
    
    mag_loc, c_u_loc = _compute_vel_mag(u_c)
    cs = comm.gather(c_u_loc, root=0); vs = comm.gather(mag_loc, root=0)
    c_u, v_m = (None, None)
    if rank == 0:
        c_u = np.vstack([x for x in cs if x is not None and x.size>0])
        v_m = np.concatenate([x for x in vs if x is not None and x.size>0])

    c_T, v_T = _gather_field(T_c)
    c_p, v_p = _gather_field(p_c)

    if rank == 0:
        if not os.path.exists(out_dir): os.makedirs(out_dir, exist_ok=True)
        _, _, Z_m = _interp_2d(c_u, v_m)
        _, _, Z_T = _interp_2d(c_T, v_T)
        
        # Pressure Perturbation
        p_mean = v_p.mean() if v_p is not None else 0.0
        _, _, Z_p = _interp_2d(c_p, v_p - p_mean)

        fig, axs = plt.subplots(1, 3, figsize=(16, 5), dpi=150, constrained_layout=True)
        plots = [(Z_m, "Vel Mag", "viridis"), (Z_T, "Temp", "coolwarm"), (Z_p, "Pres", "RdBu_r")]
        
        for ax, (grid, title, cmap) in zip(axs.flat, plots):
            if grid is not None:
                im = ax.imshow(grid, origin="lower", aspect="equal", cmap=cmap, extent=[0,1,0,1])
                ax.set_title(title); ax.axis("off"); plt.colorbar(im, ax=ax, shrink=0.8)
        fig.savefig(f"{out_dir}/summary_bouss_1x3.png"); plt.close(fig)
    comm.barrier()

def save_comp_3d(out_dir, w, Ra):
    u_sub = w.sub(0).collapse()
    T_sub = w.sub(1).collapse()
    rho_sub = w.sub(2).collapse()
    p_sub = w.sub(3).collapse()

    mag_loc, coords_u_loc = _compute_vel_mag(u_sub)
    cs = comm.gather(coords_u_loc, root=0)
    vs = comm.gather(mag_loc, root=0)
    c_mag, v_mag = (None, None)
    if rank == 0:
        c_mag = np.vstack([x for x in cs if x is not None and x.size > 0])
        v_mag = np.concatenate([x for x in vs if x is not None and x.size > 0])
    
    c_T, v_T = _gather_field(T_sub)
    c_r, v_r = _gather_field(rho_sub)
    c_p, v_p = _gather_field(p_sub)

    if rank == 0:
        if not os.path.exists(out_dir): os.makedirs(out_dir, exist_ok=True)
        mprint(f"  [viz] Plotting Compressible 3D (Ra={Ra:.1e})...")

        # --- Mid-plane Slices (2x2) ---
        fig, axs = plt.subplots(2, 2, figsize=(12, 10), dpi=150)
        fig.suptitle(f"Z-Midplane Slices (Ra={Ra:.1e})", fontsize=16)

        _plot_slice_z_midplane(fig, axs[0,0], c_mag, v_mag, "Velocity Mag", "viridis")
        _plot_slice_z_midplane(fig, axs[0,1], c_T, v_T,     "Temperature", "coolwarm")
        _plot_slice_z_midplane(fig, axs[1,0], c_r, v_r,     "Density",     "magma")
        _plot_slice_z_midplane(fig, axs[1,1], c_p, v_p,     "Pressure",    "RdBu_r")

        plt.tight_layout()
        fig.savefig(f"{out_dir}/Slices_Zmid_Comp.png")
        plt.close(fig)

        # --- 3D Point Clouds ---
        SS = 2 
        _plot_3d_point_cloud(f"{out_dir}/Cloud_VelMag.png", c_mag, v_mag, "Velocity Mag", "viridis", subsample=SS)
        _plot_3d_point_cloud(f"{out_dir}/Cloud_Temp.png",   c_T,   v_T,   "Temperature",  "coolwarm", subsample=SS)
        _plot_3d_point_cloud(f"{out_dir}/Cloud_Rho.png",    c_r,   v_r,   "Density",      "magma",    subsample=SS)
        _plot_3d_point_cloud(f"{out_dir}/Cloud_Pres.png",   c_p,   v_p,   "Pressure",     "RdBu_r",   subsample=SS)
    comm.barrier()

def save_bouss_3d(out_dir, w, Ra):
    u_sub = w.sub(0).collapse()
    T_sub = w.sub(1).collapse()
    p_sub = w.sub(2).collapse()

    mag_loc, coords_u_loc = _compute_vel_mag(u_sub)
    cs = comm.gather(coords_u_loc, root=0)
    vs = comm.gather(mag_loc, root=0)
    c_mag, v_mag = (None, None)
    if rank == 0:
        c_mag = np.vstack([x for x in cs if x is not None and x.size > 0])
        v_mag = np.concatenate([x for x in vs if x is not None and x.size > 0])

    c_T, v_T = _gather_field(T_sub)
    c_p, v_p = _gather_field(p_sub)

    if rank == 0:
        if not os.path.exists(out_dir): os.makedirs(out_dir, exist_ok=True)
        mprint(f"  [viz] Plotting Boussinesq 3D (Ra={Ra:.1e})...")

        # --- Mid-plane Slices (1x3) ---
        fig, axs = plt.subplots(1, 3, figsize=(16, 5), dpi=150)
        fig.suptitle(f"Z-Midplane Slices (Ra={Ra:.1e})", fontsize=16)

        _plot_slice_z_midplane(fig, axs[0], c_mag, v_mag, "Velocity Mag", "viridis")
        _plot_slice_z_midplane(fig, axs[1], c_T,   v_T,   "Temperature", "coolwarm")
        _plot_slice_z_midplane(fig, axs[2], c_p,   v_p,   "Pressure",    "RdBu_r")

        plt.tight_layout()
        fig.savefig(f"{out_dir}/Slices_Zmid_Bouss.png")
        plt.close(fig)

        # --- 3D Point Clouds ---
        SS = 2
        _plot_3d_point_cloud(f"{out_dir}/Cloud_VelMag.png", c_mag, v_mag, "Velocity Mag", "viridis", subsample=SS)
        _plot_3d_point_cloud(f"{out_dir}/Cloud_Temp.png",   c_T,   v_T,   "Temperature",  "coolwarm", subsample=SS)
        _plot_3d_point_cloud(f"{out_dir}/Cloud_Pres.png",   c_p,   v_p,   "Pressure",     "RdBu_r",   subsample=SS)
    comm.barrier()
