# Wall-coordinate verification samples

These two exact solver output directories were copied from `/home/wjh/nc_run/batch/dataset/` on 2026-12-22:

| Sample | Ra | epsilon | Wall dials `(left,right,top,bottom)` | Seed |
|---|---:|---:|---|---:|
| `sample_000000` | 815.8267419699147 | 1.4821634662478385 | `(4,1,1,1)` | 20265258 |
| `sample_000010` | 8001.309634077464 | 1.4094419268834135 | `(1,1,0,0)` | 20365328 |

Each directory retains the original Boussinesq and compressible fields, raw pressure arrays, coordinate arrays, and `meta.json`. The two samples span a non-classical Fourier wall and the classical one-mode cavity, which is sufficient to verify the wall coordinate ordering used when scattering finite-element degrees of freedom onto the 64 x 64 arrays.

The corresponding aligned fields are included in `data_public/pairs600_fixedp.npz` at indices 0 and 10.
