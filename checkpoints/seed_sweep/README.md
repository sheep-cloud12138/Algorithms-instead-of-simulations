# Public-data seed sweep checkpoints

This directory contains the nine three-seed checkpoints from `/home/wjh/nc_run/p7/seed_sweep/`:

- `pub_plain_s{0,1,2}.pt`: plain residual models trained at one contrast;
- `pub_prior_s{0,1,2}.pt`: factorized prior models;
- `pub_flux_s{0,1,2}.pt`: wall-flux-penalized prior models;
- `common.py`: the U-Net definition required to load the PyTorch state dictionaries.

All checkpoints use `epsilon_0 = 1.2`. The source files were copied verbatim from the Ubuntu WSL working tree on 2026-12-22.

## Verification

```bash
cd checkpoints/seed_sweep
sha256sum -c SHA256SUMS
```

## Evaluation

`code/exp_seed_bin_nu.py` reads these checkpoints and `data_public/pairs600_fixedp.npz` directly:

```bash
python code/exp_seed_bin_nu.py
```

The evaluation writes `论文/seed_bin_nu.json`. It uses the original finite seeds 0, 1, and 2 and does not require `~/nc_run/`.
