# Public-data surrogate checkpoints

This directory contains the 11 PyTorch checkpoints used for the v15 public-data and wall-flux analyses. The files were copied from the Ubuntu WSL directory `/home/wjh/nc_run/p7/` on 2026-12-21.

The total size is about 45 MB, so the checkpoints are stored directly in Git rather than through Git LFS.

## Files

- `pub_nets.pt` is the four-model public-data cache named `pub_naive`, `own_prior_extrap`, `own_prior_interp`, and `pub_prior`.
- `pub_flux_lam1.0.pt` and `pub_flux_lam1.0_s1.pt` are the two six-point wall-flux models.
- The `m4`, `m8`, and `m10` files are the two seeds trained at 4, 8, and 10 wall points.
- `pub_flux_blend_s0.pt` and `pub_flux_blend_s1.pt` are the two models trained against the mean of the four wall-stencil targets.

The wall-flux models use `lambda = 1.0`, `epsilon_0 = 1.2`, 4,000 training pairs, 200 test pairs, and 150 training epochs. The complete 4 x 4 evaluation table is recorded in `论文/stencil_matrix_summary.json`.

## Verification

From this directory:

```bash
sha256sum -c SHA256SUMS
```

All ten hashes listed in `论文/stencil_matrix_manifest.json` match. `pub_nets.pt` matches the hash in `论文/public_flux_stencil_10pt_manifest.json`.

## Evaluation on another machine

The NumPy evaluator now reads checkpoints directly from this directory and the held-out public test arrays from `data_public/`:

```bash
python code/eval_flux_stencil10_np.py --samples 200
python code/eval_stencil_ckpt.py \
  pub_flux_lam1.0_s0_m4.pt pub_flux_lam1.0_s1_m4.pt \
  pub_flux_lam1.0.pt pub_flux_lam1.0_s1.pt \
  pub_flux_lam1.0_s0_m8.pt pub_flux_lam1.0_s1_m8.pt \
  pub_flux_lam1.0_s0_m10.pt pub_flux_lam1.0_s1_m10.pt \
  pub_flux_blend_s0.pt pub_flux_blend_s1.pt
```

The original 4,000-pair public training source is third-party data and is not redistributed in this repository. The local training scripts expect that source under `~/nc_run/pub/`; the stored 200-pair held-out copies and input scale are sufficient to run the checkpoint evaluations above.
