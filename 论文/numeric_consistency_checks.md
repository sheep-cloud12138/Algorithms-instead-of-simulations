# Wall-Nu metric reconciliation

The apparent discrepancies came from mixing two evaluation protocols. The manuscript now uses one
protocol throughout: a global-normalized mean over both walls with the same six-point stencil.

| Item | Earlier value | Cause | Value used now |
|---|---:|---|---:|
| Six-point wall-flux model | 0.01% | Per-channel target normalization and a per-sample median in `seed_sweep.json`; the checkpoint family is not the scalar-normalized matrix family | 0.11% |
| Six-point return X | 0.48% | Per-sample normalization rather than a global-normalized mean | 0.65% |
| Six-point return X in the old 4×4 row | 0.67% | Hot-wall value entered in a row labeled both-wall | 0.65% |
| Wall-flux temperature field | 0.10% vs 0.123% | Median vs mean of the same per-sample error distribution | 0.10% median |

## Evidence

`seed_sweep.json` records `"sD": "perchannel"` and stores per-sample arrays; its table summarizes
the median of the per-sample both-wall error. `stencil_matrix_manifest.json` and the recovered
matrices use checkpoints with a scalar target scale (`sD = 0.0124663`) and report the mean of
per-wall errors normalized by the global wall-Nu level. Those protocols are therefore not
interchangeable.

The return-X both-wall values were recomputed directly from the stored 200-sample test tensors at
all four stencils:

| Stencil | 4-point | 6-point | 8-point | 10-point |
|---|---:|---:|---:|---:|
| Return X, both walls | 0.78% | 0.65% | 0.65% | 0.74% |

The field-only prior at six points is 2.14%. The matched wall-flux model is 0.11%. The revised
manuscript uses these values in the field-versus-Nu table and the complete 4×4 matrix.
