# data_public

本目录放论文可复现所需的数据。`.pt` 为 `torch.save` 张量，`.npz` 为 `numpy` 归档。

| 文件 | 大小 | 内容 |
|---|---|---|
| `pairs600_fixedp.npz` | 69 MB | 600 组核心配对解（Boussinesq `X` 与可压缩 `Y`），ε=0.20–1.90 |
| `eps0_anchors.npz` | 3.1 MB | 27 个 ε→0 锚点的 64×64 对齐场，与 `pairs600_fixedp.npz` 使用相同的 `X/Y` 布局 |
| `eps0_anchors_raw.npz` | 16.7 MB | 27 个锚点的原始有限元自由度数组，用于逐位复现论文主表 1 的 627 点拟合 |
| `eps0_anchors_MANIFEST.json` | 1.8 KB | 两个锚点数据包的 SHA-256、字段和打包规则 |
| `pairs_paired_fixedp.npz` | 11.9 MB | 20 个流动配置 × 5 个温差的固定流动配对集，压力已按论文规范修正 |
| `coordinate_checks/` | 4.6 MB | 两个未压缩求解器输出目录，用于核对有限元坐标和壁面顺序 |
| `test_in_distribution_X.pt` / `_Y.pt` | 各 13 MB | 分布内测试集 |
| `test_legacy_X.pt` / `_Y.pt` | 各 13 MB | 公开数据集（Menglik et al., ε=1.2）测试集副本 |
| `*_per_sample.csv` | 各 0.1 MB | 逐样本误差表 |
| `*_MANIFEST.json` | 各 0.3 MB | 样本清单与元数据 |

Note: the public-data manifest stores the generator label `eps = 0.6`, while the temperature
range is `T/T0 = 0.4–1.6`, `dT/T0 = 1.2`, and `Fr² = 1.2`. The manuscript uses the convention
`ε = ΔT/T0 = 1.2`, which is the value used by the training and evaluation scripts.

The 600-pair core archive and the 27 low-contrast anchors are stored separately. The combined
627-point fit therefore requires both `pairs600_fixedp.npz` and `eps0_anchors_raw.npz`.

```python
import json
import numpy as np

core = np.load("data_public/pairs600_fixedp.npz", allow_pickle=True)
anchors = np.load("data_public/eps0_anchors_raw.npz", allow_pickle=False)

assert core["X"].shape == (600, 4, 64, 64)
assert anchors["ux_bouss"].shape == (27, 16641)
assert anchors["R"].shape == (27, 4)
```

`R` contains the exact per-sample relative correction norms used in the 627-point central fit.
`exp_eps_law.py` reads these two archives and reproduces Table 1 without `~/nc_run/`.

## pairs_paired_fixedp.npz

This archive contains 100 paired samples: 20 fixed flow/geometry configurations at
`epsilon = 0.4, 0.8, 1.2, 1.6, 1.9`. `X` and `Y` have shape `(100, 4, 64, 64)` and use
the same channel order `ux, uy, theta, p` as `pairs600_fixedp.npz`.

```python
paired = np.load("data_public/pairs_paired_fixedp.npz", allow_pickle=True)
assert paired["X"].shape == (100, 4, 64, 64)
assert paired["Y"].shape == (100, 4, 64, 64)
```

## coordinate_checks

The two sample directories preserve the original `.npy` files and metadata from the solver.
`sample_000000` has a non-classical Fourier wall; `sample_000010` is the classical one-mode cavity.
They are the raw sources for indices 0 and 10 of `pairs600_fixedp.npz` and allow direct inspection of
the wall coordinate ordering.

## pairs600_fixedp.npz

```python
import numpy as np, json
d = np.load("data_public/pairs600_fixedp.npz")
X    = d["X"]     # (600, 4, 64, 64) float32  Boussinesq 解
Y    = d["Y"]     # (600, 4, 64, 64) float32  可压缩解
meta = json.loads(str(d["meta"]))   # list[dict]，每项含 Ra, eps, dT, T0, nT, crel, tag
```

通道顺序与 `code/` 中的加载器一致。训练/测试划分见 `*_MANIFEST.json`。

原始逐算例网格文件与中间场（约 4 GB）不在仓库内。
