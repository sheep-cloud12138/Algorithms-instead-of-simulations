# 算法代替仿真：非 Boussinesq 自然对流的单温差数据复用与场热误差分离

用相对温差 `ε = ΔT/T₀` 描述 Boussinesq 解 `X` 与低马赫可压缩解 `Y` 的差，并研究单温差配对数据能否严格在已测边界族内复用。

## 当前版本

- 最终论文：`论文/manuscript_revision_v15_en.docx`
- 排版终稿：`论文/manuscript_revision_v15_en_centered.pdf`
- 中文版：`论文/manuscript_revision_v15_zh_centered.pdf`
- 自动审计：`论文/revision_v15_audit.md`，93 项全部通过
- 生成与审计：`论文/build_revision_v15_en.py`、`论文/build_revision_v15_zh.py`、`code/audit_revision_v15.py`
- 模型权重：`checkpoints/public_flux/`，11 个 checkpoint 及 SHA-256 清单
- seed-sweep 权重：`checkpoints/seed_sweep/`，3 seeds × plain/prior/flux

## 三句话结论

1. **物理缩放**：在 Boussinesq 解附近得到 `D = εP(X) + O(ε²)`。627 组配对解中，速度和压力指数接近 1；600 点核心包含 134 个壁面族，族级重采样给出了更保守的区间。
2. **数据复用**：在已测随机壁族内，输出端温差缩放把 218 样本外推集的通道平均相对 L2 误差从 `0.129` 降到 `0.085`；相对于直接返回 `X`，从 `0.266` 降到 `0.085`。主要可复用项是温差缩放，不是网络结构。
3. **传热评价**：场误差小不代表壁面 `Nu` 准。壁面通量损失的效果依赖温差区间和差分模板，跨边界条件族迁移失败；论文将这些限制作为主要结论边界报告。

实测成本：单对求解 `33.9 s → 11.7 s`（约 **2.9×**）；100 个温差扫描约 **230×**，不含造数据与训练。

## 目录

| 路径 | 内容 |
|---|---|
| `论文/` | 英文论文正文、理论推导、图表 |
| `研究结果/` | 中文结果汇总、实验清单、所有图（PNG） |
| `code/` | 全部脚本：数据生成后处理、实验、画图、制表、审计 |
| `checkpoints/` | 公开数据、seed-sweep 和壁面通量分析的模型权重及校验 |
| `solver/` | FEniCSx 求解器、2D/3D 数据生成器、环境和最小运行检查 |
| `research/` | 文献检索报告与原始索引、公开数据集下载脚本 `dl.py`、原始数据（大文件不入库） |
| `调研_算法与换领域/` | 早期「换方向」调研报告（未采用路线，留档） |

## 复现

环境：WSL2 Ubuntu-22.04。求解器用 dolfinx 0.7.3（`~/micromamba/envs/fx`），
网络用 PyTorch 2.10 + CUDA（`~/miniconda3/envs/agent`）。原始算例与中间结果放在 `~/nc_run/`：

求解器、数据生成脚本、依赖环境和最小 smoke test 已收进 [`solver/`](solver/README.md)；
大型算例场、日志和缓存不进 Git：

27 个低温差锚点已经打包进 `data_public/eps0_anchors.npz`（64×64 对齐场）和
`data_public/eps0_anchors_raw.npz`（主表 627 点拟合使用的原始自由度数组），
不需要再复制 `~/nc_run/eps0/dataset/`。

```
~/nc_run/p2/pairs600_fixedp.npz     # 600 组主数据（4 通道，压力已按公开配方修正）
~/nc_run/paired/dataset/            # 原始配对源；已打包为 data_public/pairs_paired_fixedp.npz
data_public/eps0_anchors*.npz       # 27 组 ε→0 核验点（已入库）
data_public/pairs_paired_fixedp.npz # 20 流动 × 5 温差的固定流动配对集
data_public/coordinate_checks/      # 两个原始输出目录，核对壁面坐标
~/nc_run/water/dataset/             # Pr = 4.38 的 104 组（与空气逐位配对）
~/nc_run/cavity2/dataset/           # 2:1 几何 104 组
~/nc_run/pub/                       # 公开数据集 train / test_in_distribution / test_ood
~/nc_run/p7/*.json                  # 所有结果（论文里每个数字都能追到某个 JSON）
```

论文生成依赖见 `requirements-paper.txt`。从仓库根目录重建 v15：

```bash
pip install -r requirements-paper.txt
python 论文/build_revision_v15_en.py
python code/audit_revision_v15.py
python 论文/build_revision_v15_zh.py
```

英文稿依赖 `build_revision_v3.py` 与 `build_revision_v4_en.py`，并调用系统中的 `pdflatex` 生成公式图片。

主要实验入口都在 `code/`，用 `agent` 环境的 Python 跑：

```bash
python exp_eps_law.py        # 627 组上的律 + 二次项 + ε→0 截距
python exp_paired_final.py   # ε-blind 天花板 + ε 迁移矩阵 + 形状不变性
python exp_ml_final.py       # 统一消融 A/B/P1/P2/P3（3 种子）
python exp_fno_final.py      # FNO 基线（同协议）
python exp_lc_final.py       # 学习曲线
python exp_pod.py            # POD-ROM / 线性代理基线
python exp_shallow.py        # 岭回归 / 核岭回归基线
python exp_public_transfer.py, exp_public_legacy_transfer.py   # 跨数据集迁移
python exp_uhat_law.py       # θ 通道的 û 律（六个数据集）
python audit_v2.py           # 稳健性审计（指数窗口、κ、压力约定、û、σ 距离）
python audit_rigor_v2.py     # 目标网格不确定度、实际U-Net模板复评、种子CI和3D ROM审计
python exp_seed_bin_nu.py    # v15 温度区间分箱的 Nu 误差与模板矩阵
python make_fig_error_by_epsilon.py
python audit_revision_v15.py # v15 正文、表格和主张一致性审计
python make_tables.py        # 从 JSON 生成论文里所有表格
python make_figs.py; python make_figs2.py    # 所有图
```

## 分支

* `dev`：日常全部改动。
* `master`：只有当一项工作完成、且经过独立 sub-agent 复核通过后才推进。
