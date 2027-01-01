# 项目状态快照（2026-12-22）

给协作者和自动化审阅用的进度页。当前论文以 `论文/manuscript_revision_v15_en.docx` 为准。

## 分支

| 分支 | 用途 | 最近提交 |
|---|---|---|
| `dev` | 最终稿、分析脚本、结果 JSON 与求解器源码 | 本文件所在提交 |
| `master` | 只在独立复核通过后推进 | 论文复核通过版 |

## 当前论文状态

- 版本：revision v15，英文最终稿 12 页、3 图、7 表。
- 自动审计：`论文/revision_v15_audit.md`，93/93 通过。
- 标题：`Reusing Single-Contrast Paired Data for Non-Boussinesq Natural-Convection Surrogates: Leading-Order Temperature-Contrast Factorization and Family-Level Transfer Limits`。
- 作者、单位、通讯邮箱、ORCID、基金、CRediT 和建议审稿人尚未进入投稿包，投稿前必须补齐。
- 现有 cover letter、highlights 和 supplementary 对应较早版本，不能直接随 v15 上传。

## v15 核心结论

- 温差缩放：`D = εP(X) + O(ε²)`，由 627 组配对解支持；600 点核心按 134 个壁面族重采样。
- 单温差复用：已测随机壁族内，218 样本外推集的通道平均相对 L2 误差由 `0.129` 降至 `0.085`；相对直接返回 `X`，由 `0.266` 降至 `0.085`。
- 场误差与 Nu 脱钩：经典方腔留出样本中，场损失模型把中位温度场误差降至 `0.09%`，但六点壁面 Nu 误差为 `2.14%`，高于返回 `X` 的 `0.65%`。
- 模板限制：完整 4×4 训练/评估矩阵显示每个壁面通量模型的最小误差都落在自己的训练模板。
- 迁移边界：窄经典方腔族不能覆盖随机壁族；跨族迁移失败。33 组三维样本只作指数与 ROM 一致性检查。
- 网格限制：64² 可压缩目标未完成网格收敛；所有匹配模板结果均是相对指定目标的诊断。

## 仓库中的可续作内容

- `论文/`：v15 中英文正文、图表、生成脚本、最终结果 JSON 与审计。
- `code/`：最终分析、绘图、对账和审计脚本。
- `checkpoints/public_flux/`：11 个公开数据与壁面通量 checkpoint，可直接评估，无需从 WSL 恢复。
- `checkpoints/seed_sweep/`：3 seeds × plain/prior/flux 的 9 个 checkpoint，以及 U-Net 定义。
- `solver/`：Boussinesq/低马赫求解器、2D/3D 数据生成器、环境配置和 smoke test。
- `data_public/`：600 组核心配对解、100 组固定流动配对集、27 个低温差锚点、坐标核验样本和训练测试集。

## 仍只在本地的大文件

| 路径 | 大小 | 内容 |
|---|---|---|
| `~/nc_run/` | 4.0 GB | 原始算例、网格文件与中间场（WSL 本机） |
| `research/data/` | 653 MB | 文献索引与原始下载 |
| `blind_review_packet/` | 266 KB | 盲审材料，含他人论文正文，因版权不公开 |
| `tmp/` | 约 40 MB | 文献 PDF/HTML 缓存 |

## 数据位置

| 路径 | 大小 | 是否入库 | 内容 |
|---|---|---|---|
| `data_public/` | 154 MB | 是（`dev`） | 600 组核心配对解、100 组固定流动配对集、27 个低温差锚点、坐标核验样本与测试集 |

协作者从 `dev` 可以拿到 v15 最终稿、代码、结果 JSON、求解器源码、600 组核心配对解与测试集；拿不到的主要是 4 GB 原始中间场和因版权不能公开的盲审材料。
