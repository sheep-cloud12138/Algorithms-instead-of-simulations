from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
from docx import Document
from docx.oxml.ns import qn

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
SOURCE = PAPER / "manuscript_revision_v15_en.docx"
OUTPUT = PAPER / "manuscript_revision_v15_zh_centered.docx"
FIG_ZH = PAPER / "figs_zh"


def first_existing_font(candidates: list[str]) -> Path:
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.exists():
            return path
    raise FileNotFoundError(f"No usable CJK font found: {', '.join(candidates)}")


CN_FONT_PATH = first_existing_font(
    [
        "/mnt/c/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "~/.local/share/fonts/NotoSansSC-Variable.ttf",
    ]
)
CN_FONT = font_manager.FontProperties(fname=str(CN_FONT_PATH))
SYMBOL_FONT = font_manager.FontProperties(family="DejaVu Sans")
font_manager.fontManager.addfont(str(CN_FONT_PATH))
for optional_font in (
    "~/.local/share/fonts/NotoSansSC-Variable.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
):
    optional_path = Path(optional_font).expanduser()
    if optional_path.exists():
        font_manager.fontManager.addfont(str(optional_path))
        break


def replace_runs(paragraph, parts: list[str]) -> None:
    """Replace visible text while retaining the original run formatting."""
    runs = [run for run in paragraph.runs if run.text]
    if len(runs) < len(parts):
        raise ValueError(f"Expected at least {len(parts)} text runs, found {len(runs)}")
    for run, text in zip(runs, parts):
        run.text = text
    for run in runs[len(parts) :]:
        run.text = ""


def replace_cell(cell, text: str) -> None:
    paragraph = cell.paragraphs[0]
    runs = [run for run in paragraph.runs if run.text]
    if runs:
        runs[0].text = text
        for run in runs[1:]:
            run.text = ""
    else:
        run = paragraph.add_run(text)
        run.font.name = "Times New Roman"
        run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "SimSun")


def generate_figures() -> list[Path]:
    FIG_ZH.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": CN_FONT.get_name(),
            "font.size": 9,
            "axes.linewidth": 0.8,
            "axes.unicode_minus": False,
            "mathtext.fontset": "stix",
        }
    )

    transfer_path = FIG_ZH / "fig1_transfer.png"
    corrected = json.loads(
        (PAPER / "transfer_corrected.json").read_text(encoding="utf-8")
    )
    same = corrected["same"]
    cross = corrected["cross"]
    channels = [r"$u_x$", r"$u_y$", r"$\theta$", r"$p$"]
    colors = ["#8c8c8c", "#e67e22", "#27ae60", "#2c6fbb"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=170)
    for row, (data, title) in enumerate(
        [
            (same, "同族：公开 4,000 组随机壁 → 本地随机壁"),
            (cross, "跨族：5,000 组经典腔 → 随机壁"),
        ]
    ):
        for col, (split, split_label) in enumerate(
            [("extrap", r"测试 $\varepsilon>1.3$"), ("interp", r"完整 $\varepsilon$ 范围")]
        ):
            axis = axes[row][col]
            x = np.arange(4)
            if row == 0:
                series = [
                    (data[split]["plain"], "朴素", colors[0]),
                    (
                        data[split]["plain_rescaled"],
                        r"朴素 $\times\,\varepsilon/\varepsilon_0$",
                        colors[1],
                    ),
                    (data[split]["prior"], r"先验 $D=\varepsilon P(X)$", colors[2]),
                    (data[split]["own_prior"], "本地数据先验", colors[3]),
                ]
            else:
                series = [
                    (data[split]["plain"], "朴素", colors[0]),
                    (data[split]["prior"], r"先验 $D=\varepsilon P(X)$", colors[2]),
                    (data[split]["own_prior"], "本地数据先验", colors[3]),
                ]
            width = 0.8 / len(series)
            for q, (values, label, color) in enumerate(series):
                axis.bar(
                    x + (q - (len(series) - 1) / 2) * width,
                    values,
                    width,
                    label=label,
                    color=color,
                )
            axis.plot(
                x,
                data[split]["floor"],
                "k_",
                ms=22,
                mew=2,
                label="返回 X",
            )
            axis.set_xticks(x)
            axis.set_xticklabels(channels, fontsize=12)
            axis.set_title(title + "\n" + split_label, fontsize=9.5)
            axis.set_ylabel(r"相对 $L_2$ 误差", fontsize=10)
            axis.grid(alpha=0.2, axis="y")
            if row == 0 and col == 0:
                axis.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(transfer_path)
    plt.close(fig)

    epsilon_path = FIG_ZH / "fig2_error_by_epsilon.png"
    data = json.loads((PAPER / "seed_bin_nu.json").read_text(encoding="utf-8"))
    bins = list(data["bins"])
    x = np.arange(len(bins))
    labels = [
        f"{label}\n(n={data['bins'][label]['n']})"
        for label in bins
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), dpi=300)
    series = [
        (
            "plain_rescaled",
            r"外部 $\varepsilon/\varepsilon_0$ 缩放",
            "#d97924",
            "s",
            "--",
        ),
        ("prior", "场损失先验", "#247a4b", "^", "-"),
        ("wall_flux", "壁面通量先验", "#2c6fbb", "D", "-"),
    ]
    for key, label, color, marker, linestyle in series:
        mean = np.array(
            [
                data["bins"][name][key]["channel_mean"]["mean"]
                / data["bins"][name]["return_X"]["channel_mean"]
                for name in bins
            ]
        )
        low = np.array(
            [
                data["bins"][name][key]["channel_mean"]["min"]
                / data["bins"][name]["return_X"]["channel_mean"]
                for name in bins
            ]
        )
        high = np.array(
            [
                data["bins"][name][key]["channel_mean"]["max"]
                / data["bins"][name]["return_X"]["channel_mean"]
                for name in bins
            ]
        )
        axes[0].fill_between(x, low, high, color=color, alpha=0.12, linewidth=0)
        axes[0].plot(
            x,
            mean,
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=1.4,
            markersize=4.5,
            label=label,
        )
    axes[0].set_ylabel("相对返回 X 的误差")
    axes[0].set_ylim(0.1, 0.4)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")

    for key, label, color, marker, linestyle in series:
        mean = 100 * np.array(
            [data["bins"][name][key]["nu_both"]["mean"] for name in bins]
        )
        low = 100 * np.array(
            [data["bins"][name][key]["nu_both"]["min"] for name in bins]
        )
        high = 100 * np.array(
            [data["bins"][name][key]["nu_both"]["max"] for name in bins]
        )
        axes[1].fill_between(x, low, high, color=color, alpha=0.12, linewidth=0)
        axes[1].plot(
            x,
            mean,
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=1.4,
            markersize=4.5,
            label=label,
        )
    return_x = 100 * np.array(
        [data["bins"][name]["return_X"]["nu_both"] for name in bins]
    )
    axes[1].plot(
        x,
        return_x,
        color="#7f7f7f",
        marker="o",
        linestyle="-",
        linewidth=1.4,
        markersize=4.5,
        label="返回 X",
    )
    axes[1].set_ylabel("双壁 Nu 误差 (%)")
    axes[1].set_ylim(0, 5)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    for axis in axes:
        axis.axvline(2, color="#59636e", linewidth=0.8, linestyle=":")
        axis.set_xticks(x)
        axis.set_xticklabels(labels)
        axis.set_xlim(-0.25, 4.25)
        axis.grid(axis="y", color="#d9d9d9", linewidth=0.6, alpha=0.8)
        axis.tick_params(direction="out", length=3)
        axis.text(
            2.12,
            0.93,
            r"训练温差 $\varepsilon_0=1.2$",
            transform=axis.get_xaxis_transform(),
            ha="left",
            va="top",
            fontsize=8,
            color="#3b4652",
            clip_on=True,
        )
    axes[0].set_title("(a) 场误差", loc="left", fontsize=10, weight="bold")
    axes[1].set_title("(b) 壁面传热", loc="left", fontsize=10, weight="bold")
    fig.text(0.5, 0.01, r"温差 $\varepsilon$", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.2)
    fig.savefig(epsilon_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    field_path = FIG_ZH / "fig3_field_vs_nu.png"
    source = ROOT / "后续方案" / "prelim_field_vs_nu.json"
    rows = json.loads(source.read_text(encoding="utf-8"))["rows"]
    series = [
        (r"返回 $X$", "floor", "#7f8c8d", "o"),
        ("场损失先验", "prior", "#c0392b", "s"),
        ("先验 + 壁面通量损失", "prior+flux", "#1f77b4", "^"),
    ]
    fig, axis = plt.subplots(figsize=(7.2, 5.4), dpi=220)
    for label, tag, color, marker in series:
        temp = np.array([row[tag + "_T"] for row in rows])
        nu = np.array([row[tag + "_Nu"] for row in rows])
        axis.scatter(
            temp,
            nu,
            s=24,
            alpha=0.55,
            color=color,
            marker=marker,
            linewidths=0,
            label=label,
        )
    axis.axvline(0.01, color="0.35", lw=1.0, ls="--")
    axis.axhline(0.02, color="0.35", lw=1.0, ls="--")
    axis.fill_between(
        [2e-4, 0.01], 0.02, 0.2, color="#f1c40f", alpha=0.13, zorder=0
    )
    axis.text(
        4e-4,
        0.07,
        "场看起来正确，\n传热错误",
        fontsize=9,
        color="#7d6608",
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(2e-4, 0.2)
    axis.set_ylim(2e-4, 0.2)
    major_ticks = [1e-3, 1e-2, 1e-1]
    major_labels = ["10⁻³", "10⁻²", "10⁻¹"]
    axis.set_xticks(major_ticks)
    axis.set_yticks(major_ticks)
    axis.set_xticklabels(major_labels, fontproperties=SYMBOL_FONT)
    axis.set_yticklabels(major_labels, fontproperties=SYMBOL_FONT)
    axis.set_xlabel(r"温度场误差  $\|Y-X\|_2/\|Y\|_2$", fontsize=11)
    axis.set_ylabel(r"积分 Nu 误差", fontsize=11)
    axis.grid(alpha=0.25, which="both")
    axis.legend(fontsize=9, loc="lower right", framealpha=0.95)
    axis.set_title(
        "200 个留出经典腔样本，$\\varepsilon=1.2$",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(field_path)
    plt.close(fig)

    return [transfer_path, epsilon_path, field_path]


PARAGRAPHS: dict[int, list[str]] = {
    0: [
        "复用单温差配对数据构建非 Boussinesq 自然对流代理模型："
        "领头阶温差因子分解与族级迁移界限"
    ],
    1: ["双盲审稿件"],
    2: ["摘要"],
    3: [
        "非 Boussinesq 自然对流的代理模型通常依赖单一温差下的 Boussinesq–可压缩配对仿真。"
        "复用这些数据并不容易，因为改变 ε 时 X 不变，而修正项 Y − X 会改变。"
        "本文检验围绕 X 展开是否给出 D = εP(X) + O(ε²)，从而由一个温差定义可复用的领头阶空间修正。"
        "利用 627 组配对解和族级重采样，我们发现速度与压力指数接近 1。"
        "在留出的外推划分上，外部温差缩放将通道平均相对 L2 误差从 0.129 降至 0.085。"
        "场精度并不意味着壁面 Nu 精度：场损失复用会改善场，但其 Nu 效应取决于温差区间和模板 "
        "（在四点模板下约比返回 X 低 30%，在十点模板下约为两倍），且在 ε = 0.2–0.6 时不存在。"
        "六点壁面通量损失在强温差下达到 1.9%，但模板仍有实质影响，必须报告。"
        "跨族测试表明，迁移由源族支撑，而不是仅由 ε 支撑。"
        "因此，该规则适用于已测试随机壁族内的速度、压力和温度场；"
        "壁面热通量应单独评估，并报告所用模板。"
    ],
    4: [
        "关键词：",
        "自然对流；Boussinesq 近似；低 Mach 流动；代理建模；数据复用；边界条件迁移",
    ],
    6: ["符号表"],
    7: ["1. 引言"],
    8: [
        "单一温差下生成的配对数据集，能否支持其他温差下的代理模型预测？"
        "这一问题是非 Boussinesq 自然对流的核心，其中每个高保真样本都由 Boussinesq 解与低 Mach 数可压缩解配对组成。"
        "Boussinesq 理论是自然的低温差极限 [1,2]，强温差研究已量化可压缩及非 Oberbeck–Boussinesq 对流中的偏离 [3-5]。"
        "代理模型可以减少重复仿真开销 [6-10]，但传统残差代理模型仍需要每个目标温差下的配对数据。"
        "Menglik 等在一个固定温差下公开了 4,000 组二维配对解 [11]。"
        "在该数据集上训练的网络只能学习一个修正场。"
        "由于 X 不含 ε = ΔT/T0，改变 ε 时 X 不变，而修正项会改变。"
        "为每个目标温差重新生成匹配数据集，等于重复一次大规模公开求解实验。"
        "本文考察能否改为复用单温差数据源。"
    ],
    9: [
        "修正项在强温差压力测试中并不小。以 300 K 参考温度为例，ε = 0.1–0.3 对应 30–90 K 温差，"
        "而 ε > 1.3 代表强非 Boussinesq 极限。在 ε > 1.3 的划分上，直接返回 X 的 u_x 相对误差为 0.302。"
        "即使最低温差区间 ε = 0.2–0.6，仍保留 0.052 的通道平均场误差。"
        "当下游任务直接使用温度场或速度场时，例如热分层、局部温度或流动结构，场级预测具有实际意义。"
    ],
    10: [
        "本文推导并检验一种领头阶因子分解，将温差依赖与流动依赖分开。"
        "围绕 X 展开低 Mach 数方程，得到一个由 X 和边界条件决定的线性修正算子。"
        "修正项的形式为 εP(X)，其中 ε 决定幅值，X 决定空间形状。"
        "本文进一步考察，在测试条件下，这种结构能否让单一温差的配对数据为另一温差提供信息。"
    ],
    11: ["1.1. 相关工作"],
    12: [
        "残差修正算子通过求解或学习廉价状态附近的修正，提升神经算子预测 [12,13]。"
        "迁移算子学习已用于条件偏移 [14]，多保真模型则通过学习跨保真映射组合廉价与昂贵样本 [15]。"
        "维度感知算子学习施加尺度等变性 [16]，而物理或稀疏观测约束下的外推则限制训练范围之外的预测 [17]。"
        "当源域和目标域响应成对或联合观测时，这些方法有效。"
        "本文的区别在于外部的 ε 因子：温差依赖由渐近结构施加，网络只学习依赖流动的空间形状。"
        "因此，在一个温差上训练的网络可以产生其他温差下的修正，而无需改变主干网络。"
        "我们以朴素残差模型、外部缩放、ε 感知网络以及仅接收 X 的网络作为对照进行评价。"
    ],
    13: ["本文有三项贡献。"],
    14: ["从低 Mach 方程推导领头阶因子分解，并在 627 组配对解上检验。"],
    15: ["量化在已测试壁面族内单温差复用的场误差与壁面通量误差。"],
    16: ["检验跨源和目标边界条件族的迁移，并报告三维指数与 ROM 一致性检查。"],
    17: [
        "核心结果是本实验支持的一条族级复用规则。"
        "场精度与壁面热通量分开评估，因为相同的体相误差可能掩盖不同的边界层误差。"
    ],
    18: ["2. 理论"],
    19: ["2.1. 两套方程系统"],
    20: [
        "高保真成员 Y 求解保留的低 Mach 方程，得到速度 u、温度 T、密度 ρ 和压力 p。"
        "低保真成员 X 在同一网格上求解 Oberbeck–Boussinesq 方程。"
        "两者均使用 Taylor–Hood 型混合单元、阻尼 Newton 迭代和 MUMPS。"
        "所有壁面速度满足无滑移条件。侧壁为等温壁；"
        "当对应 Fourier 拨盘非零时，上下壁为等温壁，否则为绝热壁。"
    ],
    22: [
        "其中 E 为总能量，e 为内能，σ 为黏性应力张量，P_work 为压力功张量。Boussinesq 成员为"
    ],
    24: [
        "壁面族由四个 Fourier 拨盘 m_wall = (m_L,m_R,m_T,m_B) 定义，它们设定壁面温度谐波。"
        "600 个核心样本包含 134 个不同的拨盘元组。经典单模态腔体是该族的一个成员。"
    ],
    25: [
        "在所选取的无量纲化中，Fr² = ΔT/T0 = ε，因此 Fr 不是独立坐标轴。"
        "Mach 数以 O(Ma²) 进入保留系统；Ma 变化 24 倍时，测得修正仍停留在求解器精度。"
        "因此，温差 ε 是改变 X 与 Y 之间距离的自由参数。"
    ],
    26: ["2.2. 领头阶因子分解"],
    27: [
        "写 T = T0(1 + εθ)，并使用理想气体关系 ρ = 1/T。"
        "常数浮力项由静水压力平衡，下一项为 Boussinesq 系统，再下一项为密度调制修正。"
        "写 u = u₀ + εu₁ + …，其中 u₀ 和 θ₀ 分别为 Boussinesq 速度和归一化温度。"
        "O(ε) 质量守恒是非齐次的。"
    ],
    29: [
        "保留低 Mach 系统在 X 处隐含的算子，包括该质量约束，记为 L。"
        "在领头阶，它依赖 X 与边界条件，但不依赖 ε。"
        "若 S₁ 和 S₂ 分别表示一阶和二阶源项，则修正为"
    ],
    31: [
        "在领头阶，式 (4) 表明修正随 ε 趋近于零而消失，其形状对温差稳定，ε 提供领头幅值。"
        "在标定数据中，一阶项占修正能量的 86%，二阶项贡献 13%，前两项合计占 99.0%。"
        "质量守恒的余弦相似度在 ε = 0.6 以下为 0.994，在最大温差处降至 0.901。"
    ],
    32: [
        "该展开用于 ε < 2，此时冷壁温度保持为正。"
        "在 ε = 1.9 时，冷壁温度为参考温度的 5%，因此密度展开已接近其定量极限。"
    ],
    33: ["2.3. 经验标度与族不确定性"],
    34: [
        "相对修正为 R = ||Y − X|| / ||Y||。"
        "全标定集上的名义幂律拟合汇总于表 1。"
        "600 个核心样本包含 134 个壁面模态族；因此，族级重采样给出的不确定性估计更保守。"
        "27 个低温差锚点约束小 ε 端，但不属于这 134 个族。"
    ],
    36: ["表 1.  ", "名义拟合、600 点核心集估计与族级不确定性"],
    37: [
        "627 点列包含 27 个低温差锚点。"
        "600 点估计和族区间只使用 134 族核心集，因此点估计位于重采样区间内。"
        "压力指数采用第 4.1 节定义的固定规范。"
    ],
    38: [
        "600 点估计接近 1。u_x 和 p 的区间排除 1，这与正二次项一致。"
        "因此我们使用 R = Aε[1+O(ε)]，而非精确幂律。"
        "核心二次拟合给出 u_x 的 κ = 0.70。对 u_y 和 p，κ 分别为 0.83 和 0.73；族级幅值区间仍然较宽。"
    ],
    39: [
        "温度的独立幂律拟合较弱，R² = 0.22。拟合斜率在不同配置子集间从 1.02 到 1.67。"
        "按 Boussinesq 峰值速度缩放后可获得部分坍缩，但幅值仍依赖流动。"
        "因此，温度不具有共同的幂律指数，尽管可复用修正在迁移测试中对 θ 仍然准确。"
    ],
    40: ["3. 代理模型设计与评估"],
    41: ["3.1. 数据、边界族与划分"],
    42: [
        "标定集包含 134 个壁面模态族上的 600 组随机边界配对。"
        "Ra 从 10² 到 10⁶，ε 从 0.2 到 1.9。"
        "在这些配对中，ε ≤ 1.3 的 382 个样本构成局部源集，ε > 1.3 的 218 个样本构成温差外推目标集。"
        "27 个低温差检查样本补充 ε→0 锚点，用于 627 点拟合。"
        "固定流动扫描包含 20 个配置和 5 个温差；同一配置内 X 完全相同。"
    ],
    43: [
        "公开数据源提供 ε₀ = 1.2 的 4,000 组训练配对、200 组分布内测试配对、"
        "200 组壁面拨盘更复杂的分布外配对，以及 5,000 + 200 组经典腔配对。"
        "公开数据源的迁移在 218 组局部 ε > 1.3 配对上进行评估；分层插值集包含 200 组配对。"
        "另一几何、Pr = 4.38 数据和 33 组三维指数配对用于一致性检查。"
    ],
    44: ["3.2. 残差代理模型与对比模型"],
    45: [
        "所有代理模型均采用宽度为 32 的 U-Net 残差形式。"
        "Fourier 神经算子用于主干网络核验。"
        "迁移实验采用 Adam、余弦退火和 150 个 epoch；结构消融采用 200 个 epoch 和三个随机种子。"
        "输入和目标均按源数据的通道标准差缩放。"
    ],
    47: [
        "朴素模型学习 D = Y−X。外部缩放模型在 ε₀ 处训练的朴素模型外施加已知因子 ε/ε₀。"
        "ε 感知因子分解模型学习 P = D/ε，并将 ε 作为输入。"
        "可迁移先验在不输入 ε 的情况下学习 P(X)，运行时再将预测形状乘以 ε。"
        "最后一种形式可在一个温差上训练后用于另一温差。"
    ],
    48: [
        "三维比较采用最多四阶模态的 POD 降阶模型、岭回归和留一温差训练。"
    ],
    49: ["3.3. 壁面热通量诊断"],
    50: [
        "壁面 Nusselt 分布为 q = −∂θ/∂n。壁面积分值是其沿壁面的平均值。"
        "对于壁面敏感训练，在场损失上加入相对 L1 通量惩罚。"
    ],
    52: [
        "训练中使用 λ = 1 和六点单侧模板。同一组检查点分别采用四点、六点、八点和十点模板评估。"
        "六点训练/评估为匹配诊断；完整矩阵将估计器依赖与场模型改进分开。"
        "场损失先验只使用场损失。壁面通量先验加入通量惩罚，"
        "并在同一组 ε₀ = 1.2 的公开 4,000 组配对数据上，以相同 U-Net、初始化和 150 epoch 预算训练随机种子 0–2。"
    ],
    53: [
        "场误差是相对 Y 的相对 L2 误差。配套传热分析中的壁面 Nu 误差采用全局归一化均值："
        "壁面积分 Nu 的绝对差除以目标壁面 Nu 均值，并对两壁取平均。"
        "该指标在壁面通量矩阵的所有行中保持不变。"
    ],
    54: ["4. 结果"],
    55: ["4.1. 领头阶依赖稳健，而预因子与流动相关"],
    56: [
        "速度和压力显示出接近 1 的名义指数。在长宽比为 2 的腔体中，两个速度预因子都变为 0.175。"
        "温度和压力预因子分别变为 0.008 和 0.222。"
        "在配对 Prandtl 数比较中，指数变化保持在 1.5% 以下。压力预因子变化 6.1%。"
        "这些结果表明，ε 控制领头幅值，而 X 控制空间形状及其依赖族的预因子。"
    ],
    57: [
        "压力场需要统一规范。减去均值、去除沿重力方向的线性分量并对齐符号后，"
        "中位幅值比为 0.960，中位余弦相似度为 0.991。"
        "随后，压力与速度通道遵循相同的领头阶温差缩放。"
    ],
    58: ["4.2. 壁面族内的单温差复用"],
    59: [
        "表 2 比较了外推划分上的残差参数化。朴素残差将通道平均误差从 0.266 降至 0.129。"
        "在朴素修正外施加 ε/ε₀，以及直接在 D/ε 上训练，均得到 0.085。"
        "二者在单一训练温差下代数等价，因此最后一行同时报告两种实现，并将外部缩放识别为可复用要素。"
    ],
    60: ["表 2.  ", "218 样本温差外推目标集上的相对 L2 误差"],
    61: [
        "数值为三个随机种子的均值。源数据为 ε₀ = 1.2 的公开 4,000 组配对集。"
        "最后一行合并两个代数等价的参数化。"
    ],
    62: [
        "这些数值针对场范数。第 4.4 节在相同温差区间上评估壁面热通量；"
        "相对于返回 X 的 Nu 排序取决于壁面梯度模板。"
    ],
    63: [
        "固定流动扫描将信息限制与模型容量分开。"
        "由于 X 在五个温差下相同，与温差无关的映射必须返回同一个场。"
        "在 ε = 1.9 时，朴素单温差模型的 u_x 误差为 0.243，而未加权温差平均场的误差为 0.209。"
        "缺失的信息是标量温差。"
    ],
    64: [
        "对于图 2a 的 600 组随机边界配对，场损失先验相对返回 X 的场误差比在五个温差区间内分别为 "
        "0.27、0.18、0.13、0.18 和 0.36，最小值出现在 ε₀ = 1.2 附近。"
        "对于 R = Aε(1 + κε)，从 ε₀ 缩放产生的幅值误差为 κ|ε−ε₀|/(1 + κε)。"
        "取 κ ≈ 0.7，在 ε = 0.4 处约为 44%，在 ε = 1.9 处为 21%。"
        "仅曲率预测低端误差更大，而观测到的场误差比在高端更大；固定 κ 无法解释两端。"
        "强温差残差还包含形状误差，且 ε₀ 区间仍保留 0.13 的场误差比。"
    ],
    65: ["4.3. 复用的代价与跨边界条件族迁移"],
    66: [
        "表 3 报告了超出朴素基线的比较。在局部数据上，ε 感知因子分解模型在外推中比可迁移先验更准确。"
        "从输入中移除 ε 会使通道平均误差从 0.082 升至 0.108；u_x 增加 29%，p 增加 49%。"
        "当两个模型都在相同的多温差局部数据上训练时，按复用规则移除 ε 输入会使通道平均误差增加 32%。"
    ],
    67: [
        "更宽族实验支持同一解释。在 4,000 组随机壁数据上训练的先验，在经典腔子族上达到 0.09% 的中位场误差；"
        "而较窄的经典腔数据源无法覆盖更宽的随机壁族。"
        "场覆盖并不意味着热通量覆盖：同一先验在经典腔样本上的 Nu 误差为 2.14%。"
        "这些测试表明存在族级迁移边界。"
    ],
    68: [
        "图 1 将同族和跨族结果并列展示。上方面板比较同族模型；下方面板展示经典腔族。"
        "本地数据条目为在 382 个局部样本上训练的先验，用于展示源数据量的影响。"
    ],
    69: ["表 3.  ", "复用代价与跨族迁移"],
    70: [
        "前两行使用 382 样本局部源和 200 epoch、三种子协议。"
        "经典腔到随机壁的行使用 5,000 组经典腔源和 200 样本随机壁迁移划分；数值为相对 L2 误差。"
    ],
    71: [
        "写成 D/ε = P + εQ 可以明确复用的代价。"
        "领头阶形状 P 可以迁移，而 Q 和学到的流动相关预因子仍依赖温差和流动。"
    ],
    73: [
        "图 1.  ",
        "同族与跨族迁移的相对 L2 误差。图例：朴素残差；乘以 ε/ε₀ 的朴素修正；"
        "可迁移先验 D = εP(X)；以及在本地数据上训练的可迁移先验。"
        "上方面板使用公开随机壁族，下方面板使用经典腔族。",
    ],
    74: ["4.4. 场精度提升不能传导至壁面热通量"],
    75: [
        "图 2 对 600 组随机边界配对上的三个公开数据随机种子取平均；阴影带跨越种子最小值与最大值。"
        "在中温差区间 ε = 0.2–0.6，即 300 K 参考温度下约 60–180 K，返回 X 的通道平均场误差为 0.052，"
        "而场损失先验为 0.014，相差 3.7 倍。Nu 并未改善：返回 X 为 0.71%，"
        "外部缩放为 0.90%（0.64–1.05%），场损失先验为 0.93%（0.66–1.09%）。"
        "壁面通量先验为 0.50%（0.42–0.57%）。因此，场精度提升并不意味着热通量提升。"
        "作为保守阈值，约 0.5 个百分点以下的差异不作解释，因为单配置网格敏感性为 0.4–0.6 个百分点。"
    ],
    76: [
        "对于 ε > 1.3，外部缩放和场损失先验的 Nu 误差分别为 3.40% 和 3.55%，"
        "种子范围为 2.49–4.05% 和 2.72–4.12%；返回 X 为 4.12%。"
        "表 5 显示，场损失结果随模板变化。在四点模板下，外部缩放和场损失先验在每个种子上都低于返回 X，"
        "对应约 30% 的改善。在六点模板下，二者均值低 14–17%，且每个种子都不高于返回 X。"
        "在八点模板下，均值略高于返回 X，但种子范围重叠，因此不作排序结论。"
        "在十点模板下，每个种子都更高，约高出两倍。"
        "壁面通量先验在四点、六点和八点模板下分别为 2.25%、1.93% 和 2.94%，"
        "比返回 X 低约 48%、53% 和 28%，且每个种子都更低；"
        "在十点模板下升至 5.32%，每个种子都高于 4.17%。"
        "这一模式与高阶单侧模板放大了场范数无法分辨的微小近壁误差相符。"
    ],
    77: [
        "在 ε = 1.2 附近，随机壁返回 X 的 Nu 误差约为 3.0%，高于经典腔的 0.65%；"
        "这可能反映了随机壁族中额外的上下壁拨盘。该区间内壁面通量先验为 1.28%，经典腔上为 0.11%。"
        "表 4 报告了 200 个经典腔样本。场损失先验将中位温度误差从 8.4% 降至 0.09%。"
        "其全局归一化六点双壁 Nu 误差为 2.14%，返回 X 为 0.65%。"
        "热壁积分误差为 0.67%，而中位局部分布 L1 变化为 4.22%。"
    ],
    79: [
        "图 2.  ",
        "600 组随机边界配对上的三种子温差区间误差。"
        "(a) 相对返回 X 的通道平均场误差。(b) 全局归一化六点双壁 Nu 误差。"
        "阴影带跨越种子最小值与最大值。除 ε₀ = 1.2 外，所有区间均为温差外推；ε > 1.3 为留出划分。",
    ],
    80: ["表 4.  ", "200 个留出经典腔样本上的场误差与传热误差"],
    81: [
        "场误差为三个随机种子的中位数。Nu 误差使用双壁全局归一化均值和六点模板；"
        "壁面通量 Nu 条目来自表 6 的两随机种子匹配运行。"
    ],
    82: ["表 5.  ", "ε > 1.3 时随机壁模板敏感性"],
    83: [
        "数值为三个随机种子和 218 个样本上的双壁 Nu 误差均值（种子最小值–最大值），单位为百分比。"
        "在八点模板下，范围与返回 X 重叠，因此不作排序结论。"
        "在十点模板下，场损失模式更差，壁面通量增益反转。"
    ],
    84: [
        "图 3 显示两个误差的逐样本关系。壁面敏感训练会改变边界估计，"
        "但表 6 的完整模板矩阵表明，最低误差出现在训练所用模板上。"
        "本文以该矩阵为证据；匹配的六点结果不解释为独立物理验证。"
    ],
    85: ["表 6.  ", "完整训练与评估模板矩阵的全局归一化双壁 Nu 误差"],
    86: [
        "数值为 200 个留出经典腔样本上的百分比。每个壁面通量目标使用两个随机种子。"
        "“四目标均值”表示在四个模板目标的算术平均上训练的模型。粗体数值表示匹配对角线。"
    ],
    88: [
        "图 3.  ",
        "逐样本温度场误差与双壁 Nu 误差。阴影区表示场误差低于 1% 且 Nu 误差高于 2%。",
    ],
    89: ["4.5. 三维与成本核验"],
    90: [
        "三维指数检查包含三个 Rayleigh 数下的 33 个配对样本。"
        "10⁴ 集包含来自三种流动和五个温差的 15 个样本。"
        "3×10⁴ 和 10⁵ 集分别包含来自三种流动和三个温差的 9 个样本，ε = 0.4、1.2 和 1.9。"
        "拟合指数仍接近二维值。10⁴ 值为三个逐流动拟合的平均。"
        "两个九样本集使用公共指数和每个流动单独的截距，因此预因子差异不会进入斜率。表 7 列出这三个集合。"
    ],
    91: ["表 7.  ", "三维指数检查"],
    92: [
        "数值为拟合的领头阶指数。10⁴ 条目为三个逐流动拟合的平均。"
        "3×10⁴ 和 10⁵ 条目使用流动相关截距和公共斜率。样本数分别为 15、9 和 9。"
    ],
    93: [
        "在 15 样本 10⁴ 集上，留一温差 ROM 将 u_x 误差从 0.193 降至 0.081，"
        "u_y 从 0.188 降至 0.150，θ 从 0.0362 降至 0.0270，p 从 0.1617 降至 0.0980。"
        "ROM 误差的样本级标准差分别为 0.061、0.100、0.019 和 0.077，表明增益随流动变化。"
        "这些检查支持场因子分解方向，但不提供三维壁面通量结果。"
    ],
    94: [
        "在 64² 网格上，600 样本基准的中位配对求解耗时为 33.9 s，其中 Boussinesq 为 11.7 s，可压缩为 22.3 s。"
        "用代理模型替代可压缩成员后，一次配对评估降至 11.7 s，加速 2.9 倍。"
        "100 温差扫描采用单独计时：其中位 Boussinesq、可压缩和配对求解分别为 16.0、37.5 和 55.8 s，"
        "且中位数相加并不具有按项可加性。在该扫描中，一次 Boussinesq 求解加 100 次代理评估耗时 16.6 s，"
        "而一次 Boussinesq 求解加 100 次可压缩求解约需 3.77×10³ s；"
        "不计数据生成和训练时，加速约 230 倍。"
    ],
    95: [
        "作为外部求解器检查，在 Ra = 10⁶、Pr = 0.71 时，256² Boussinesq 解给出 Nu = 8.793，"
        "而 Le Quéré [18] 为 8.825，相差 0.36%。64² 和 128² 的值分别为 8.563 和 8.759。"
    ],
    96: ["5. 局限性"],
    97: [
        "主要实验为二维稳态。研究限于 ε < 2。Mach 数约为 10−3。"
        "三维证据只使用一个分辨率，并集中于场预测。跨族迁移只测试了两个生成器族。"
        "拟合预因子在已测试流动族之间变化，其跨 Rayleigh 数迁移尚未测试。"
        "代理模型 Nu 评估从 ε = 0.2 开始；对于 300 K 参考温度，未覆盖约 60 K 以下的温差。"
    ],
    98: [
        "保留系统使用常数黏度和热导率。在 ε = 1.9 时，冷壁温度为 T0 的 5%，"
        "对 300 K 参考约为 15 K，超出空气输运性质范围。"
        "因此，强温差情形是理想气体、常物性的数值压力测试，而非物理空气工况。"
    ],
    99: [
        "627 个标定点来自 134 个壁面模态族。压力指数依赖固定规范，温度具有流动相关幅值，不共享公共指数。"
    ],
    100: [
        "64² 可压缩目标未达到网格收敛。在最高 Rayleigh 数下，网格加密使热壁修正变化 0.4 到 0.6 个百分点。"
        "壁面通量误差与训练和评估所用模板相关。"
        "本研究未包含 H1、Sobolev 或直接 Nu 约束基线；"
        "因此，壁面通量结果是估计器依赖性的诊断，而非与模板无关的热通量精度结论。"
    ],
    101: ["6. 结论"],
    102: [
        "Boussinesq–可压缩修正遵循领头阶温差因子分解。"
        "627 组配对标定在测试族内支持 R = Aε[1 + O(ε)]，速度与压力指数接近 1，拟合预因子随流动不同。"
        "该结构为代理学习提供了紧凑表示：ε 提供幅值，X 提供空间形状。"
    ],
    103: [
        "在已测试的随机壁族内，外部 ε 缩放将通道平均场误差从 0.129 降至 0.085。"
        "该增益仅针对场：场损失复用对 Nu 的影响取决于温差区间和模板，在四点模板下约降低 30%，"
        "在十点模板下约为返回 X 误差的两倍，而在 ε = 0.2–0.6 没有分辨出的增益。"
        "六点壁面通量先验将强温差 Nu 误差降至 1.9%，但结果在十点模板下反转。"
        "因此，壁面热通量应单独评估，并与其模板一并报告。"
    ],
    104: [
        "跨族测试表明存在族级边界。较窄的经典先验无法覆盖随机壁；"
        "而在 ε = 1.2 的 200 个经典腔样本上，宽随机壁先验达到 0.09% 的中位温度误差和 2.14% 的 Nu 误差，"
        "返回 X 的 Nu 误差为 0.65%。这支持族级场迁移，并要求单独报告 Nu。"
        "未来工作将加入壁面解析三维测试、梯度感知目标、更宽族标定，以及可训练曲率的 P2 变体。"
    ],
    105: ["参考文献"],
    124: ["数据与代码可用性"],
    125: [
        "公开配对数据按原始许可证使用。精选配对子集、存储结果和复现脚本随稿提供；"
        "原始求解器输出可应要求提供。"
    ],
    126: ["生成式人工智能披露"],
    127: [
        "作者使用生成式人工智能助手辅助分析脚本、数值一致性检查和语言编辑。"
        "作者审阅了全部技术内容，并对论文的准确性、解释和结论负责。"
    ],
    128: ["利益冲突"],
    129: ["作者声明不存在影响本工作的利益冲突。"],
}


TABLE_TEXT: dict[tuple[int, int, int], str] = {
    (0, 0, 0): "罗马字母",
    (0, 0, 1): "定义",
    (0, 0, 2): "希腊字母",
    (0, 0, 3): "定义",
    (0, 1, 1): "R = Aε[1 + O(ε)] 中的预因子",
    (0, 1, 3): "相对温差",
    (0, 2, 1): "修正 Y − X",
    (0, 2, 3): "归一化温度",
    (0, 3, 1): "总能量与内能",
    (0, 3, 3): "黏性应力张量",
    (0, 4, 1): "Froude 数",
    (0, 4, 3): "密度",
    (0, 5, 1): "Mach 数",
    (0, 5, 3): "两侧壁温差",
    (0, 6, 1): "壁面 Nusselt 数",
    (0, 7, 1): "压力",
    (0, 8, 1): "一阶与二阶修正场",
    (0, 9, 1): "压力功张量",
    (0, 10, 1): "Prandtl 数",
    (0, 10, 3): "比热比",
    (0, 11, 1): "Rayleigh 数",
    (0, 12, 1): "相对修正范数",
    (0, 12, 3): "二次曲率系数",
    (0, 13, 1): "Reynolds 数，Re = (Ra/Pr)^1/2",
    (0, 14, 1): "一阶与二阶展开源项",
    (0, 15, 1): "温度",
    (0, 16, 1): "速度矢量",
    (0, 17, 1): "重力加速度",
    (0, 18, 1): "Boussinesq 解与低 Mach 可压缩解",
    (0, 19, 1): "线性化低 Mach 算子",
    (0, 20, 1): "壁面 Fourier 模态元组 (m_L,m_R,m_T,m_B)",
    (1, 0, 0): "通道",
    (1, 0, 1): "预因子 A",
    (1, 0, 2): "m，627 点",
    (1, 0, 3): "R²，627 点",
    (1, 0, 4): "m，600 点核心集",
    (1, 0, 5): "核心族 95% 区间",
    (1, 3, 0): "p，固定规范",
    (2, 0, 0): "模型",
    (2, 0, 5): "通道平均",
    (2, 1, 0): "返回 X",
    (2, 2, 0): "朴素残差",
    (2, 3, 0): "外部 ε/ε₀ 缩放 ≡ 目标 D/ε",
    (3, 0, 0): "协议",
    (3, 0, 1): "模型",
    (3, 1, 0): "本地数据，外推",
    (3, 1, 1): "ε 感知因子分解",
    (3, 2, 0): "本地数据，外推",
    (3, 2, 1): "可迁移先验",
    (3, 3, 0): "经典腔 → 随机壁，外推",
    (3, 3, 1): "朴素",
    (3, 4, 0): "经典腔 → 随机壁，外推",
    (3, 4, 1): "可迁移先验",
    (3, 5, 0): "经典腔 → 随机壁，插值",
    (3, 5, 1): "朴素",
    (3, 6, 0): "经典腔 → 随机壁，插值",
    (3, 6, 1): "可迁移先验",
    (4, 0, 0): "模型",
    (4, 0, 1): "中位温度误差",
    (4, 0, 2): "双壁 Nu 误差",
    (4, 1, 0): "返回 X",
    (4, 2, 0): "场损失先验",
    (4, 3, 0): "壁面通量先验",
    (5, 0, 0): "模型",
    (5, 0, 1): "4 点",
    (5, 0, 2): "6 点",
    (5, 0, 3): "8 点",
    (5, 0, 4): "10 点",
    (5, 1, 0): "返回 X",
    (5, 2, 0): "外部 ε/ε₀ 缩放",
    (5, 3, 0): "场损失先验",
    (5, 4, 0): "壁面通量先验",
    (6, 0, 0): "训练目标",
    (6, 0, 1): "4 点",
    (6, 0, 2): "6 点",
    (6, 0, 3): "8 点",
    (6, 0, 4): "10 点",
    (6, 1, 0): "返回 X",
    (6, 2, 0): "场损失先验",
    (6, 3, 0): "4 点壁面损失",
    (6, 4, 0): "6 点壁面损失",
    (6, 5, 0): "8 点壁面损失",
    (6, 6, 0): "10 点壁面损失",
    (6, 7, 0): "四目标均值",
    (7, 0, 0): "Rayleigh 数",
}

PAGE_BREAK_BEFORE = (23, 36, 49, 62, 72, 78, 85, 93)


def main() -> None:
    figure_paths = generate_figures()
    doc = Document(SOURCE)
    for index, parts in PARAGRAPHS.items():
        replace_runs(doc.paragraphs[index], parts)
    for (table_index, row, col), text in TABLE_TEXT.items():
        replace_cell(doc.tables[table_index].cell(row, col), text)
    for index in PAGE_BREAK_BEFORE:
        doc.paragraphs[index].paragraph_format.page_break_before = True

    replace_runs(
        doc.sections[0].footer.paragraphs[0],
        ["预印本投稿至《International Journal of Heat and Mass Transfer》"],
    )

    figure_shapes = [doc.inline_shapes[i] for i in (7, 8, 9)]
    for shape, path in zip(figure_shapes, figure_paths, strict=True):
        embed = shape._inline.graphic.graphicData.pic.blipFill.blip.embed
        doc.part.related_parts[embed]._blob = path.read_bytes()

    for paragraph in doc.paragraphs:
        for run in paragraph.runs:
            if run.text:
                run.font.name = run.font.name or "Times New Roman"
                run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "SimSun")
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        if run.text:
                            run.font.name = run.font.name or "Times New Roman"
                            run._element.get_or_add_rPr().rFonts.set(
                                qn("w:eastAsia"), "SimSun"
                            )

    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
