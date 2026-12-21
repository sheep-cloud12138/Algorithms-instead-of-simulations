from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "论文"
FIGS = PAPER / "figs"
OUT = PAPER / "manuscript_revision_v3_zh.docx"

BLACK = "000000"
GRID = "D9D9D9"
HEADER_FILL = "1F4E79"
ALT_FILL = "EAF1F8"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=90, start=100, bottom=90, end=100) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "5")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), GRID)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_run_font(run, name: str, size: float | None = None, bold: bool | None = None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)
    set_run_font(run, "Times New Roman", 9)


def setup_document() -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.72)
    section.left_margin = Inches(0.88)
    section.right_margin = Inches(0.88)
    section.header_distance = Inches(0.3)
    section.footer_distance = Inches(0.35)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "SimSun"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.first_line_indent = Cm(0.74)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for style_name, size, before, after in (
        ("Heading 1", 14, 12, 6),
        ("Heading 2", 11.5, 9, 4),
    ):
        style = styles[style_name]
        style.font.name = "Microsoft YaHei"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.first_line_indent = Cm(0)
        style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    add_page_number(section.footer.paragraphs[0])
    return doc


def add_title(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(20)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run("单温差配对数据跨温差复用研究")
    set_run_font(run, "Microsoft YaHei", 20, True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(20)
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run("Boussinesq 与可压缩自然对流代理模型的因子化标度")
    set_run_font(run, "Microsoft YaHei", 12.5, False)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run("摘要")
    set_run_font(run, "Microsoft YaHei", 13, True)

    abstract = (
        "强温差自然对流的可压缩修正通常依赖成对数值解。现有公开数据多固定在单一温差，"
        "模型一旦离开训练温差，就只能重复记住的修正场。本文研究这种单温差配对数据能否"
        "跨温差复用。由低 Mach 方程展开得到一阶关系 D = εP(X) + O(ε²)，其中 ε = ΔT/T0，"
        "X 为 Boussinesq 解，P(X) 的空间形状由 X 决定。627 个配对解覆盖 ε = 0.02 至 1.9，"
        "速度与压力的名义指数接近 1；按 134 个壁面模态族整体重采样后，区间明显变宽，"
        "因此本文采用一阶因子化 R = Aε[1+O(ε)]，而不把它解释成精确幂律。"
    )
    p = doc.add_paragraph(abstract)
    p.paragraph_format.space_after = Pt(5)

    abstract2 = (
        "在同一随机壁面族内，将 ε0 = 1.2 训练的普通残差模型在外部乘以 ε/ε0，"
        "即可把外推划分的通道平均相对 L2 误差从 0.129 降到 0.085；直接学习 P(X) 的因子化模型与之相同。"
        "该收益可以理解为一次配对求解覆盖多个温差。跨到经典方腔族时，迁移失败，说明可传递的是温差依赖，"
        "不可直接传递的是由流场决定的前因子。"
    )
    p = doc.add_paragraph(abstract2)
    p.paragraph_format.space_after = Pt(5)

    abstract3 = (
        "传热评价给出另一项必要约束。在 200 个经典方腔留出样本上，温度场误差仅 0.10% 的模型，"
        "六点模板下的双壁 Nu 误差为 2.14%；加入壁面热流罚项后，匹配模板误差为 0.11%，"
        "但换成非匹配模板会升到 0.44% 至 1.60%。完整的 4×4 训练与评价矩阵说明，低 Nu 误差依赖训练和评价共享同一壁面估计器。"
        "因此，本文将单温差数据复用作为主结果，并把场误差与 Nu 的脱耦作为代理模型选型时必须单独报告的诊断。"
    )
    p = doc.add_paragraph(abstract3)
    p.paragraph_format.space_after = Pt(10)

    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run("关键词：")
    set_run_font(run, "Microsoft YaHei", 9.5, True)
    run = p.add_run("自然对流；Boussinesq 近似；低 Mach 流动；代理模型；数据复用；Nusselt 数")
    set_run_font(run, "SimSun", 9.5)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run("说明")
    set_run_font(run, "Microsoft YaHei", 9, True)
    run = p.add_run(
        "  本文重排了研究叙事，并以完整 4×4 壁面模板审计统一 Nu 数值。"
        "所有模型误差均相对 64² 可压缩目标计算。"
    )
    set_run_font(run, "SimSun", 9)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph(style=f"Heading {level}")
    run = p.add_run(text)
    set_run_font(run, "Microsoft YaHei", 14 if level == 1 else 11.5, True)


def add_body(doc: Document, text: str, indent: bool = True) -> None:
    p = doc.add_paragraph(text)
    if not indent:
        p.paragraph_format.first_line_indent = Cm(0)


def add_bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Cm(0.7)
    p.paragraph_format.first_line_indent = Cm(-0.25)
    p.paragraph_format.space_after = Pt(3)
    p.add_run(text)


def add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(7)
    p.paragraph_format.keep_with_next = False
    run = p.add_run(text)
    set_run_font(run, "SimSun", 9)


def add_table_caption(doc: Document, number: int, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(f"表{number}  ")
    set_run_font(run, "Microsoft YaHei", 9, True)
    run = p.add_run(title)
    set_run_font(run, "SimSun", 9, False)


def add_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    number: int,
    title: str,
    note: str = "",
    highlight_diagonal: bool = False,
):
    add_table_caption(doc, number, title)
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    header = table.rows[0]
    repeat_header(header)
    for i, (cell, value) in enumerate(zip(header.cells, headers)):
        cell.width = Inches(widths[i])
        set_cell_margins(cell)
        set_cell_shading(cell, HEADER_FILL)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(value)
        set_run_font(run, "Microsoft YaHei", 8.5, True)
        run.font.color.rgb = RGBColor(255, 255, 255)

    for r_idx, values in enumerate(rows):
        row = table.add_row()
        prevent_row_split(row)
        for c_idx, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Inches(widths[c_idx])
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if r_idx % 2 == 1:
                set_cell_shading(cell, ALT_FILL)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(value)
            diagonal = highlight_diagonal and c_idx == r_idx - 1 and 2 <= r_idx <= 5
            set_run_font(run, "SimSun", 8.5, diagonal)

    if note:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(8)
        run = p.add_run(note)
        set_run_font(run, "SimSun", 8.5)


def make_equation_images(tmpdir: Path) -> list[Path]:
    equations = [
        r"$T=T_0(1+\varepsilon\theta),\qquad "
        r"\varepsilon=\Delta T/T_0,\qquad "
        r"\rho=(1+\varepsilon\theta)^{-1}$",
        r"$D=Y-X=-\varepsilon\mathcal{L}^{-1}S_1[X]"
        r"-\varepsilon^2\mathcal{L}^{-1}S_2[X]+\cdots"
        r"=\varepsilon P(X)+\varepsilon^2Q(X)+\cdots$",
        r"$\nabla\!\cdot\!\boldsymbol{u}_1"
        r"=\nabla\!\cdot\!(\theta_0\boldsymbol{u}_0)$",
        r"$R=\|Y-X\|/\|Y\|=A\varepsilon\,[1+\mathrm{O}(\varepsilon)]$",
        r"$\hat Y_{\mathrm{plain}}=X+N(X),\qquad "
        r"\hat Y_{\mathrm{scale}}=X+\frac{\varepsilon}{\varepsilon_0}N(X),"
        r"\qquad \hat Y_{\mathrm{prior}}=X+\varepsilon N_P(X)$",
    ]
    paths = []
    for i, equation in enumerate(equations, 1):
        fig = plt.figure(figsize=(10, 1.2))
        fig.patch.set_facecolor("white")
        fig.text(0.5, 0.5, equation, ha="center", va="center", fontsize=21, color="black")
        path = tmpdir / f"equation_{i}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
        plt.close(fig)
        paths.append(path)
    return paths


def add_equation(doc: Document, path: Path, number: int) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(6.68), WD_TAB_ALIGNMENT.RIGHT)
    with Image.open(path) as im:
        natural_width = im.width / 300
        width_in = min(5.65, natural_width)
    p.paragraph_format.left_indent = Inches(max(0, (6.70 - width_in - 0.45) / 2))
    p.add_run().add_picture(str(path), width=Inches(width_in))
    run = p.add_run(f"\t({number})")
    set_run_font(run, "Times New Roman", 9)


def add_figure(doc: Document, path: Path, number: int, caption: str, width_in: float) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width_in))
    add_caption(doc, f"图{number}  {caption}")


def make_stencil_heatmap() -> Path:
    data = json.loads((PAPER / "stencil_matrix_summary.json").read_text(encoding="utf-8"))
    rows = []
    labels = []
    for order in ("4", "6", "8", "10"):
        labels.append(f"Train {order} pt")
        values = np.array(
            [data["complete_diagonal"][order]["across_seed"][f"m{col}"]["mean"] for col in (4, 6, 8, 10)],
            dtype=float,
        )
        rows.append(values)
    matrix = np.vstack(rows)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    image = ax.imshow(matrix, cmap="YlGnBu_r", vmin=0, vmax=3.1)
    ax.set_xticks(range(4), [f"{p} pt" for p in (4, 6, 8, 10)])
    ax.set_yticks(range(4), labels)
    ax.set_xlabel("Evaluation stencil")
    ax.set_ylabel("Wall-flux training stencil")
    ax.set_title("Matched estimator controls the apparent Nu accuracy", pad=12)
    for i in range(4):
        for j in range(4):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if value < 1.0 else "black",
                fontweight="bold" if i == j else "normal",
            )
            if i == j:
                ax.add_patch(
                    plt.Rectangle((j - 0.49, i - 0.49), 0.98, 0.98, fill=False, lw=2.2, ec="#C94C4C")
                )
    cbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label("Both-wall Nu error (%)")
    fig.tight_layout()
    path = PAPER / "figs" / "fig_revision_stencil_matrix.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def add_front_matter_and_intro(doc: Document, eqs: list[Path]) -> None:
    add_title(doc)
    doc.add_page_break()

    add_heading(doc, "1 引言")
    add_body(
        doc,
        "稳态自然对流是热设计、电子散热与能源设备分析中的基础问题。高保真求解通常要同时计算流动、"
        "温度与密度变化；在强温差下，Oberbeck-Boussinesq 近似与低 Mach 可压缩方程的差异还会改变局部传热。"
        "已有研究已系统讨论这一差异的物理背景和数值表现[1-5]。代理模型可以减少重复求解，但训练一个可靠代理模型"
        "通常需要成对的低保真与高保真样本[6-10]。"
    )
    add_body(
        doc,
        "现有公开配对数据往往只对应一个温差。Menglik 等公开了 4000 组二维稳态 Boussinesq 与可压缩配对解，"
        "但温差固定为 ε = 1.2[11]。网络在该数据上学到的修正场只适用于这个温差。Boussinesq 输入本身不含 ε，"
        "所以换温差时输入不会变化，而应加入的修正必须随 ε 改变。若每个新温差都重新生成配对解，代理模型的主要成本并没有消失。"
    )
    add_body(
        doc,
        "本文把问题限定为：在一个已测试的边界条件族内，一次单温差配对求解能否覆盖其他温差。"
        "低 Mach 方程在 Boussinesq 解附近展开后，首阶修正由一个不含 ε 的线性算子作用在 Boussinesq 解上。"
        "这给出可检验的因子化形式：温差控制修正幅值，流场控制修正形状。代理模型因此只需学习空间形状，"
        "ε 可以在网络外部乘回。"
    )
    add_body(doc, "本文的主要工作如下。", indent=False)
    add_bullet(
        doc,
        "从低 Mach 方程推导首阶因子化，并用 627 个覆盖 ε = 0.02 至 1.9 的配对解检验。"
    )
    add_bullet(
        doc,
        "用 134 个壁面模态族的聚类重采样估计指数和曲率的不确定度，区分近似一阶规律与精确幂律。"
    )
    add_bullet(
        doc,
        "在同一随机壁面族内比较普通残差、外部缩放和因子化目标，并检验跨族边界。"
    )
    add_bullet(
        doc,
        "通过完整的壁面模板矩阵说明，场误差不能直接替代 Nu 误差；匹配模板下的低误差只作为估计器诊断。"
    )

    add_heading(doc, "2 理论与可检验关系")
    add_heading(doc, "2.1 两个成员与一个温差参数", 2)
    add_body(
        doc,
        "每个样本由同一网格上的两个稳态解组成。X 为 Boussinesq 解，包含速度、温度和压力；"
        "Y 为低 Mach 可压缩解，同时包含密度变化。两者使用相同的初始场、壁温种子、无滑移边界和离散格式，"
        "沿同一条解分支推进。经典等温侧壁方腔是测试边界条件族中的一个单模态特例。"
    )
    add_body(
        doc,
        "取参考温度 T0，并定义相对温差 ε = ΔT/T0。Boussinesq 方程只通过 Rayleigh 数和归一化温度进入，"
        "因此固定 Ra 时，X 对 ε 不敏感。数值上，在 20 个配置、每个 5 个温差上，X 的最大相对偏差为 9.77×10−8，"
        "已达到求解器收敛下限。这个检验说明：决定修正幅值的 ε 并不在 Boussinesq 输入中，代理模型无法仅凭 X 恢复绝对修正大小。"
    )
    add_equation(doc, eqs[0], 1)

    add_heading(doc, "2.2 一阶因子化", 2)
    add_body(
        doc,
        "将温度写成参考温度加相对温差的形式，并利用理想气体密度关系。浮力项展开后，常数项由静水压力平衡，"
        "下一阶给出 Boussinesq 方程，再下一阶给出密度调制造成的修正。首阶质量方程带有非齐次项，"
        "其源项只依赖 Boussinesq 解和边界条件。"
    )
    add_equation(doc, eqs[2], 2)
    add_body(
        doc,
        "因此，一阶修正算子 L 由 X 和边界条件确定，但不显含 ε。修正场可以写成下面的形式。"
    )
    add_equation(doc, eqs[1], 3)
    add_body(
        doc,
        "公式(3)给出四项可检验推论：当 ε 趋近 0 时修正应消失；修正形状不应随 ε 旋转；"
        "首阶项应携带大部分修正能量；温差加倍时，修正幅值应按一阶近似缩放。"
        "在数值样本上，一阶项携带 86% 的修正能量，一阶与二阶合计携带 99.0%。"
        "当 ε 从 0.6 增加到 1.9 时，质量恒等式的余弦相似度由 0.994 降到 0.901，这个下降对应二阶项的增强。"
    )
    add_body(
        doc,
        "展开适用于冷壁温度仍为正的区间。在 ε = 1.9 时，冷壁温度为参考温度的 5%，密度展开已接近边界。"
        "因此本文把 ε < 2 作为明确适用域，而没有把一阶关系外推到更强温差。"
    )

    add_heading(doc, "2.3 从数据得到的近似标度", 2)
    add_body(
        doc,
        "为检验幅值关系，使用相对修正 R = ||Y−X|| / ||Y||。对 600 个随机壁面样本和 27 个低温差锚点共同拟合"
        "R = Aε^m。全样本的名义指数接近 1，但样本并非彼此独立：600 个核心点只包含 134 个壁面模态族。"
        "按族整体重采样后，u_x 和 p 的区间不再包含 1，说明“首阶近似成立”比“指数精确等于 1”更符合数据。"
    )
    add_equation(doc, eqs[3], 4)

    add_table(
        doc,
        ["通道", "前因子 A", "名义指数 m", "R²", "134 族 95% 区间"],
        [
            ["u_x", "0.147", "1.023 ± 0.018", "0.84", "1.030–1.136"],
            ["u_y", "0.193", "0.995 ± 0.019", "0.82", "0.939–1.058"],
            ["p（固定规范）", "0.148", "1.009 ± 0.015", "0.87", "1.075–1.166"],
        ],
        [1.35, 1.0, 1.25, 0.75, 1.65],
        1,
        "627 个配对解上的名义幂律拟合与族级不确定度",
        "± 为普通逐点标准误；最后一列为按 134 个壁面模态族整体重采样的 95% 区间。压力指数依赖固定规范。",
    )
    add_body(
        doc,
        "温度和压力需要分别处理。温度幅值依赖流场，自由幂律拟合的 R² 只有 0.22，斜率在不同配置子集上从 1.02 漂到 1.67，"
        "因此不纳入共同指数。用 Boussinesq 峰值速度归一后，多个数据集可以部分坍缩，但这仍是流场相关的经验修正。"
        "压力在统一均值和重力方向线性项之后才可比较；该指数依赖固定规范，不应解释为规范不变量。"
    )

    add_heading(doc, "3 数据与代理模型")
    add_heading(doc, "3.1 数据与划分", 2)
    add_body(
        doc,
        "标定集包含 600 个随机边界样本，覆盖 134 个壁面模态族，Ra 在 10² 至 10⁶ 之间对数均匀采样，"
        "ε 在 0.2 至 1.9 之间均匀采样；另有 27 个低温差锚点，ε 为 0.02、0.05 和 0.10。"
        "固定流场扫描包含 20 个配置和 5 个温差，同一配置内的 X 完全相同，可用于检验 ε 盲模型的理论下界。"
    )
    add_body(
        doc,
        "公开数据提供 4000 组 ε = 1.2 的随机壁面训练样本和 200 组经典方腔留出样本。"
        "迁移评价使用两种划分：外推划分训练 ε ≤ 1.3、测试 ε > 1.3，共 218 个样本；"
        "插值划分按 ε 分层，测试 200 个样本。另用 2:1 方腔、Pr = 4.38 和三维配对解作一致性检查。"
    )

    add_heading(doc, "3.2 残差模型与三种缩放方式", 2)
    add_body(
        doc,
        "所有网络采用残差预测。普通模型直接学习修正 D = Y−X；外部缩放模型在普通输出上乘以 ε/ε0；"
        "因子化模型学习 P(X) = D/ε。后两种形式在 ε0 上的训练目标相同，区别在于前者可以直接复用已有的普通模型。"
    )
    add_equation(doc, eqs[4], 5)
    add_body(
        doc,
        "主网络为宽度 32 的 U-Net，输入和输出按源数据逐通道标准差缩放。FNO 只用于检验规律是否依赖网络主干。"
        "训练使用 Adam、余弦退火和 150 个 epoch。公开数据模型使用三个随机种子；壁面模板矩阵使用两个种子。"
        "报告误差为逐通道相对 L2 误差，基线为直接返回 X。"
    )

    add_heading(doc, "4 结果")
    add_heading(doc, "4.1 一阶标度在多组数据上成立，前因子具有流场依赖", 2)
    add_body(
        doc,
        "速度与压力的名义指数都在 1 附近，低温差端截距与零一致。更重要的是，在不同几何、流体和三维分辨率下，"
        "首阶方向保持一致，而前因子随流动改变。2:1 方腔的前因子为 0.175、0.175、0.008 和 0.222，"
        "与单位方腔的 0.147、0.193、0.010 和 0.148 明显不同。把 Pr 从 0.71 改为 4.38，指数变化不超过 1.5%，"
        "但压力前因子仍变化 6.1%。三维三种壁面类型之间的前因子相差 2 至 13 倍。"
    )
    add_body(
        doc,
        "这说明代理模型的输入必须保留 X。一个常数 A 的查找表只能代表某个族，无法覆盖流场内部的差异。"
        "本文因此把 Aε 视为“正确的一阶依赖形式”，把 A(X) 视为需要由数据学习的流场泛函。"
    )

    add_heading(doc, "4.2 单温差数据在同一族内可以复用", 2)
    add_body(
        doc,
        "表2比较三种模型在公开随机壁面族上的外推误差。直接返回 X 的通道平均误差为 0.266。"
        "普通残差模型降至 0.129，但其修正只对应 ε0 = 1.2。把输出乘以 ε/ε0 后，误差降至 0.085；"
        "直接学习 D/ε 的因子化模型给出 0.085。两者在四个通道上的差别不足 0.001。"
    )
    add_table(
        doc,
        ["模型", "u_x", "u_y", "θ", "p", "通道平均"],
        [
            ["返回 X", "0.302", "0.373", "0.056", "0.332", "0.266"],
            ["普通残差", "0.142", "0.172", "0.023", "0.181", "0.129"],
            ["外部缩放 ε/ε0", "0.091", "0.108", "0.012", "0.129", "0.085"],
            ["因子化目标 D/ε", "0.091", "0.108", "0.012", "0.129", "0.085"],
        ],
        [1.45, 0.8, 0.8, 0.8, 0.8, 1.0],
        2,
        "公开 4000 组单温差数据在外推划分上的相对 L2 误差",
        "数值为三个种子的均值；外推划分为 ε > 1.3，n = 218。外部缩放与因子化目标几乎相同。",
    )
    add_figure(
        doc,
        FIGS / "fig6_transfer.png",
        1,
        "单温差数据在同一随机壁面族内可复用，而跨到经典方腔族后失败。"
        "上排为同族的外推与插值；下排为不同边界条件族。",
        6.25,
    )
    add_body(
        doc,
        "固定流场扫描进一步限定了信息极限。同一配置内的 X 在五个温差上完全相同，因此任何只依赖 X 且忽略 ε 的模型"
        "都必须输出同一个场。在 ε = 1.9 时，返回 X 的 u_x 误差为 0.388，仅在 ε = 1.2 训练的普通模型为 0.243，"
        "外部缩放后为 0.091。缺失的信息是标量 ε，网络容量无法补上。"
    )
    add_body(
        doc,
        "跨边界族时，结论改变。用 5000 组经典方腔样本训练的普通模型在随机壁面外推划分上没有得到稳定改善；"
        "因子化先验的外推误差也高于返回 X。原因不是 ε 标度失效，而是经典方腔的 A 与随机壁面族不同。"
        "因此本文的复用规则是“同族内跨温差”，而非“任意数据跨族迁移”。"
    )

    add_heading(doc, "4.3 场误差不能替代 Nu 误差", 2)
    add_body(
        doc,
        "传热评价使用 200 个经典方腔留出样本。仅场先验把温度场误差中位数从 8.4% 降到 0.10%，"
        "但在六点壁面模板下，双壁 Nu 误差反而为 2.14%，高于直接返回 X 的 0.67%。"
        "Boussinesq 与可压缩解之间的积分修正本身只有 0.67%，局部热流剖面的 L1 变化却有 4.25%。"
        "可压缩修正主要重分布壁面热流，沿壁面积分后大量抵消，因此内部场看起来准确时，边界层梯度仍可能产生明显偏差。"
    )
    add_table(
        doc,
        ["模型", "温度场误差中位数", "双壁 Nu 误差（六点）"],
        [
            ["返回 X", "8.4%", "0.67%"],
            ["仅场先验", "0.10%", "2.14%"],
            ["先验 + 壁面热流罚项", "0.13%", "0.11%"],
        ],
        [2.4, 1.7, 1.8],
        3,
        "经典方腔留出样本上的场误差与 Nu 误差",
        "表中 Nu 数值统一采用完整模板矩阵的六点评价，替换旧稿中与另一评价口径混用的 0.01%。"
        "所有模型误差均相对 64² 目标。",
    )
    add_figure(
        doc,
        FIGS / "fig_field_vs_nu.png",
        2,
        "逐样本温度场误差与双壁 Nu 误差。黄色区域表示温度场相对误差低于 1%、"
        "而 Nu 误差高于 2% 的样本。",
        5.75,
    )
    add_body(
        doc,
        "随机壁面族中的 22 个样本呈同样趋势：仅场先验的场误差中位数为 0.47%，Nu 误差中位数为 4.04%。"
        "由于样本量较小，本文只把它作为补充观察，不用它估计总体比例。"
    )

    add_heading(doc, "4.4 壁面罚项的收益依赖训练与评价模板", 2)
    add_body(
        doc,
        "加入壁面热流罚项后，六点模板下的双壁 Nu 误差降到 0.11%。为判断这一结果是否可迁移，"
        "分别用四点、六点、八点和十点模板训练，再在四种模板上交叉评价，每个目标训练两个种子。"
        "表4的每一行最低值都落在自身训练模板上，六点训练模型在六点评价为 0.11%，换到四点、八点和十点则分别为 0.44%、0.58% 和 1.60%。"
        "因此，0.11% 说明模型拟合了训练所用的离散壁面估计器，不能当作与模板无关的物理传热精度。"
    )
    add_table(
        doc,
        ["训练/模型", "4 点评价", "6 点评价", "8 点评价", "10 点评价"],
        [
            ["返回 X", "0.39", "0.67", "0.90", "1.11"],
            ["仅场先验", "1.45", "2.14", "2.88", "3.93"],
            ["4 点训练", "0.13", "1.26", "2.37", "3.00"],
            ["6 点训练", "0.44", "0.11", "0.58", "1.60"],
            ["8 点训练", "0.84", "0.70", "0.12", "1.57"],
            ["10 点训练", "0.67", "0.77", "0.62", "0.11"],
            ["四档目标均值", "0.95", "0.69", "0.27", "1.77"],
        ],
        [1.65, 1.0, 1.0, 1.0, 1.0],
        4,
        "完整 4×4 壁面训练与评价矩阵",
        "表中为 200 个经典方腔留出样本上的平均双壁 Nu 误差（%），每个训练模板使用两个种子。"
        "粗体为匹配训练模板的对角元。",
        highlight_diagonal=True,
    )
    add_body(
        doc,
        "另有一个从不使用壁面梯度训练的逐元素缩放映射。它在四种模板上的双壁 Nu 误差均高于返回 X，"
        "进一步说明只拟合场修正不能保证传热精度。该对照是一个警告性基线，并不替代直接的 H1 损失或 Nu 约束训练。"
    )
    add_body(
        doc,
        "目标网格也未完全收敛。Ra = 10⁶ 时，ε = 1.2 的热壁 ΔNu 在 64²、128² 和 256² 网格上分别为 0.82%、0.56% 和 0.44%；"
        "ε = 1.9 时，64²、128² 和 192² 网格分别为 −1.50%、−1.88% 和 −2.10%。"
        "因此，亚百分数误差只表示与 64² 目标的一致程度。"
    )
    add_figure(
        doc,
        make_stencil_heatmap(),
        3,
        "完整的壁面训练与评价矩阵。红色方框标出匹配模板。"
        "对角线上的低误差与非对角线的上升共同表明估计器依赖。",
        5.15,
    )

    add_heading(doc, "4.5 三维检查与计算成本", 2)
    add_body(
        doc,
        "三维配对数据包含三个 Rayleigh 数下的 33 个样本，只用于检查指数方向。另一个留一温差 POD-ROM 用 12 个三维场训练、"
        "3 个流场测试，u_x、u_y、θ 和 p 的相对返回 X 增益分别为 2.40、1.26、1.34 和 1.65 倍。"
        "该检查支持场预测的因子化方向，但没有三维壁面热流目标，也没有建立三维设计流程。"
    )
    add_body(
        doc,
        "在 64² 网格上，一对求解的中位时间为 33.9 s，其中 Boussinesq 成员为 11.7 s，可压缩成员为 22.3 s。"
        "代理模型只替代可压缩成员，端到端时间降到 11.7 s，约加速 2.9 倍。单场扫描 100 个温差时，"
        "一次 Boussinesq 求解加 100 次推理约需 16.6 s，而重复求解可压缩成员约需 3.77×10³ s；"
        "这一加速来自复用一次配对训练，而不是降低单次网络推理成本。"
    )

    add_heading(doc, "5 适用边界")
    add_body(
        doc,
        "本文结果对应二维稳态、ε < 2、Ma 约为 10⁻³ 的封闭腔自然对流。三维结果只有一个分辨率，"
        "且以场预测为主；跨族测试只覆盖两个生成器族。压力结论依赖固定压力规范，温度幅值没有共同指数。"
        "627 个点只来自 134 个壁面族，因此指数区间按族重采样解释。",
        indent=False,
    )
    add_body(
        doc,
        "数据复用成立的前提是保持边界条件族和 Ra 支持范围。跨族时必须重新学习前因子，不能只复用 A。"
        "壁面热流结果要求训练和评价使用同一模板；更换模板后收益明显减弱。"
        "本文没有比较 H1 损失、Sobolev 训练或直接 Nu 约束训练，因此壁面罚项只作为估计器诊断，不作为独立方法贡献。",
        indent=False,
    )

    add_heading(doc, "6 结论")
    add_body(
        doc,
        "Boussinesq 与低 Mach 可压缩解之间的修正可以按相对温差因子化。627 个配对解支持一阶幅值关系，"
        "速度与压力的名义指数接近 1；族级重采样表明，更稳妥的表述是 R = Aε[1+O(ε)]。"
        "前因子是由流场决定的泛函，因此模型应以 X 为输入学习形状，而不能使用常数查找表。"
    )
    add_body(
        doc,
        "在同一随机壁面族内，把 ε0 = 1.2 的普通模型在外部乘以 ε/ε0，外推误差从 0.129 降到 0.085，"
        "与直接学习 D/ε 的因子化模型基本一致。该方法使单温差配对数据可以覆盖多个温差，"
        "但跨到不同边界条件族时，前因子改变会使迁移失败。"
    )
    add_body(
        doc,
        "对传热代理模型，温度场 L2 误差不能替代壁面通量评价。经典方腔上，场误差 0.10% 的模型仍有 2.14% 的 Nu 误差；"
        "壁面罚项在匹配模板下可降到 0.11%，但非匹配模板会升到 0.44% 至 1.60%。"
        "后续工作报告 Nu 时，应同时给出壁面梯度估计器、目标网格误差和场范数，才能区分模型误差与评价器误差。"
    )

    add_heading(doc, "参考文献")
    references = [
        "Spiegel E A, Veronis G. On the Boussinesq approximation for a compressible fluid. The Astrophysical Journal, 1960, 131: 442-447.",
        "Gray D D, Giorgini A. The validity of the Boussinesq approximation for liquids and gases. International Journal of Heat and Mass Transfer, 1976, 19(5): 545-551.",
        "Zhang J, Wu Y, Gui N, et al. Investigation of compressible flow under low Mach number in an enclosed square cavity with a novel non-Boussinesq algorithm. Physics of Fluids, 2023, 35(12): 123120.",
        "Satake H, Tagawa T. Mathematical modeling for low-Mach-number compressible thermal convection analysis in a square enclosure. Physics of Fluids, 2024, 36(12): 127168.",
        "Pan X, Choi J I. Non-Oberbeck-Boussinesq effects on a water-filled differentially heated vertical cavity. Physics of Fluids, 2023, 35(11): 113609.",
        "Giacomini M, Díez P. Surrogates for physics-based and data-driven modelling of parametric systems: review and new perspectives. Archives of Computational Methods in Engineering, 2026, 33(6): 8519-8551.",
        "Lu L, Jin P, Pang G, et al. Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators. Nature Machine Intelligence, 2021, 3(3): 218-229.",
        "Wang S, Wang H, Perdikaris P. Learning the solution operator of parametric partial differential equations with physics-informed DeepONets. Science Advances, 2021, 7(40): eabi8605.",
        "Li Z, Kovachki N, Azizzadenesheli K, et al. Fourier neural operator for parametric partial differential equations. International Conference on Learning Representations, 2021.",
        "Raissi M, Perdikaris P, Karniadakis G E. Physics-informed neural networks: a deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics, 2019, 378: 686-707.",
        "Menglik N, Shao A, Hyde D. A neural surrogate approach for simulating natural convection problems. arXiv:2606.25259, 2026.",
        "Le Quéré P. Accurate solutions to the square thermally driven cavity at high Rayleigh number. Computers & Fluids, 1991, 20(1): 29-41.",
        "Jha P K. Residual-based error corrector operator to enhance accuracy and reliability of neural operator surrogates of nonlinear variational boundary-value problems. Computer Methods in Applied Mechanics and Engineering, 2023, 419: 116595.",
    ]
    for i, ref in enumerate(references, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.5)
        p.paragraph_format.first_line_indent = Cm(-0.5)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(f"[{i}]  ")
        set_run_font(run, "Times New Roman", 8.5, True)
        run = p.add_run(ref)
        set_run_font(run, "Times New Roman", 8.5)

    add_heading(doc, "数据与代码可用性")
    add_body(
        doc,
        "公开配对数据按原数据集的许可使用。本文整理的配对子集、结果文件和复现脚本随稿提供；"
        "原始求解器输出可依合理请求获取。",
        indent=False,
    )
    add_heading(doc, "生成式人工智能使用声明")
    add_body(
        doc,
        "作者使用生成式人工智能辅助整理分析脚本、检查数值一致性和编辑语言。作者复核了全部技术内容，"
        "并对论文的准确性、解释和结论负责。",
        indent=False,
    )
    add_heading(doc, "利益冲突声明")
    add_body(doc, "作者声明不存在影响本文工作的利益冲突。", indent=False)


def audit_docx(doc: Document) -> dict:
    text = "\n".join(p.text for p in doc.paragraphs)
    banned = [
        "Author Given Name",
        "Department, Institution",
        "zenodo.XXXXXXX",
        "sheep-cloud12138",
        "P2：",
        "The practical reading is simple",
    ]
    found = [item for item in banned if item in text]
    return {
        "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables),
        "inline_shapes": len(doc.inline_shapes),
        "characters": len(text),
        "banned_found": found,
    }


def main() -> None:
    doc = setup_document()
    with tempfile.TemporaryDirectory(prefix="revision_v3_eq_") as td:
        eqs = make_equation_images(Path(td))
        add_front_matter_and_intro(doc, eqs)
        doc.save(OUT)
    doc = Document(OUT)
    audit = audit_docx(doc)
    (PAPER / "manuscript_revision_v3_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(OUT)


if __name__ == "__main__":
    main()
