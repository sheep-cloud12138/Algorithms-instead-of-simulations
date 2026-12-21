from __future__ import annotations

import json
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

from build_revision_v3 import (
    FIGS,
    PAPER,
    add_bullet,
    add_caption,
    add_equation,
    add_page_number,
    make_equation_images,
    make_stencil_heatmap,
    prevent_row_split,
    repeat_header,
    set_cell_margins,
    set_run_font,
    setup_document,
)


OUT = PAPER / "manuscript_revision_v4_en.docx"
AUDIT = PAPER / "numeric_consistency_checks.md"


def configure_english_document() -> Document:
    doc = setup_document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)
    section.footer_distance = Cm(1.2)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.18
    normal.paragraph_format.space_after = Pt(4)
    for style_name in ("Heading 1", "Heading 2"):
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
        style.font.color.rgb = RGBColor(0, 0, 0)

    footer_container = section.footer
    footer_note = footer_container.paragraphs[0]
    footer_note.clear()
    footer_note.paragraph_format.first_line_indent = Cm(0)
    run = footer_note.add_run("Preprint submitted to International Journal of Heat and Mass Transfer")
    set_run_font(run, "Times New Roman", 8)
    footer_note.alignment = WD_ALIGN_PARAGRAPH.LEFT
    footer_page = footer_container.add_paragraph()
    add_page_number(footer_page)
    return doc


def add_english_title(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(22)
    p.paragraph_format.space_after = Pt(7)
    run = p.add_run(
        "Reusing Single-Contrast Paired Data for Non-Boussinesq Natural-Convection Surrogates: "
        "Leading-Order Temperature-Contrast Factorization and Its Transfer Boundary"
    )
    set_run_font(run, "Times New Roman", 17, True)
    p.paragraph_format.space_after = Pt(22)

    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(5)
    run = p.add_run("Abstract")
    set_run_font(run, "Times New Roman", 12, True)

    abstract = (
        "Surrogate models for non-Boussinesq natural convection are commonly trained on paired "
        "Boussinesq-compressible simulations at a single temperature contrast. Reusing that dataset "
        "at other contrasts is difficult because the Boussinesq input is unchanged while the required "
        "compressible correction changes. This paper asks whether a leading-order temperature-contrast "
        "factorization can make such data reusable within a tested boundary-condition family. Expanding "
        "the low-Mach equations about the Boussinesq solution gives D = εP(X) + O(ε²), where the "
        "flow-dependent operator P(X) is independent of ε. We examine this relation using 627 paired "
        "solutions covering a broad contrast range and use family-level resampling to quantify uncertainty. "
        "The nominal velocity and pressure exponents are close to one, while the resampled intervals favor "
        "a leading-order description rather than an exact power law. The main reuse result is obtained on "
        "a held-out extrapolation split: externally rescaling a single-contrast model reduced the "
        "channel-averaged relative L2 error from 0.129 to 0.085, matching a model trained directly on D/ε. "
        "Transfer to a different boundary-condition family failed because the prefactor is a functional "
        "of the flow. These results provide a practical rule for reusing single-contrast paired data within "
        "a supported flow family and identify the flow-dependent prefactor as the principal transfer boundary."
    )
    p = doc.add_paragraph(abstract)
    p.paragraph_format.space_after = Pt(9)

    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run("Keywords: ")
    set_run_font(run, "Times New Roman", 9.5, True)
    run = p.add_run(
        "natural convection; Boussinesq approximation; low-Mach flow; surrogate modeling; "
        "data reuse; Nusselt number"
    )
    set_run_font(run, "Times New Roman", 9.5)


def add_body(doc: Document, text: str, indent: bool = True) -> None:
    p = doc.add_paragraph(text)
    if not indent:
        p.paragraph_format.first_line_indent = Cm(0)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph(style=f"Heading {level}")
    run = p.add_run(text)
    set_run_font(run, "Times New Roman", 14 if level == 1 else 11.5, True)


def add_table_caption_en(doc: Document, number: int, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(f"Table {number}.  ")
    set_run_font(run, "Times New Roman", 9, True)
    run = p.add_run(title)
    set_run_font(run, "Times New Roman", 9)
    return p


def set_three_line_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = borders.find(qn(f"w:{edge}"))
        if element is None:
            element = OxmlElement(f"w:{edge}")
            borders.append(element)
        if edge in ("top", "bottom"):
            element.set(qn("w:val"), "single")
            element.set(qn("w:sz"), "12")
            element.set(qn("w:color"), "000000")
        else:
            element.set(qn("w:val"), "nil")
        element.set(qn("w:space"), "0")


def set_cell_bottom_border(cell, size: str = "8") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    bottom = borders.find(qn("w:bottom"))
    if bottom is None:
        bottom = OxmlElement("w:bottom")
        borders.append(bottom)
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "0")
    bottom.set(qn("w:color"), "000000")


def add_nomenclature_en(doc: Document) -> None:
    add_heading(doc, "Nomenclature", 1)
    rows = [
        ("A", "prefactor in R = Aε[1 + O(ε)]", "ε", "relative temperature contrast"),
        ("D", "correction Y − X", "θ", "normalized temperature"),
        ("Fr", "Froude number", "ρ", "density"),
        ("Ma", "Mach number", "κ", "curvature coefficient"),
        ("Nu", "Nusselt number", "ΔT", "wall-to-wall temperature contrast"),
        ("p", "pressure", "χ", "base-flow advection strength"),
        ("P, Q", "first- and second-order correction fields", "", ""),
        ("Pr", "Prandtl number", "", ""),
        ("R", "relative correction ||Y − X|| / ||Y||", "", ""),
        ("Ra", "Rayleigh number", "", ""),
        ("T", "temperature", "", ""),
        ("u", "velocity vector", "", ""),
        ("X, Y", "Boussinesq and compressible solutions", "", ""),
        ("L", "linearized low-Mach operator", "", ""),
    ]
    headers = ["Roman", "Definition", "Greek", "Definition"]
    widths = [0.65, 2.55, 0.65, 2.55]
    table = doc.add_table(rows=1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_three_line_borders(table)
    for i, (cell, value) in enumerate(zip(table.rows[0].cells, headers)):
        cell.width = Inches(widths[i])
        set_cell_margins(cell, top=60, bottom=60, start=60, end=60)
        set_cell_bottom_border(cell)
        p = cell.paragraphs[0]
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(value)
        set_run_font(run, "Times New Roman", 8.5, True)
    for values in rows:
        row = table.add_row()
        prevent_row_split(row)
        for c_idx, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Inches(widths[c_idx])
            set_cell_margins(cell, top=45, bottom=45, start=60, end=60)
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(value)
            set_run_font(run, "Times New Roman", 8.3, False)
            if c_idx in (0, 2):
                run.italic = True


def add_table_en(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    number: int,
    title: str,
    note: str = "",
    highlight_rows: tuple[int, ...] = (),
    highlight_diagonal: bool = False,
    page_break_before: bool = False,
) -> None:
    caption = add_table_caption_en(doc, number, title)
    caption.paragraph_format.page_break_before = page_break_before
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_three_line_borders(table)
    repeat_header(table.rows[0])
    for i, (cell, value) in enumerate(zip(table.rows[0].cells, headers)):
        cell.width = Inches(widths[i])
        set_cell_margins(cell)
        set_cell_bottom_border(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(value)
        set_run_font(run, "Times New Roman", 8.5, True)
        run.font.color.rgb = RGBColor(0, 0, 0)

    for r_idx, values in enumerate(rows):
        row = table.add_row()
        prevent_row_split(row)
        for c_idx, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Inches(widths[c_idx])
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_after = Pt(0)
            bold = r_idx in highlight_rows
            if highlight_diagonal and c_idx == r_idx - 1 and 2 <= r_idx <= 5:
                bold = True
            run = p.add_run(value)
            set_run_font(run, "Times New Roman", 8.5, bold)

    if note:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(7)
        run = p.add_run(note)
        set_run_font(run, "Times New Roman", 8.5)


def add_figure_en(doc: Document, path: Path, number: int, caption: str, width_in: float) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width_in))
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(7)
    run = p.add_run(f"Figure {number}.  ")
    set_run_font(run, "Times New Roman", 9, True)
    run = p.add_run(caption)
    set_run_font(run, "Times New Roman", 9)


def build_manuscript() -> None:
    doc = configure_english_document()
    with tempfile.TemporaryDirectory(prefix="revision_v4_eq_") as td:
        eqs = make_equation_images(Path(td))
        add_english_title(doc)
        doc.add_page_break()
        add_nomenclature_en(doc)

        add_heading(doc, "1. Introduction", 1)
        add_body(
            doc,
            "Can a paired dataset generated at one temperature contrast support surrogate predictions at "
            "other contrasts? This question is central to non-Boussinesq natural convection, where each "
            "high-fidelity sample combines a Boussinesq solution with a low-Mach compressible solution. "
            "Boussinesq theory remains the natural low-contrast limit, and its validity for liquids and gases "
            "has been examined for decades [1,2]. Strong-contrast studies have quantified departures in "
            "compressible and non-Oberbeck-Boussinesq convection [3-5]. Surrogate models can reduce the cost "
            "of repeated simulation [6-10], but a conventional residual surrogate still requires paired data "
            "at every target contrast."
        )
        add_body(
            doc,
            "The data bottleneck is visible in the public record. Menglik et al. released 4,000 paired "
            "two-dimensional Boussinesq-compressible solutions, all at a fixed temperature contrast [11]. "
            "A network trained on this dataset learns the correction for that contrast. The Boussinesq "
            "solution X does not contain the contrast ε = ΔT/T0, so a change in ε leaves X unchanged while "
            "the required correction changes. Recovering that dependence by new paired simulations would "
            "repeat the expense that the surrogate is intended to avoid."
        )
        add_body(
            doc,
            "This paper derives and tests a leading-order factorization that separates the temperature "
            "dependence from the flow dependence. Expanding the low-Mach equations about X gives a linear "
            "correction operator determined by X and the boundary conditions. The correction therefore takes "
            "the form εP(X), with ε setting the amplitude and X setting the spatial shape. The practical "
            "question is whether this structure can turn a single-contrast dataset into a multi-contrast "
            "surrogate within a supported family."
        )
        add_body(doc, "The paper makes three contributions.", indent=False)
        add_bullet(
            doc,
            "It derives the leading-order factorization and tests it on 627 paired solutions. "
            "The calibration spans ε = 0.02 to 1.9."
        )
        add_bullet(
            doc,
            "It quantifies uncertainty at the level of 134 wall-mode families and identifies the "
            "flow-dependent prefactor as the dominant transfer boundary."
        )
        add_bullet(
            doc,
            "It demonstrates single-contrast data reuse in a held-out extrapolation split and evaluates "
            "the separate role of field and wall-flux metrics in surrogate selection."
        )
        add_body(
            doc,
            "The central result is a reuse rule within a tested boundary-condition family. The heat-transfer "
            "analysis provides a supporting model-selection result and motivates reporting wall-gradient "
            "errors alongside field norms."
        )

        add_heading(doc, "2. Theory", 1)
        add_heading(doc, "2.1. Two members and one contrast parameter", 2)
        add_body(
            doc,
            "Each sample consists of a Boussinesq solution X and a low-Mach compressible solution Y on the "
            "same grid. Both members use the same initial field, wall-temperature seed, no-slip conditions, "
            "and discretization, and are advanced along the same solution branch. The classical differentially "
            "heated cavity is a single-mode member of the broader wall-condition family."
        )
        add_body(
            doc,
            "The Boussinesq solution depends on Ra and the normalized thermal boundary data. At fixed Ra, "
            "changing ε leaves the governing Boussinesq problem unchanged. Across 20 configurations with five "
            "contrasts each, the maximum relative deviation of X was 9.77×10−8, which is the convergence floor "
            "of the solver. The compressible correction nevertheless changes with ε. This separation of "
            "variables motivates the expansion below."
        )
        add_equation(doc, eqs[0], 1)

        add_heading(doc, "2.2. Leading-order factorization", 2)
        add_body(
            doc,
            "Writing T = T0(1 + εθ) and using ρ = (1 + εθ)−1, the buoyancy term separates into a hydrostatic "
            "constant, the Boussinesq term, and a sequence of density-modulation terms. The O(ε) mass balance "
            "contains a source driven by the Boussinesq solution."
        )
        add_equation(doc, eqs[2], 2)
        add_body(
            doc,
            "The corresponding linear operator is determined by X and the boundary conditions and does not "
            "contain ε explicitly. The correction consequently has the structure"
        )
        add_equation(doc, eqs[1], 3)
        add_body(
            doc,
            "Four numerical consequences follow: the correction vanishes as ε approaches zero; its shape is "
            "stable as the contrast changes; the first-order term carries most of the correction energy; and "
            "the amplitude is approximately proportional to ε. In the calibration data, the first-order term "
            "carries 86% of the correction energy, and the first two terms carry 99.0%. The cosine similarity "
            "of the mass-balance identity is 0.994 below ε = 0.6. It decreases to 0.901 at the largest contrast."
        )
        add_body(
            doc,
            "The expansion is used for ε < 2, where the cold-wall temperature remains positive. At ε = 1.9, "
            "the cold wall is 5% of the reference temperature, so the density expansion is close to its "
            "quantitative limit."
        )

        add_heading(doc, "2.3. Empirical scaling and family uncertainty", 2)
        add_body(
            doc,
            "The relative correction is R = ||Y − X|| / ||Y||. A fit of R = Aε^m over the calibration data "
            "places the nominal velocity and pressure exponents near one. The 600 core samples, however, "
            "contain 134 wall-mode families. Resampling entire families gives a more conservative uncertainty "
            "estimate and motivates the leading-order form"
        )
        add_equation(doc, eqs[3], 4)
        add_table_en(
            doc,
            ["Channel", "Prefactor A", "Nominal m", "R²", "Family-resampled 95% interval"],
            [
                ["u_x", "0.147", "1.023 ± 0.018", "0.84", "1.030–1.136"],
                ["u_y", "0.193", "0.995 ± 0.019", "0.82", "0.939–1.058"],
                ["p, fixed gauge", "0.148", "1.009 ± 0.015", "0.87", "1.075–1.166"],
            ],
            [1.35, 1.0, 1.25, 0.7, 1.9],
            1,
            "Nominal power-law fits and family-level uncertainty on 627 paired solutions",
            "The ± values are pointwise standard errors. The final column resamples the 134 wall-mode families. "
            "The pressure exponent uses the fixed gauge described below.",
        )
        add_body(
            doc,
            "Temperature follows a different pattern. Its free power-law fit has R² = 0.22. The fitted slope "
            "varies from 1.02 to 1.67 across configuration subsets. A collapse is obtained after scaling "
            "by the Boussinesq peak velocity, but the fitted amplitude remains dependent on the flow. Pressure "
            "requires a common gauge before comparison; its exponent is reported for that fixed gauge."
        )

        add_heading(doc, "3. Surrogate design and evaluation", 1)
        add_heading(doc, "3.1. Data and splits", 2)
        add_body(
            doc,
            "The calibration set contains 600 samples over 134 wall-mode families. Ra ranges from 10² to 10⁶. "
            "The contrast ranges from 0.2 to 1.9. Twenty-seven low-contrast checks span the small-ε end. "
            "A fixed-flow scan contains 20 configurations and five contrasts, with X identical within each "
            "configuration."
        )
        add_body(
            doc,
            "The public dataset contributes 4,000 training pairs at one contrast. It also provides 200 "
            "held-out classical-cavity samples. Transfer is evaluated on an extrapolation split, with "
            "training at ε ≤ 1.3 and testing above that threshold, and on a stratified interpolation split. "
            "A second geometry, Pr = 4.38 data, and 33 three-dimensional pairs provide consistency checks."
        )

        add_heading(doc, "3.2. Residual parameterizations", 2)
        add_body(
            doc,
            "All networks use a residual form. The plain model learns D = Y − X. The externally rescaled model "
            "multiplies a single-contrast plain correction by ε/ε0. The factorized model learns P(X) = D/ε. "
            "The latter two are algebraically equivalent at the training contrast and provide a direct test "
            "of whether the temperature dependence can be applied outside the network."
        )
        add_equation(doc, eqs[4], 5)
        add_body(
            doc,
            "The main backbone is a width-32 U-Net. Inputs and outputs are scaled by the source-data channel "
            "standard deviations. A Fourier neural operator is used as a backbone check. Training uses Adam, "
            "cosine annealing, and 150 epochs. Public-data transfer models use three seeds; the wall-stencil "
            "matrix uses two seeds per training target."
        )
        add_body(
            doc,
            "Field accuracy is measured by relative L2 error and compared with the return-X baseline. Nusselt "
            "number error is evaluated against the same compressible target on the 64² grid. The wall-flux "
            "loss and the matched Nu diagnostic use the same six-point one-sided stencil. Section 4.5 uses "
            "the complete cross-stencil matrix to separate this estimator choice from the field-model result."
        )

        add_heading(doc, "4. Results", 1)
        add_heading(doc, "4.1. The leading-order dependence is robust while the prefactor is flow-specific", 2)
        add_body(
            doc,
            "Velocity and pressure show nominal exponents near one, with intercepts consistent with zero at "
            "the low-contrast end. In an aspect-ratio-two cavity, both velocity prefactors become 0.175. "
            "The temperature and pressure prefactors become 0.008 and 0.222, respectively. These values differ "
            "substantially from the unit-cavity fits in Table 1. Across the paired Prandtl-number comparison, "
            "the exponent changes remain below 1.5%. The pressure prefactor changes by 6.1%. The "
            "three-dimensional wall types also differ in prefactor."
        )
        add_body(
            doc,
            "These results indicate that ε controls the leading-order amplitude and X controls the spatial "
            "shape. A surrogate therefore needs X as an input. A constant prefactor table can represent a "
            "single family, whereas a learned functional A(X) can accommodate variation within the training "
            "support."
        )

        add_heading(doc, "4.2. A single-contrast dataset supports other contrasts within its family", 2)
        add_body(
            doc,
            "Table 2 compares the three residual parameterizations on the held-out extrapolation split. The "
            "channel-averaged error falls from 0.266 for return X to 0.129 for the plain model. External "
            "rescaling lowers the error to 0.085. The factorized model gives the same channel-averaged error. "
            "Per-channel differences between the two factorized implementations are below 0.001."
        )
        add_table_en(
            doc,
            ["Model", "u_x", "u_y", "θ", "p", "Channel average"],
            [
                ["Return X", "0.302", "0.373", "0.056", "0.332", "0.266"],
                ["Plain residual", "0.142", "0.172", "0.023", "0.181", "0.129"],
                ["External ε/ε0 scaling", "0.091", "0.108", "0.012", "0.129", "0.085"],
                ["Factorized target D/ε", "0.091", "0.108", "0.012", "0.129", "0.085"],
            ],
            [1.75, 0.75, 0.75, 0.75, 0.75, 1.15],
            2,
            "Relative L2 error on the public-data extrapolation split",
            "Values are means over three seeds. The extrapolation split contains 218 samples with ε > 1.3.",
        )
        add_body(
            doc,
            "The fixed-flow scan exposes the information limit. Because X is identical for all five contrasts, "
            "an ε-blind map must return one field for all five targets. At the largest contrast, the plain "
            "single-contrast model gives a u_x error of 0.243. External scaling reduces it to 0.091. The scalar "
            "contrast supplies the information that the Boussinesq input cannot provide."
        )
        add_body(
            doc,
            "The same operation does not transfer across boundary-condition families. A model trained on "
            "5,000 classical-cavity pairs does not improve the random-wall extrapolation split, and the "
            "factorized model is also worse than return X there. The leading-order ε dependence remains, "
            "while the prefactor changes with the family. Cross-family use therefore requires recalibration."
        )
        add_heading(doc, "4.3. Pressure and temperature require separate treatment", 2)
        add_body(
            doc,
            "The two solvers store pressure in different gauges. Removing the mean, subtracting a linear "
            "gravity-aligned profile, and aligning the sign gives a sample-median magnitude ratio of 0.960 and "
            "a cosine similarity of 0.991. Under this common gauge, pressure follows the same leading-order "
            "temperature scaling as the velocity components."
        )
        add_body(
            doc,
            "Temperature is flow-dependent. A single exponent does not describe the calibration data, while "
            "normalization by the Boussinesq peak velocity produces a useful partial collapse across datasets. "
            "We treat this as an empirical flow-dependent amplitude and retain temperature in the factorized "
            "surrogate rather than forcing it into the common-exponent fit."
        )
        add_figure_en(
            doc,
            FIGS / "fig6_transfer.png",
            1,
            "Relative L2 error for same-family and cross-family transfer. The upper panels use the public "
            "random-wall family; the lower panels use the classical-cavity family.",
            5.6,
        )

        add_heading(doc, "4.4. Field accuracy and heat-transfer accuracy diverge", 2)
        add_body(
            doc,
            "The 200 classical-cavity samples show that field accuracy alone is an incomplete selection "
            "criterion. A field-only prior reduces the median temperature error from 8.4% to 0.09%. "
            "The six-point both-wall Nu error increases from 0.65% to 2.14%. The correction mainly "
            "redistributes the wall heat flux: the hot-wall integral error is 0.67%, and the median "
            "local-profile L1 change is 4.22%."
        )
        add_table_en(
            doc,
            ["Model", "Median temperature error", "Both-wall Nu error"],
            [
                ["Return X", "8.4%", "0.65%"],
                ["Field-only prior", "0.09%", "2.14%"],
            ],
            [2.4, 1.8, 1.7],
            3,
            "Field error and heat-transfer error on 200 held-out classical-cavity samples",
            "Field errors are medians. Nu errors are global-normalized means over both walls at the "
            "six-point stencil.",
        )
        add_body(
            doc,
            "The 22-sample random-wall subset shows the same qualitative pattern. The field-only prior has a "
            "median temperature error of 0.47% and a median Nu error of 4.04%. The subset is small, so we use "
            "it as a consistency check rather than a population estimate."
        )
        add_figure_en(
            doc,
            FIGS / "fig_field_vs_nu.png",
            2,
            "Per-sample temperature-field error and both-wall Nu error. The shaded region marks field error "
            "below 1% with Nu error above 2%.",
            4.45,
        )

        add_heading(doc, "4.5. Wall-flux accuracy depends on the gradient estimator", 2)
        add_body(
            doc,
            "Adding a wall-flux penalty to the field loss improves Nu accuracy when training and evaluation "
            "use the same stencil. To separate model improvement from estimator matching, we trained "
            "wall-flux U-Nets with four stencil orders and evaluated every checkpoint on all four. Each row "
            "has its minimum on the training stencil."
        )
        add_figure_en(
            doc,
            make_stencil_heatmap(),
            3,
            "Both-wall Nu error for the four wall-flux training targets and four evaluation stencils. "
            "Red boxes mark matched training and evaluation.",
            4.15,
        )
        doc.add_page_break()
        add_table_en(
            doc,
            ["Training target", "4-point", "6-point", "8-point", "10-point"],
            [
                ["Return X", "0.78", "0.65", "0.65", "0.74"],
                ["Field-only prior", "1.45", "2.14", "2.88", "3.93"],
                ["4-point wall loss", "0.13", "1.26", "2.37", "3.00"],
                ["6-point wall loss", "0.44", "0.11", "0.58", "1.60"],
                ["8-point wall loss", "0.84", "0.70", "0.12", "1.57"],
                ["10-point wall loss", "0.67", "0.77", "0.62", "0.11"],
                ["Mean of four targets", "0.95", "0.69", "0.27", "1.77"],
            ],
            [1.75, 0.95, 0.95, 0.95, 0.95],
            4,
            "Global-normalized both-wall Nu error for the complete training and evaluation stencil matrix. "
            "Values are percentages on 200 held-out classical-cavity samples; each wall-flux target uses "
            "two seeds. Bold values denote the matched diagonal.",
            "",
            highlight_diagonal=True,
        )
        add_body(
            doc,
            "The six-point-trained model remains accurate on its own stencil and deteriorates at other orders "
            "(Table 4). The diagonal minima and the off-diagonal rise show that the matched result measures "
            "consistency with a discrete wall-flux estimator."
        )
        add_body(
            doc,
            "A scaling-only field map that never uses a wall gradient is worse than return X on all four "
            "stencils. This control supports the field-versus-Nu distinction. It does not replace a direct "
            "H1, Sobolev, or Nu-constrained training baseline, which remains a separate comparison."
        )

        add_heading(doc, "4.6. Three-dimensional and cost checks", 2)
        add_body(
            doc,
            "The three-dimensional evidence consists of 33 paired samples at three Rayleigh numbers and a "
            "leave-one-contrast POD-ROM test. The ROM improves all four channels, with the largest gain in u_x "
            "and the smallest in u_y. This check supports the field-factorization direction; the available "
            "data do not include a three-dimensional wall-flux target."
        )
        add_body(
            doc,
            "On the 64² grid, a paired solve has a median time of 33.9 s. The Boussinesq member takes 11.7 s "
            "and the compressible member takes 22.3 s. Replacing the compressible member with the surrogate "
            "removes the latter cost. A flow scanned over many contrasts then requires one Boussinesq solve "
            "and a sequence of inexpensive inferences."
        )

        add_heading(doc, "5. Limitations", 1)
        add_body(
            doc,
            "The main experiments are two-dimensional and steady. They are limited to ε < 2. "
            "The Mach number is approximately 10−3. The three-dimensional evidence uses one resolution and "
            "focuses on field prediction. Cross-family transfer is tested for two generator families, and the "
            "prefactor must be recalibrated when the boundary-condition family or Rayleigh-number support "
            "changes."
        )
        add_body(
            doc,
            "The 627 calibration points come from 134 wall-mode families. Family-level resampling therefore "
            "gives wider intervals than a pointwise standard error. Pressure depends on a fixed gauge, and "
            "temperature has a flow-dependent amplitude that does not share the common exponent."
        )
        add_body(
            doc,
            "The compressible target on the 64² grid is not grid-converged. At the highest Rayleigh number, "
            "grid refinement changes the hot-wall correction by 0.4 to 0.6 percentage points. Wall-flux errors "
            "are additionally tied to the stencil used in training and evaluation. The present study does not "
            "include an H1, Sobolev, or direct Nu-constrained training baseline, so the wall-flux penalty is "
            "treated as a diagnostic rather than a template-independent accuracy claim."
        )

        add_heading(doc, "6. Conclusions", 1)
        add_body(
            doc,
            "The Boussinesq-compressible correction follows a leading-order temperature-contrast factorization. "
            "The 627-pair calibration supports R = Aε[1 + O(ε)], with velocity and pressure exponents near one "
            "and a prefactor that varies with the flow. This structure provides a compact representation for "
            "surrogate learning: ε supplies the amplitude and X supplies the spatial shape."
        )
        add_body(
            doc,
            "Within a tested random-wall family, a single-contrast model remains useful at other contrasts after "
            "external ε scaling. The channel-averaged extrapolation error decreases from 0.129 to 0.085, and the "
            "result matches direct training on D/ε. The same operation provides a practical way to reuse public "
            "single-contrast pairs and to reserve new paired simulations for prefactor recalibration."
        )
        add_body(
            doc,
            "The heat-transfer analysis shows why field accuracy and Nu accuracy should be evaluated together. "
            "A model with a 0.09% median temperature error produces a 2.14% mean both-wall Nu error. "
            "The 4×4 matrix further shows that matched wall-gradient training produces low error on its own "
            "estimator, while evaluation on other stencils reveals the estimator dependence."
        )
        add_body(
            doc,
            "Future work will extend the factorization to three-dimensional wall-resolved convection, compare "
            "the wall-flux loss with H1 and Sobolev objectives, and test family-level prefactor calibration on "
            "a broader set of geometries and fluids."
        )

        add_heading(doc, "References", 1)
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
            p.paragraph_format.left_indent = Cm(0.55)
            p.paragraph_format.first_line_indent = Cm(-0.55)
            p.paragraph_format.space_after = Pt(1.5)
            run = p.add_run(f"[{i}]  ")
            set_run_font(run, "Times New Roman", 8.3, True)
            run = p.add_run(ref)
            set_run_font(run, "Times New Roman", 8.3)

        doc.add_page_break()
        add_heading(doc, "Data and Code Availability", 1)
        add_body(
            doc,
            "The public paired dataset is used under its original license. The curated paired subset, stored "
            "results, and reproduction scripts are provided with the manuscript; raw solver output is available "
            "on reasonable request.",
            indent=False,
        )
        add_heading(doc, "Generative AI Disclosure", 1)
        add_body(
            doc,
            "The authors used a generative AI assistant to support analysis scripting, numerical consistency "
            "checks, and language editing. The authors reviewed all technical content and take responsibility "
            "for the accuracy, interpretation, and conclusions of the paper.",
            indent=False,
        )
        add_heading(doc, "Conflict of Interest", 1)
        add_body(
            doc,
            "The authors declare no conflict of interest affecting this work.",
            indent=False,
        )

        doc.save(OUT)


def write_numeric_check() -> None:
    text = """# Wall-Nu metric reconciliation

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
"""
    AUDIT.write_text(text, encoding="utf-8")


def audit_english_doc(doc: Document) -> dict:
    text = "\n".join(p.text for p in doc.paragraphs)
    abstract_start = text.index("Surrogate models for non-Boussinesq")
    abstract_end = text.index("Keywords:")
    abstract = text[abstract_start:abstract_end].strip()
    words = abstract.split()
    banned = [
        "Author Given Name",
        "Department, Institution",
        "zenodo.XXXXXXX",
        "sheep-cloud12138",
        "The practical reading is simple",
        "This is the intended warning",
    ]
    return {
        "abstract_words": len(words),
        "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables),
        "inline_shapes": len(doc.inline_shapes),
        "banned_found": [item for item in banned if item in text],
    }


def main() -> None:
    build_manuscript()
    write_numeric_check()
    doc = Document(OUT)
    audit = audit_english_doc(doc)
    (PAPER / "manuscript_revision_v4_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(OUT)


if __name__ == "__main__":
    main()
