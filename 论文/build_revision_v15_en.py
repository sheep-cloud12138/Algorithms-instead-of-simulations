from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pymupdf
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Cm, Inches, Pt

from build_revision_v3 import add_equation
from build_revision_v4_en import (
    FIGS,
    PAPER,
    add_body,
    add_figure_en,
    add_heading,
    add_page_number,
    add_table_en,
    configure_english_document,
    set_cell_bottom_border,
    set_cell_margins,
    set_run_font,
    set_three_line_borders,
)


OUT = PAPER / "manuscript_revision_v15_en.docx"


def make_latex_equation(path: Path, expression: str) -> Path:
    """Render a display equation with the paper's Times-compatible LaTeX math font."""
    tex_path = path.with_suffix(".tex")
    pdf_path = path.with_suffix(".pdf")
    expression = expression.strip()
    tex_path.write_text(
        "\n".join(
            [
                r"\documentclass[border=1pt]{standalone}",
                r"\usepackage{amsmath,amssymb}",
                r"\usepackage{bm}",
                r"\usepackage{newtxmath}",
                r"\begin{document}",
                r"$\displaystyle",
                expression,
                r"$",
                r"\end{document}",
            ]
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
        cwd=path.parent,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stdout + "\n" + result.stderr)
    pdf = pymupdf.open(pdf_path)
    page = pdf[0]
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(300 / 72, 300 / 72), alpha=False)
    pixmap.save(str(path))
    pdf.close()
    return path


def add_title(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(20)
    p.paragraph_format.space_after = Pt(7)
    run = p.add_run(
        "Reusing Single-Contrast Paired Data for Non-Boussinesq Natural-Convection Surrogates: "
        "Leading-Order Temperature-Contrast Factorization and Family-Level Transfer Limits"
    )
    set_run_font(run, "Times New Roman", 17, True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("Double-blind review manuscript")
    set_run_font(run, "Times New Roman", 9.5, False)
    run.italic = True

    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(5)
    run = p.add_run("Abstract")
    set_run_font(run, "Times New Roman", 12, True)

    abstract = (
        "Surrogate models for non-Boussinesq natural convection often rely on paired "
        "Boussinesq-compressible simulations at one temperature contrast. Reusing that data is difficult "
        "because changing ε leaves X unchanged while the correction Y − X changes. We test whether an "
        "expansion about X gives D = εP(X) + O(ε²), so that one contrast defines a reusable leading-order "
        "spatial correction. Using 627 paired solutions and family-level resampling, we find that velocity "
        "and pressure exponents are close to one. On a held-out extrapolation split, external contrast "
        "scaling lowers the channel-averaged relative L2 error from 0.129 to 0.085. Field accuracy does not "
        "imply wall-Nu accuracy: field-loss reuse improves the field, but its Nu effect depends on the "
        "contrast interval and stencil (about 30% below returning X at four points and roughly twice at ten) and is absent at "
        "ε = 0.2–0.6. A six-point wall-flux loss reaches 1.9% at high contrast, but the stencil remains "
        "consequential and must be reported. Cross-family tests indicate that transfer is supported by the "
        "source family, not by ε alone. The rule is therefore useful for velocity, pressure, and temperature "
        "fields within the tested random-wall family; wall heat flux should be evaluated separately, with "
        "its stencil reported."
    )
    p = doc.add_paragraph(abstract)
    p.paragraph_format.space_after = Pt(8)

    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("Keywords: ")
    set_run_font(run, "Times New Roman", 9.5, True)
    run = p.add_run(
        "natural convection; Boussinesq approximation; low-Mach flow; surrogate modeling; "
        "data reuse; boundary-condition transfer"
    )
    set_run_font(run, "Times New Roman", 9.5)


def add_nomenclature(doc: Document) -> None:
    add_heading(doc, "Nomenclature", 1)
    rows = [
        ("A", "prefactor in R = Aε[1 + O(ε)]", "ε", "relative temperature contrast"),
        ("D", "correction Y − X", "θ", "normalized temperature"),
        ("E, e", "total and internal energy", "σ", "viscous stress tensor"),
        ("Fr", "Froude number", "ρ", "density"),
        ("Ma", "Mach number", "ΔT", "wall-to-wall temperature contrast"),
        ("Nu", "wall Nusselt number", "", ""),
        ("p", "pressure", "", ""),
        ("P, Q", "first- and second-order correction fields", "", ""),
        ("P_work", "pressure-work tensor", "", ""),
        ("Pr", "Prandtl number", "γ", "ratio of specific heats"),
        ("Ra", "Rayleigh number", "", ""),
        ("R", "relative correction norm", "κ", "quadratic curvature coefficient"),
        ("Re", "Reynolds number, Re = (Ra/Pr)^1/2", "", ""),
        ("S₁, S₂", "first- and second-order expansion sources", "", ""),
        ("T", "temperature", "", ""),
        ("u", "velocity vector", "", ""),
        ("g", "gravitational acceleration", "", ""),
        ("X, Y", "Boussinesq and low-Mach compressible solutions", "", ""),
        ("L", "linearized low-Mach operator", "", ""),
        ("m_wall", "wall Fourier-mode tuple (m_L,m_R,m_T,m_B)", "", ""),
    ]
    headers = ["Roman", "Definition", "Greek", "Definition"]
    widths = [0.75, 2.45, 0.65, 2.55]
    table = doc.add_table(rows=1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_three_line_borders(table)
    for i, (cell, value) in enumerate(zip(table.rows[0].cells, headers)):
        cell.width = Inches(widths[i])
        set_cell_margins(cell, top=55, bottom=55, start=60, end=60)
        set_cell_bottom_border(cell)
        p = cell.paragraphs[0]
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(value)
        set_run_font(run, "Times New Roman", 8.5, True)
    for values in rows:
        row = table.add_row()
        for c_idx, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Inches(widths[c_idx])
            set_cell_margins(cell, top=42, bottom=42, start=60, end=60)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(value)
            set_run_font(run, "Times New Roman", 8.2, False)
            if c_idx in (0, 2):
                run.italic = True


def add_intro(doc: Document) -> None:
    add_heading(doc, "1. Introduction", 1)
    add_body(
        doc,
        "Can a paired dataset generated at one temperature contrast support surrogate predictions at "
        "other contrasts? This question is central to non-Boussinesq natural convection, where each "
        "high-fidelity sample combines a Boussinesq solution with a low-Mach compressible solution. "
        "Boussinesq theory is the natural low-contrast limit [1,2], and strong-contrast studies have "
        "quantified departures in compressible and non-Oberbeck-Boussinesq convection [3-5]. Surrogate "
        "models can reduce repeated simulation cost [6-10], but a conventional residual surrogate still "
        "requires paired data at every target contrast. Menglik et al. released 4,000 paired "
        "two-dimensional solutions at one fixed contrast [11]. A network trained on this set learns one "
        "correction field. Because X does not contain ε = ΔT/T0, changing ε leaves X unchanged while the "
        "correction changes. Producing a matched dataset at each target contrast would duplicate a large "
        "published solve campaign. This paper asks whether the single-contrast source can instead be reused."
    )
    add_body(
        doc,
        "The correction is not small in the strong-contrast stress test. For a 300 K reference temperature, ε = 0.1–0.3 "
        "corresponds to a 30–90 K temperature contrast, whereas ε > 1.3 represents a strongly "
        "non-Boussinesq limit. On the ε > 1.3 split, returning X gives a u_x relative error of 0.302. "
        "Even the lowest contrast bin, ε = 0.2–0.6, retains a 0.052 channel-averaged field error. "
        "Field-level predictions matter when the downstream task uses the temperature or velocity field "
        "itself, such as thermal stratification, local temperature, or flow structure."
    )
    add_body(
        doc,
        "This paper derives and tests a leading-order factorization that separates the temperature "
        "dependence from the flow dependence. Expanding the low-Mach equations about X gives a linear "
        "correction operator determined by X and the boundary conditions. The correction takes the form "
        "εP(X), with ε setting the amplitude and X setting the spatial shape. We then ask whether this "
        "structure allows paired data from one contrast to inform another in the tested setting."
    )

    add_heading(doc, "1.1. Related work", 2)
    add_body(
        doc,
        "Residual correction operators improve neural-operator predictions by solving or learning a "
        "correction around an inexpensive state [12,13]. Transfer operator learning has been developed "
        "for condition shift [14], and multi-fidelity models combine inexpensive and expensive samples "
        "through learned cross-fidelity mappings [15]. Dimension-aware operator learning imposes scale "
        "equivariance [16], while physics- and observation-informed extrapolation constrains predictions "
        "outside the training range [17]. These approaches are effective when source and target responses "
        "are paired or jointly observed. The distinction here is the external ε factor: "
        "the temperature dependence is imposed by the asymptotic structure, while the network learns only "
        "the flow-dependent spatial shape. This allows a network trained on one contrast to produce "
        "corrections at other contrasts without changing the backbone. We evaluate that claim against a plain residual model, "
        "external scaling, an ε-aware network, and a network that sees only X."
    )

    add_body(doc, "The paper makes three contributions.", indent=False)
    add_bullet_v5(
        doc,
        "It derives the leading-order factorization from the low-Mach equations and tests it on 627 paired solutions.",
    )
    add_bullet_v5(
        doc,
        "It quantifies the field and wall-flux errors of single-contrast reuse within a tested wall family.",
    )
    add_bullet_v5(
        doc,
        "It tests transfer across source and target boundary-condition families and reports "
        "three-dimensional exponent and ROM consistency checks.",
    )
    add_body(
        doc,
        "The central result is a family-level reuse rule supported by the present experiments. Field accuracy "
        "and wall heat flux are evaluated separately because the same bulk error can conceal a different "
        "boundary-layer error."
    )


def add_bullet_v5(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.left_indent = Cm(0.75)
    p.paragraph_format.first_line_indent = Cm(-0.28)
    p.paragraph_format.space_after = Pt(3)
    p.add_run(text)


def keep_last_table_together(doc: Document) -> None:
    table = doc.tables[-1]
    caption = table._tbl.getprevious()
    if caption is not None:
        caption_p_pr = caption.get_or_add_pPr()
        caption_p_pr.append(OxmlElement("w:keepNext"))
    for row in table.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True


def add_theory(doc: Document, eq: dict[str, Path]) -> None:
    add_heading(doc, "2. Theory", 1)
    add_heading(doc, "2.1. The two equation systems", 2)
    add_body(
        doc,
        "The high-fidelity member Y solves the retained low-Mach equations for velocity u, temperature T, "
        "density ρ, and pressure p. The low-fidelity member X solves the Oberbeck-Boussinesq equations on "
        "the same grid. Both use Taylor-Hood-type mixed elements, damped Newton iteration, and MUMPS. "
        "Velocities are no-slip on all walls. The side walls are isothermal; the top and bottom walls are "
        "isothermal when the corresponding Fourier dial is nonzero and adiabatic otherwise."
    )
    add_equation(doc, eq["lowmach"], 1)
    add_body(
        doc,
        "Here E is total energy, e is internal energy, σ is the viscous stress tensor, and P_work is the "
        "pressure-work tensor. The Boussinesq member is"
    )
    add_equation(doc, eq["boussinesq"], 2)
    add_body(
        doc,
        "The wall family is defined by four Fourier dials m_wall = (m_L,m_R,m_T,m_B), which set the wall "
        "temperature harmonics. The 600 core samples contain 134 distinct dial tuples. The classical "
        "one-mode cavity is one member of this family."
    )
    add_body(
        doc,
        "In the selected nondimensionalization, Fr² = ΔT/T0 = ε, so Fr is not an independent axis. The "
        "Mach number enters the retained system at O(Ma²); a 24-fold change in Ma leaves the measured "
        "correction at solver precision. The contrast ε is therefore the free parameter that changes the "
        "distance between X and Y."
    )

    add_heading(doc, "2.2. Leading-order factorization", 2)
    add_body(
        doc,
        "Write T = T0(1 + εθ) and use the ideal-gas relation ρ = 1/T. The constant buoyancy term is "
        "balanced by hydrostatic pressure, the next term is the Boussinesq system, and the following "
        "term is the density-modulation correction. Write u = u₀ + εu₁ + …, where u₀ and θ₀ are the "
        "Boussinesq velocity and normalized temperature. The O(ε) mass balance is nonhomogeneous."
    )
    add_equation(doc, eq["mass1"], 3)
    add_body(
        doc,
        "The operator implied by the retained low-Mach system at X, including this mass constraint, is "
        "denoted L. To leading order, it depends on X and the boundary conditions but not on ε. If S₁ and S₂ denote the "
        "first- and second-order sources, the correction is"
    )
    add_equation(doc, eq["factorization"], 4)
    add_body(
        doc,
        "At leading order, equation (4) implies that the correction vanishes as ε approaches zero, its "
        "shape is stable with contrast, and ε supplies the leading amplitude. In the calibration data, "
        "the first-order term carries 86% of the correction energy, the second-order term contributes 13%, "
        "and the first two terms together carry 99.0%. "
        "The cosine similarity of the mass balance is 0.994 below ε = 0.6 and decreases to 0.901 at the "
        "largest contrast."
    )
    add_body(
        doc,
        "The expansion is used for ε < 2, where the cold wall remains positive. At ε = 1.9 the cold wall "
        "is 5% of the reference temperature, so the density expansion is close to its quantitative limit."
    )

    add_heading(doc, "2.3. Empirical scaling and family uncertainty", 2)
    add_body(
        doc,
        "The relative correction is R = ||Y − X|| / ||Y||. The nominal power-law fit over the full "
        "calibration set is summarized in Table 1. The 600 core samples contain 134 wall-mode families; "
        "family-level resampling therefore gives a more conservative uncertainty estimate. The 27 "
        "low-contrast anchors constrain the small-ε end but do not belong to those 134 families."
    )
    add_equation(doc, eq["law"], 5)
    add_table_en(
        doc,
        ["Channel", "Prefactor A", "m, 627 points", "R², 627 points", "m, 600-point core", "Core-family 95% interval"],
        [
            ["u_x", "0.147", "1.023 ± 0.018", "0.84", "1.082", "1.030–1.136"],
            ["u_y", "0.193", "0.995 ± 0.019", "0.82", "1.001", "0.939–1.058"],
            ["p, fixed gauge", "0.148", "1.009 ± 0.015", "0.87", "1.121", "1.075–1.166"],
        ],
        [1.25, 0.85, 1.15, 0.85, 1.05, 1.45],
        1,
        "Nominal fits, 600-point core estimates, and family-level uncertainty",
        "The 627-point columns include the 27 low-contrast anchors. The 600-point estimate and the "
        "family interval use the 134-family core only, so the point estimate lies inside the resampled "
        "interval. Pressure exponents use the fixed gauge defined in Section 4.1.",
    )
    keep_last_table_together(doc)
    add_body(
        doc,
        "The 600-point estimates are close to one. The u_x and p intervals exclude one, which is "
        "consistent with the positive quadratic term. We therefore use R = Aε[1+O(ε)] rather than "
        "an exact power law. Core quadratic fits return κ = 0.70 for u_x. For u_y and p, κ = 0.83 "
        "and 0.73, respectively; the family-level magnitude intervals remain wide."
    )
    add_body(
        doc,
        "Temperature has a weaker free power-law fit, R² = 0.22. Its fitted slope varies from 1.02 to "
        "1.67 across configuration subsets. A partial collapse is obtained after scaling by the "
        "Boussinesq peak speed, but the amplitude remains flow-dependent. Temperature therefore does not "
        "share a common exponent, although the reusable correction is accurate for θ in the transfer tests."
    )


def add_methods(doc: Document, eq: dict[str, Path]) -> None:
    add_heading(doc, "3. Surrogate design and evaluation", 1)
    add_heading(doc, "3.1. Data, boundary families, and splits", 2)
    add_body(
        doc,
        "The calibration set contains 600 random-boundary pairs over 134 wall-mode families. Ra ranges "
        "from 10² to 10⁶ and ε from 0.2 to 1.9. Within these pairs, 382 samples with ε ≤ 1.3 form the "
        "local source set and 218 with ε > 1.3 form the contrast-extrapolation target set. Twenty-seven "
        "low-contrast checks add the ε→0 anchors used in the 627-point fit. A fixed-flow scan contains "
        "20 configurations and five contrasts; X is identical within each configuration."
    )
    add_body(
        doc,
        "The public source provides 4,000 training pairs at ε₀ = 1.2, 200 in-distribution test pairs, "
        "200 out-of-distribution pairs with more complex wall dials, and 5,000 + 200 classical-cavity "
        "pairs. Transfer from the public source is evaluated on the 218 local pairs with ε > 1.3; a "
        "stratified interpolation set contains 200 pairs. A second geometry, Pr = 4.38 data, and 33 "
        "three-dimensional exponent pairs provide consistency checks."
    )

    add_heading(doc, "3.2. Residual surrogates and comparison models", 2)
    add_body(
        doc,
        "All surrogates use a residual form with a width-32 U-Net. A Fourier neural operator provides a "
        "backbone check. Training uses Adam, cosine annealing, and 150 epochs for transfer experiments; "
        "the architecture ablation uses 200 epochs and three seeds. Inputs and targets are scaled by "
        "source-data channel standard deviations."
    )
    add_equation(doc, eq["surrogates"], 6)
    add_body(
        doc,
        "The plain model learns D = Y−X. The externally rescaled model applies the known factor ε/ε₀ "
        "outside a plain model trained at ε₀. The ε-aware factorized model learns P = D/ε and receives "
        "ε as an input. The transferable prior learns P(X) without an ε input and multiplies the "
        "predicted shape by ε at run time. This last form can be applied to another contrast after "
        "training on one contrast."
    )
    add_body(
        doc,
        "The three-dimensional comparison uses a POD reduced-order model with up to four modes, ridge "
        "regression, and leave-one-contrast-out training."
    )

    add_heading(doc, "3.3. Wall heat-flux diagnostic", 2)
    add_body(
        doc,
        "The wall Nusselt profile is q = −∂θ/∂n. The integrated wall value is its mean along the wall. "
        "For wall-sensitive training, the field loss is augmented by a relative L1 flux penalty."
    )
    add_equation(doc, eq["fluxloss"], 7)
    add_body(
        doc,
        "We use λ = 1 and a six-point one-sided stencil in training. The same checkpoints are evaluated "
        "with four, six, eight, and ten points. Six-point training/evaluation is a matched diagnostic; "
        "the complete matrix separates estimator dependence from field-model improvement. The "
        "field-loss prior uses the field loss only. The wall-flux prior adds the flux penalty and is "
        "trained on the same public 4,000 pairs at ε₀ = 1.2, with the same U-Net, initialization, and "
        "150-epoch budget for seeds 0–2."
    )
    add_body(
        doc,
        "Field error is the relative L2 error against Y. Wall-Nu errors in the supporting heat-transfer "
        "analysis use a global-normalized mean: the absolute difference in wall-integrated Nu is divided "
        "by the mean target wall Nu, and the two walls are averaged. This metric is held fixed across all "
        "rows of the wall-flux matrix."
    )


def add_results(doc: Document, eq: dict[str, Path]) -> None:
    add_heading(doc, "4. Results", 1)
    add_heading(doc, "4.1. The leading-order dependence is robust while the prefactor is flow-specific", 2)
    add_body(
        doc,
        "Velocity and pressure show nominal exponents near one. In an aspect-ratio-two cavity, both "
        "velocity prefactors become 0.175. The temperature and pressure prefactors become 0.008 and "
        "0.222, respectively. Across the paired Prandtl-number comparison, the exponent changes remain "
        "below 1.5%. The pressure prefactor changes by 6.1%. These results show that ε controls the "
        "leading amplitude while X controls the spatial shape and the family-dependent prefactor."
    )
    add_body(
        doc,
        "The pressure fields require a common gauge. After mean subtraction, removal of the linear "
        "gravity-aligned component, and sign alignment, the median magnitude ratio is 0.960 and the "
        "median cosine similarity is 0.991. Pressure then follows the same leading-order contrast "
        "scaling as the velocity channels."
    )

    add_heading(doc, "4.2. Single-contrast reuse within a wall family", 2)
    add_body(
        doc,
        "Table 2 compares residual parameterizations on the extrapolation split. The plain residual "
        "reduces the channel-averaged error from 0.266 to 0.129. Applying ε/ε₀ outside the plain "
        "correction and training directly on D/ε both give 0.085. They are algebraically identical at "
        "the single training contrast, so the last row reports both implementations together and "
        "identifies external scaling as the reusable ingredient."
    )
    add_table_en(
        doc,
        ["Model", "u_x", "u_y", "θ", "p", "Channel average"],
        [
            ["Return X", "0.302", "0.373", "0.056", "0.332", "0.266"],
            ["Plain residual", "0.142", "0.172", "0.023", "0.181", "0.129"],
            ["External ε/ε₀ scaling ≡ target D/ε", "0.091", "0.108", "0.012", "0.129", "0.085"],
        ],
        [2.1, 0.7, 0.7, 0.7, 0.7, 1.1],
        2,
        "Relative L2 error on the 218-sample contrast-extrapolation target set",
        "Values are means over three seeds. The source is the public 4,000-pair set at ε₀ = 1.2. "
        "The last row combines two algebraically equivalent parameterizations.",
    )
    keep_last_table_together(doc)
    add_body(
        doc,
        "These values concern the field norm. Section 4.4 evaluates wall heat flux on the same contrast "
        "bins; the Nu ordering relative to returning X depends on the wall-gradient stencil."
    )
    add_body(
        doc,
        "The fixed-flow scan separates information limits from model capacity. Because X is identical "
        "for five contrasts, a contrast-independent map must return one field. At ε = 1.9, the plain single-contrast "
        "model gives a u_x error of 0.243, while the unweighted contrast-averaged field gives 0.209. "
        "The missing information is the scalar contrast."
    )
    add_body(
        doc,
        "For the 600 random-boundary pairs of Fig. 2a, the field-error ratio of the field-loss prior to "
        "returning X is 0.27, 0.18, 0.13, 0.18, and "
        "0.36 across the five contrast bins, with a minimum near ε₀ = 1.2. For R = Aε(1 + κε), scaling "
        "from ε₀ gives an amplitude error κ|ε−ε₀|/(1 + κε). With κ ≈ 0.7, this is about 44% at ε = 0.4 "
        "and 21% at ε = 1.9. Curvature alone predicts a larger error at the low end, whereas the observed "
        "field-error ratio is larger at the high end; a fixed κ cannot explain both ends. The high-contrast "
        "residual also contains shape error, and the ε₀ bin retains a 0.13 field-error ratio."
    )
    add_heading(doc, "4.3. The price of reuse and transfer across boundary-condition families", 2)
    add_body(
        doc,
        "Table 3 reports comparisons beyond the plain baseline. On the local data, the "
        "ε-aware factorized model is more accurate in extrapolation than the transferable prior. Removing "
        "ε from the input raises the channel-averaged error from 0.082 to 0.108; "
        "u_x rises by 29% and p by 49%. Removing the ε input, as the reuse rule requires, raises the "
        "channel-averaged error by 32% when both models are trained on the same multi-contrast local data."
    )
    add_body(
        doc,
        "The broader-family experiment supports the same interpretation. A prior trained on the "
        "4,000-pair random-wall release reaches 0.09% median field error on the classical-cavity "
        "subfamily, whereas the narrow classical-cavity source does not cover the broader random-wall "
        "family. That field coverage does not imply heat-flux coverage: the same prior has a 2.14% Nu "
        "error on the classical-cavity samples. These tests indicate a family-level transfer boundary."
    )
    add_body(
        doc,
        "Fig. 1 places the same-family and cross-family results together. The top panels compare the "
        "same-family models; the bottom panels show the classical-cavity family. The local-data entries "
        "are a prior trained on 382 local samples, included to show the effect of source-data volume."
    )
    add_table_en(
        doc,
        ["Protocol", "Model", "u_x", "u_y", "θ", "p"],
        [
            ["Local data, extrap.", "ε-aware factorized", "0.094", "0.106", "0.014", "0.113"],
            ["Local data, extrap.", "Transferable prior", "0.121", "0.128", "0.016", "0.168"],
            ["Classical → random, extrap.", "Plain", "0.325", "0.401", "0.054", "0.317"],
            ["Classical → random, extrap.", "Transferable prior", "0.408", "0.490", "0.072", "0.322"],
            ["Classical → random, interp.", "Plain", "0.294", "0.396", "0.056", "0.325"],
            ["Classical → random, interp.", "Transferable prior", "0.307", "0.364", "0.053", "0.249"],
        ],
        [2.05, 1.65, 0.75, 0.75, 0.7, 0.75],
        3,
        "Reuse cost and cross-family transfer",
        "The upper two rows use the 382-sample local source and a 200-epoch, three-seed protocol. "
        "Classical-to-random rows use the 5,000-pair classical-cavity source and the 200-sample "
        "random-wall transfer split; entries are relative L2 errors.",
    )
    keep_last_table_together(doc)
    add_body(
        doc,
        "Writing D/ε = P + εQ makes the reuse penalty explicit. The leading-order shape P can be transferred, "
        "whereas Q and the learned flow-specific prefactor remain contrast- and flow-dependent."
    )
    add_figure_en(
        doc,
        FIGS / "fig6_transfer.png",
        1,
        "Relative L2 error for same-family and cross-family transfer. Legend: plain residual; plain "
        "correction multiplied by ε/ε₀; the transferable prior D = εP(X); and the transferable prior trained "
        "on local data. The upper panels use the public random-wall family and the lower "
        "panels use the classical-cavity family.",
        5.85,
    )

    add_heading(doc, "4.4. Field gains do not carry over to wall heat flux", 2)
    add_body(
        doc,
        "Fig. 2 averages all three public-data seeds on the 600 random-boundary pairs; the bands span "
        "the seed minimum and maximum. In the moderate-contrast bin ε = 0.2–0.6, about 60–180 K for "
        "a 300 K reference temperature, returning X has a 0.052 channel-averaged field error, while the field-loss "
        "prior has 0.014, a factor of 3.7. Nu is not improved: returning X gives 0.71%, external scaling "
        "0.90% (0.64–1.05%), and the field-loss prior 0.93% (0.66–1.09%). The wall-flux prior gives "
        "0.50% (0.42–0.57%). The field gain therefore does not imply a heat-flux gain. As a conservative "
        "threshold, differences below about 0.5 percentage points are not interpreted because the single-"
        "configuration grid sensitivity is 0.4–0.6 percentage points."
    )
    add_body(
        doc,
        "For ε > 1.3, external scaling and the field-loss prior give Nu errors of 3.40% and 3.55%, with "
        "seed ranges 2.49–4.05% and 2.72–4.12%; returning X gives 4.12%. Table 5 shows that the field-loss "
        "result changes with the stencil. At four points both external scaling and the field-loss prior "
        "are below Return X for every seed, corresponding to about a 30% improvement. At six points their "
        "means are 14–17% lower, and every seed is at or below Return X. At eight points the means are "
        "slightly above Return X but the seed ranges overlap, so no ordering is claimed. At ten points "
        "every seed is higher, roughly by a factor of two. The wall-flux prior gives 2.25%, 1.93%, and "
        "2.94% at four, six, and eight points, about 48%, 53%, and 28% below Return X, with every seed "
        "lower; at ten points it rises to 5.32%, with every seed above 4.17%. "
        "This pattern is consistent with higher-order one-sided stencils amplifying small near-wall "
        "errors that the field norm does not resolve."
    )
    add_body(
        doc,
        "The random-wall Return X Nu error near ε = 1.2 is about 3.0%, above the 0.65% classical-cavity "
        "result; this may reflect the additional top and bottom wall dials in the random-wall family. "
        "The wall-flux prior is 1.28% in that bin, compared with 0.11% on the classical cavity. "
        "Table 4 reports the 200 classical-cavity samples. The field-loss prior "
        "lowers the median temperature error from 8.4% to 0.09%. Its global-normalized six-point "
        "both-wall Nu error is 2.14%, compared with 0.65% for returning X. The hot-wall integral error "
        "is 0.67%, while the median local-profile L1 change is 4.22%."
    )
    add_figure_en(
        doc,
        FIGS / "fig_error_by_epsilon.png",
        2,
        "Three-seed contrast-bin errors on 600 random-boundary pairs. "
        "(a) Channel-averaged field error relative to Return X. (b) Global-normalized six-point both-wall Nu error. "
        "Bands span the seed minimum and maximum. All bins away from ε₀ = 1.2 are contrast "
        "extrapolation; ε > 1.3 is the held-out split.",
        6.25,
    )
    add_table_en(
        doc,
        ["Model", "Median temperature error", "Both-wall Nu error"],
        [
            ["Return X", "8.4%", "0.65%"],
            ["Field-loss prior", "0.09%", "2.14%"],
            ["Wall-flux prior", "0.10%", "0.11%"],
        ],
        [2.3, 1.9, 1.7],
        4,
        "Field error and heat-transfer error on 200 held-out classical-cavity samples",
        "Field errors are median over three seeds. Nu errors use the global-normalized mean over both "
        "walls and the six-point stencil; the wall-flux Nu entry is from the two-seed matched run in Table 6.",
    )
    add_table_en(
        doc,
        ["Model", "4-point", "6-point", "8-point", "10-point"],
        [
            ["Return X", "4.32", "4.12", "4.10", "4.17"],
            ["External ε/ε₀ scaling", "2.94 (2.62–3.29)", "3.40 (2.49–4.05)", "4.79 (3.53–5.82)", "8.32 (6.35–10.74)"],
            ["Field-loss prior", "3.13 (2.85–3.56)", "3.55 (2.72–4.12)", "4.73 (3.61–5.37)", "7.78 (6.41–8.95)"],
            ["Wall-flux prior", "2.25 (2.17–2.38)", "1.93 (1.72–2.15)", "2.94 (2.57–3.25)", "5.32 (4.88–6.06)"],
        ],
        [1.55, 1.2, 1.2, 1.2, 1.2],
        5,
        "Random-wall stencil sensitivity at ε > 1.3",
        "Values are mean (seed min–max) both-wall Nu errors in percent over three seeds and 218 samples. "
        "At eight points the ranges overlap Return X, so no ordering is claimed. At ten points the "
        "field-loss modes are worse and the wall-flux gain reverses.",
    )
    keep_last_table_together(doc)
    add_body(
        doc,
        "Fig. 3 shows the per-sample relation between the two errors. Wall-sensitive training changes "
        "the boundary estimate, but "
        "the complete stencil matrix in Table 6 shows that the lowest error is obtained on the stencil "
        "used for training. The matrix is the evidence used here; a matched six-point result is not "
        "interpreted as independent physical validation."
    )
    add_table_en(
        doc,
        ["Training target", "4-point", "6-point", "8-point", "10-point"],
        [
            ["Return X", "0.78", "0.65", "0.65", "0.74"],
            ["Field-loss prior", "1.45", "2.14", "2.88", "3.93"],
            ["4-point wall loss", "0.13", "1.26", "2.37", "3.00"],
            ["6-point wall loss", "0.44", "0.11", "0.58", "1.60"],
            ["8-point wall loss", "0.84", "0.70", "0.12", "1.57"],
            ["10-point wall loss", "0.67", "0.77", "0.62", "0.11"],
            ["Mean of four targets", "0.95", "0.69", "0.27", "1.77"],
        ],
        [1.75, 0.95, 0.95, 0.95, 0.95],
        6,
        "Global-normalized both-wall Nu error for the complete training and evaluation stencil matrix",
        "Values are percentages on 200 held-out classical-cavity samples. Each wall-flux target uses "
        "two seeds. 'Mean of four targets' denotes a model trained on the arithmetic mean of the four "
        "stencil targets. Bold values denote the matched diagonal.",
        highlight_diagonal=True,
    )
    keep_last_table_together(doc)
    add_figure_en(
        doc,
        FIGS / "fig_field_vs_nu.png",
        3,
        "Per-sample temperature-field error and both-wall Nu error. The shaded region marks field error "
        "below 1% and Nu error above 2%.",
        3.2,
    )

    add_heading(doc, "4.5. Three-dimensional and cost checks", 2)
    add_body(
        doc,
        "The three-dimensional exponent check contains 33 paired samples at three Rayleigh numbers. The "
        "10⁴ set has 15 samples from three flows and five contrasts. The 3×10⁴ and 10⁵ sets have nine "
        "samples each from three flows and three contrasts, ε = 0.4, 1.2, and 1.9. The fitted exponents "
        "remain close to the two-dimensional values. The 10⁴ values are averages of three per-flow fits. The two nine-sample "
        "sets use a common exponent with a separate intercept for each flow, so prefactor differences do "
        "not enter the slope. Table 7 lists the three sets."
    )
    add_table_en(
        doc,
        ["Rayleigh number", "u_x", "u_y", "p"],
        [
            ["10⁴", "1.09", "1.05", "1.14"],
            ["3×10⁴", "1.03", "1.04", "1.09"],
            ["10⁵", "1.01", "1.01", "1.09"],
        ],
        [1.4, 1.0, 1.0, 1.0],
        7,
        "Three-dimensional exponent check",
        "Values are fitted leading-order exponents. The 10⁴ entries average three per-flow fits. The "
        "3×10⁴ and 10⁵ entries use flow-specific intercepts and a common slope. Sample counts are 15, "
        "9, and 9.",
    )
    keep_last_table_together(doc)
    add_body(
        doc,
        "The leave-one-contrast ROM on the 15-sample 10⁴ set reduces the u_x error from 0.193 to 0.081, "
        "u_y from 0.188 to 0.150, θ from 0.0362 to 0.0270, and p from 0.1617 to 0.0980. The "
        "sample-level standard deviations of the ROM errors are 0.061, 0.100, 0.019, and 0.077, showing "
        "that the gains vary by flow. These checks support the field-factorization direction and do not "
        "provide a three-dimensional wall-flux result."
    )
    add_body(
        doc,
        "On the 64² grid, the median paired solve over the 600-sample benchmark is 33.9 s, split into "
        "11.7 s for Boussinesq and 22.3 s for compressible. Replacing the compressible member with the "
        "surrogate reduces one paired evaluation to 11.7 s, a factor of 2.9. The 100-contrast scan has "
        "separate timings: its median Boussinesq, compressible, and paired solves are 16.0, 37.5, and "
        "55.8 s, and medians need not add. In that scan, one Boussinesq solve plus 100 surrogate "
        "evaluations takes 16.6 s, compared with about 3.77×10³ s for one Boussinesq solve plus 100 "
        "compressible solves, a factor of about 230 excluding data generation and training."
    )
    add_body(
        doc,
        "As an external solver check, the 256² Boussinesq solution at Ra = 10⁶ and Pr = 0.71 gives "
        "Nu = 8.793, compared with 8.825 from Le Quéré [18], a 0.36% difference. The 64² and 128² values "
        "are 8.563 and 8.759."
    )


def add_limitations_and_conclusions(doc: Document) -> None:
    add_heading(doc, "5. Limitations", 1)
    add_body(
        doc,
        "The main experiments are two-dimensional and steady. They are limited to ε < 2. The Mach "
        "number is approximately 10−3. The three-dimensional evidence uses one resolution and focuses "
        "on field prediction. Cross-family transfer is tested for two generator families. The fitted "
        "prefactor varies across the tested flow families, and its transfer across Rayleigh number has "
        "not been tested. Surrogate Nu evaluation starts at ε = 0.2; for a 300 K reference, contrasts "
        "below about 60 K are not covered."
    )
    add_body(
        doc,
        "The retained system uses constant viscosity and thermal conductivity. At ε = 1.9, the cold wall "
        "is 5% of T0, about 15 K for a 300 K reference, outside the transport-property range of air. "
        "The strong-contrast case is therefore an ideal-gas, constant-property numerical stress test, "
        "not a physical-air operating point."
    )
    add_body(
        doc,
        "The 627 calibration points come from 134 wall-mode families. The pressure exponent depends on "
        "the fixed gauge, and temperature has a flow-dependent amplitude that does not share the common exponent."
    )
    add_body(
        doc,
        "The 64² compressible target is not grid-converged. At the highest Rayleigh number, grid "
        "refinement changes the hot-wall correction by 0.4 to 0.6 percentage points. Wall-flux errors "
        "are tied to the stencil used in training and evaluation. The present study does not include an "
        "H1, Sobolev, or direct Nu-constrained baseline; the wall-flux result is therefore a diagnostic "
        "of estimator dependence rather than a template-independent heat-flux accuracy claim."
    )

    add_heading(doc, "6. Conclusions", 1)
    add_body(
        doc,
        "The Boussinesq-compressible correction follows a leading-order temperature-contrast "
        "factorization. The 627-pair calibration supports R = Aε[1 + O(ε)] within the tested family, "
        "with velocity and pressure exponents near one and fitted prefactors that differ across flows. "
        "This structure gives a compact representation for surrogate learning: ε supplies the amplitude "
        "and X supplies the spatial shape."
    )
    add_body(
        doc,
        "Within the tested random-wall family, external ε scaling lowers the channel-averaged field error "
        "from 0.129 to 0.085. That gain is field-specific: the Nu effect of field-loss reuse depends on "
        "the contrast interval and stencil, with about a 30% reduction at four points and roughly twice the Return X error at "
        "ten, and no resolved gain at ε = 0.2–0.6. A six-point wall-flux prior lowers the high-contrast "
        "Nu error to 1.9%, but the result reverses at ten points. Wall heat flux should therefore be "
        "evaluated separately and reported together with its stencil."
    )
    add_body(
        doc,
        "Cross-family tests indicate a family-level boundary. A narrow classical prior does not cover random walls, "
        "whereas on the 200 classical-cavity samples at ε = 1.2, a broad random-wall prior reaches 0.09% "
        "median temperature error and 2.14% Nu error, compared with 0.65% Nu error for Return X. This "
        "supports family-level field transfer with separate Nu reporting. Future work "
        "will add wall-resolved three-dimensional tests, gradient-aware objectives, broader family "
        "calibration, and a trainable-curvature P2 variant."
    )


def add_references_and_statements(doc: Document) -> None:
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
        "Jha P K. Residual-based error corrector operator to enhance accuracy and reliability of neural operator surrogates of nonlinear variational boundary-value problems. Computer Methods in Applied Mechanics and Engineering, 2023, 419: 116595.",
        "Cao L, O'Leary-Roseberry T, Jha P K, et al. Residual-based error correction for neural operator accelerated infinite-dimensional Bayesian inverse problems. Journal of Computational Physics, 2023, 486: 112104.",
        "Goswami S, Kontolati K, Shields M D, Karniadakis G E. Deep transfer operator learning for partial differential equations under conditional shift. Nature Machine Intelligence, 2022, 4(12): 1155-1164.",
        "Lyu Y, Zhao X, Gong Z, Kang X J, Yao W. Multi-fidelity prediction of fluid flow based on transfer learning using Fourier neural operator. Physics of Fluids, 2023, 35(7): 077118.",
        "Song Y, Wu Y, Wang Y, Yang X. DimINO: Dimension-informed neural operator learning. arXiv:2410.05894, 2024.",
        "Zhu M, Zhang H, Jiao A, Karniadakis G E, Lu L. Reliable extrapolation of deep neural operators informed by physics or sparse observations. Computer Methods in Applied Mechanics and Engineering, 2023, 412: 116064.",
        "Le Quéré P. Accurate solutions to the square thermally driven cavity at high Rayleigh number. Computers & Fluids, 1991, 20(1): 29-41.",
    ]
    for i, ref in enumerate(references, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.55)
        p.paragraph_format.first_line_indent = Cm(-0.55)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(f"[{i}]  ")
        set_run_font(run, "Times New Roman", 8.2, True)
        run = p.add_run(ref)
        set_run_font(run, "Times New Roman", 8.2)

    add_heading(doc, "Data and Code Availability", 1)
    doc.paragraphs[-1].paragraph_format.space_before = Pt(8)
    doc.paragraphs[-1].paragraph_format.space_after = Pt(2)
    add_body(
        doc,
        "The public paired dataset is used under its original license. The curated paired subset, "
        "stored results, and reproduction scripts are provided with the manuscript; raw solver output "
        "is available on request.",
        indent=False,
    )
    add_heading(doc, "Generative AI Disclosure", 1)
    doc.paragraphs[-1].paragraph_format.space_before = Pt(8)
    doc.paragraphs[-1].paragraph_format.space_after = Pt(2)
    add_body(
        doc,
        "The authors used a generative AI assistant to support analysis scripting, numerical consistency "
        "checks, and language editing. The authors reviewed all technical content and take responsibility "
        "for the accuracy, interpretation, and conclusions of the paper.",
        indent=False,
    )
    add_heading(doc, "Conflict of Interest", 1)
    doc.paragraphs[-1].paragraph_format.space_before = Pt(8)
    doc.paragraphs[-1].paragraph_format.space_after = Pt(2)
    add_body(
        doc,
        "The authors declare no conflict of interest affecting this work.",
        indent=False,
    )


def make_equations(tmpdir: Path) -> dict[str, Path]:
    eq = {}
    eq["lowmach"] = make_latex_equation(
        tmpdir / "lowmach.png",
        r"""
        \begin{gathered}
        \nabla\cdot(\rho\bm{u}) = 0,\\
        \nabla\cdot(\rho\bm{u}\otimes\bm{u})
        =-\nabla p+\mathrm{Re}^{-1}\nabla\cdot\bm{\sigma}
        -\varepsilon^{-1}\rho\bm{g},\\
        \nabla\cdot(\rho E\bm{u})
        =(\gamma/\mathrm{Re}\,\mathrm{Pr})\nabla^2 e
        +\nabla\cdot(\bm{P}_{\mathrm{work}}\bm{u})+O(\mathrm{Ma}^2),\\
        \rho e = \gamma\mathrm{Ma}^2p+1.
        \end{gathered}
        """,
    )
    eq["boussinesq"] = make_latex_equation(
        tmpdir / "boussinesq.png",
        r"""
        \begin{gathered}
        \nabla\cdot\bm{u} = 0,\\
        \bm{u}\cdot\nabla\bm{u}
        =-\nabla p+(\mathrm{Pr}/\mathrm{Ra})^{1/2}\nabla^2\bm{u}+\theta\bm{g},\\
        \bm{u}\cdot\nabla\theta
        =(\mathrm{Ra}\,\mathrm{Pr})^{-1/2}\nabla^2\theta.
        \end{gathered}
        """,
    )
    eq["mass1"] = make_latex_equation(
        tmpdir / "mass1.png",
        r"\nabla\cdot\bm{u}_1=\nabla\cdot(\theta_0\bm{u}_0).",
    )
    eq["factorization"] = make_latex_equation(
        tmpdir / "factorization.png",
        r"D=Y-X=-\varepsilon L^{-1}S_1[X]-\varepsilon^2L^{-1}S_2[X]+\cdots"
        r"=\varepsilon P(X)+\varepsilon^2Q(X)+\cdots.",
    )
    eq["law"] = make_latex_equation(
        tmpdir / "law.png",
        r"R=\lVert Y-X\rVert/\lVert Y\rVert=A\varepsilon[1+O(\varepsilon)].",
    )
    eq["surrogates"] = make_latex_equation(
        tmpdir / "surrogates.png",
        r"\hat{Y}_{\mathrm{plain}}=X+N(X),\qquad "
        r"\hat{Y}_{\mathrm{scale}}=X+(\varepsilon/\varepsilon_0)N(X),\qquad "
        r"\hat{Y}_{\mathrm{prior}}=X+\varepsilon N_P(X).",
    )
    eq["fluxloss"] = make_latex_equation(
        tmpdir / "fluxloss.png",
        r"\mathcal{L}=\mathcal{L}_{\mathrm{field}}"
        r"+\lambda\frac{\sum_{\mathrm{wall}}\lvert\hat{q}-q\rvert}"
        r"{\sum_{\mathrm{wall}}\lvert q\rvert},"
        r"\qquad q=-\frac{\partial\theta}{\partial n}.",
    )
    return eq


def main() -> None:
    doc = configure_english_document()
    with tempfile.TemporaryDirectory(prefix="revision_v15_eq_") as td:
        equations = make_equations(Path(td))
        add_title(doc)
        doc.add_page_break()
        add_nomenclature(doc)
        add_intro(doc)
        add_theory(doc, equations)
        add_methods(doc, equations)
        add_results(doc, equations)
        add_limitations_and_conclusions(doc)
        add_references_and_statements(doc)
        doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
