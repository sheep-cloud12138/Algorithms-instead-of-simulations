"""Structural and numerical audit for the v15 manuscript."""

from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "论文"
DOCX = PAPER / "manuscript_revision_v15_en.docx"


def rows(doc: Document, index: int) -> list[list[str]]:
    return [[cell.text.strip() for cell in row.cells] for row in doc.tables[index].rows]


def main() -> None:
    doc = Document(DOCX)
    text = "\n".join(p.text for p in doc.paragraphs)
    checks = []

    def check(item: str, expected, actual, source: str) -> None:
        checks.append(
            {
                "item": item,
                "expected": expected,
                "actual": actual,
                "source": source,
                "status": "PASS" if expected == actual else "FAIL",
            }
        )

    abstract = text[text.index("Surrogate models for non-Boussinesq") : text.index("Keywords:")]
    check("Abstract word count <= 250", True, len(abstract.split()) <= 250, "DOCX")
    check(
        "Abstract key results",
        True,
        all(
            token in abstract
            for token in ("0.129", "0.085", "depends on the contrast interval and stencil", "absent at ε = 0.2–0.6", "1.9%")
        ),
        "DOCX",
    )
    check("Family-level title", True, "Family-Level Transfer Limits" in text, "DOCX")
    check("Double-blind title note", True, "Double-blind review manuscript" in text, "DOCX")
    check("Abstract dataset referent", True, "one contrast defines a reusable leading-order" in abstract, "DOCX")

    # Tables: nomenclature then Tables 1-5.
    check(
        "Table 1 rows",
        [
            ["u_x", "0.147", "1.023 ± 0.018", "0.84", "1.082", "1.030–1.136"],
            ["u_y", "0.193", "0.995 ± 0.019", "0.82", "1.001", "0.939–1.058"],
            ["p, fixed gauge", "0.148", "1.009 ± 0.015", "0.87", "1.121", "1.075–1.166"],
        ],
        rows(doc, 1)[1:],
        "law_quad + cluster_boot",
    )
    check(
        "Table 1 bootstrap note",
        True,
        "600-point core" in text and "27 low-contrast anchors" in text,
        "DOCX",
    )
    check(
        "Table 2 rows",
        [
            ["Return X", "0.302", "0.373", "0.056", "0.332", "0.266"],
            ["Plain residual", "0.142", "0.172", "0.023", "0.181", "0.129"],
            ["External ε/ε₀ scaling ≡ target D/ε", "0.091", "0.108", "0.012", "0.129", "0.085"],
        ],
        rows(doc, 2)[1:],
        "seed_sweep + transfer_corrected",
    )
    check(
        "Table 3 rows",
        [
            ["Local data, extrap.", "ε-aware factorized", "0.094", "0.106", "0.014", "0.113"],
            ["Local data, extrap.", "Transferable prior", "0.121", "0.128", "0.016", "0.168"],
            ["Classical → random, extrap.", "Plain", "0.325", "0.401", "0.054", "0.317"],
            ["Classical → random, extrap.", "Transferable prior", "0.408", "0.490", "0.072", "0.322"],
            ["Classical → random, interp.", "Plain", "0.294", "0.396", "0.056", "0.325"],
            ["Classical → random, interp.", "Transferable prior", "0.307", "0.364", "0.053", "0.249"],
        ],
        rows(doc, 3)[1:],
        "manuscript_ijhmt ablation + transfer table",
    )
    check(
        "Table 4 values",
        [["Return X", "8.4%", "0.65%"], ["Field-loss prior", "0.09%", "2.14%"], ["Wall-flux prior", "0.10%", "0.11%"]],
        rows(doc, 4)[1:],
        "seed_sweep + rigor_audit + reconciliation",
    )
    expected_matrix = [
        ["Return X", "0.78", "0.65", "0.65", "0.74"],
        ["Field-loss prior", "1.45", "2.14", "2.88", "3.93"],
        ["4-point wall loss", "0.13", "1.26", "2.37", "3.00"],
        ["6-point wall loss", "0.44", "0.11", "0.58", "1.60"],
        ["8-point wall loss", "0.84", "0.70", "0.12", "1.57"],
        ["10-point wall loss", "0.67", "0.77", "0.62", "0.11"],
        ["Mean of four targets", "0.95", "0.69", "0.27", "1.77"],
    ]
    check(
        "Table 5 rows",
        [
            ["Return X", "4.32", "4.12", "4.10", "4.17"],
            ["External ε/ε₀ scaling", "2.94 (2.62–3.29)", "3.40 (2.49–4.05)", "4.79 (3.53–5.82)", "8.32 (6.35–10.74)"],
            ["Field-loss prior", "3.13 (2.85–3.56)", "3.55 (2.72–4.12)", "4.73 (3.61–5.37)", "7.78 (6.41–8.95)"],
            ["Wall-flux prior", "2.25 (2.17–2.38)", "1.93 (1.72–2.15)", "2.94 (2.57–3.25)", "5.32 (4.88–6.06)"],
        ],
        rows(doc, 5)[1:],
        "seed_bin_nu.json",
    )
    check("Table 6 rows", expected_matrix, rows(doc, 6)[1:], "stencil_matrix_summary + reconciliation")
    check(
        "Table 7 rows",
        [["10⁴", "1.09", "1.05", "1.14"], ["3×10⁴", "1.03", "1.04", "1.09"], ["10⁵", "1.01", "1.01", "1.09"]],
        rows(doc, 7)[1:],
        "law3d files",
    )

    # Corrections requested by the review.
    check(
        "Fixed-flow and transfer experiments separated",
        True,
        "At ε = 1.9, the plain single-contrast model gives a u_x error of 0.243" in text
        and "Applying ε/ε₀ outside the plain correction" in text,
        "DOCX",
    )
    check("Fig. 1 cited in text", True, "Fig. 1 places the same-family" in text, "DOCX")
    check("Fig. 2 cited in text", True, "Fig. 2 averages all three" in text, "DOCX")
    check("Fig. 3 cited in text", True, "Fig. 3 shows" in text, "DOCX")
    check("Figure count excluding equations", 3, len(doc.inline_shapes) - 7, "DOCX")
    check("Local-data source explained", True, "382 samples with ε ≤ 1.3" in text, "DOCX")
    check("Global-normalized Nu defined", True, "global-normalized mean" in text, "DOCX")
    check("H1 limitation stated once", 1, text.count("H1"), "DOCX")
    check("No stale 4.25%", False, "4.25%" in text, "DOCX")
    check("No stale 0.48%", False, "0.48%" in text, "DOCX")
    check("No stale 0.01%", False, "0.01%" in text, "DOCX")
    check("No Nusselt keyword", False, "Nusselt number" in text.split("Keywords:")[1].split("\n")[0], "DOCX")

    # Theory and method completeness.
    for phrase in (
        "The high-fidelity member Y solves",
        "The low-fidelity member X solves",
        "Fr² = ΔT/T0 = ε",
        "wall family is defined by four Fourier dials",
        "q = −∂θ/∂n",
        "λ = 1",
        "ε-aware factorized model",
        "transferable prior",
        "Le Quéré",
    ):
        check(f"Manuscript contains: {phrase}", True, phrase in text, "DOCX")

    # Citation coverage.
    citations = {int(value) for value in re.findall(r"\[(\d+)", text)}
    check("All references cited", True, set(range(1, 19)).issubset(citations), "DOCX")
    check("Reference count", 18, sum(1 for p in doc.paragraphs if re.match(r"^\[\d+\]", p.text)), "DOCX")
    check("Related-work citations present", True, all(f"[{i}" in text for i in (12, 13, 14, 15, 16, 17)), "DOCX")
    check("Mean-of-four-target explanation", True, "arithmetic mean of the four stencil targets" in text, "DOCX")
    check("3D ROM u_x values", True, "from 0.193 to 0.081" in text, "DOCX")
    check("3D ROM u_y values", True, "u_y from 0.188 to 0.150" in text, "DOCX")
    check("3D ROM theta and pressure values", True, "θ from 0.0362 to 0.0270" in text and "p from 0.1617 to 0.0980" in text, "DOCX")
    check("Reuse penalty quantified", True, "raises the channel-averaged error by 32%" in text, "DOCX")
    check("Second-order shape explanation", True, text.count("D/ε = P + εQ") == 1, "DOCX")
    check("Source split stated", True, "382 samples with ε ≤ 1.3" in text and "218 with ε > 1.3" in text, "DOCX")
    check("Reuse cost attributed to removed input", True, "Removing the ε input, as the reuse rule requires" in text, "DOCX")
    check("Coverage wording in abstract", True, "evaluated separately, with its stencil reported" in abstract, "DOCX")
    check("Contrast-bin normalized field results", True, "0.27, 0.18, 0.13, 0.18, and 0.36" in text, "DOCX")
    check("Three-seed Nu results", True, "3.40% and 3.55%" in text and "1.93%" in text, "DOCX")
    check("Three-seed ranges reported", True, "2.49–4.05%" in text and "2.72–4.12%" in text, "DOCX")
    check("Field-loss stencil results separated", True, "At four points both external scaling" in text and "about a 30% improvement" in text, "DOCX")
    check("Wall-flux stencil results separated", True, "about 48%, 53%, and 28%" in text and "with every seed lower" in text, "DOCX")
    check("Wall-flux caveat", True, "at ten points it rises to 5.32%" in text and "every seed above 4.17%" in text, "DOCX")
    check("Wall-flux stencil boundary", True, "5.32%" in text and "every seed above 4.17%" in text, "DOCX")
    check("Conclusion includes Return X Nu baseline", True, "2.14% Nu error, compared with 0.65% Nu error for Return X" in text, "DOCX")
    check("Curvature moved to field section", True, "a fixed κ cannot explain both ends" in text and text.index("a fixed κ cannot explain both ends") < text.index("4.4. Field gains"), "DOCX")
    check("Low-contrast seed ranges", True, "0.64–1.05%" in text and "0.66–1.09%" in text, "DOCX")
    check("Engineering wording removed", False, "engineering-relevant" in text, "DOCX")
    check("Grid threshold qualified", True, "As a conservative threshold" in text and "single-configuration grid sensitivity" in text, "DOCX")
    check("Near-wall explanation qualified", True, "consistent with higher-order one-sided stencils" in text, "DOCX")
    check("Surrogate Nu range limitation", True, "Surrogate Nu evaluation starts at ε = 0.2" in text and "below about 60 K are not covered" in text, "DOCX")
    check("Field-use motivation", True, "thermally stratified" not in text and "thermal stratification" in text, "DOCX")
    check("Quantified reuse cost", True, "raises the channel-averaged error by 32%" in text, "DOCX")
    check("Unsupported replacement promise removed", False, "paired dataset at every contrast" in text, "DOCX")
    check("4.4 defensive sentence removed", False, "not a demonstrated necessity" in text, "DOCX")
    check("Conclusion requirement wording removed", False, "rather than a demonstrated requirement" in text, "DOCX")
    check("Conclusion reports Nu with stencil", True, "reported together with its stencil" in text, "DOCX")
    check("Eight-point uncertainty stated", True, "At eight points the means are slightly above Return X but the seed ranges overlap" in text, "DOCX")
    check("Six-point improvement stated", True, "means are 14–17% lower" in text, "DOCX")
    check("Old seed-0 Nu claim removed", False, "6.18%" in text or "2.85%" in text, "DOCX")
    check("Old field-only term removed", False, "field-only prior" in text, "DOCX")
    check("Le Quéré numerical check", True, "Nu = 8.793" in text and "8.825" in text, "DOCX")
    check("100-contrast speedup", True, "factor of about 230" in text, "DOCX")
    check("Speedup timing protocol", True, "medians need not add" in text and "16.0, 37.5, and 55.8" in text, "DOCX")
    check("Speedup cost caveat", True, "excluding data generation and training" in text, "DOCX")
    check("Constant-property limitation", True, "constant viscosity and thermal conductivity" in text and "not a physical-air operating point" in text, "DOCX")
    check("Family-boundary wording downgraded", True, "indicate a family-level boundary" in text and "locate a boundary for arbitrary flow families" not in text, "DOCX")
    check("ROM method defined", True, "POD reduced-order model with up to four modes" in text and "leave-one-contrast-out" in text, "DOCX")
    check("Terminology unified", False, "own data" in text.lower() or "do nothing" in text, "DOCX")
    check("3D sample counts explained", True, "10⁴ set has 15 samples" in text and "nine samples each" in text, "DOCX")
    check("3D fitting method explained", True, "flow-specific intercepts" in text, "DOCX")
    check("Wall-flux training details", True, "same public 4,000 pairs" in text and "seeds 0–2" in text, "DOCX")
    check("Random-versus-classical wall-flux explanation", True, "1.28% in that bin" in text and "0.11% on the classical cavity" in text, "DOCX")
    check("Random-wall stencil table", True, "Random-wall stencil sensitivity at ε > 1.3" in text and "result changes with the stencil" in text, "DOCX")
    check("Table 4 cited", True, "Table 4 reports" in text, "DOCX")
    check("Table 7 cited", True, "Table 7 lists" in text, "DOCX")
    check("No 22-sample remnant", False, "22-sample" in text, "DOCX")
    check("P2 moved to future work", True, "trainable-curvature P2 variant" in text, "DOCX")
    check("3D ROM dispersion reported", True, "0.061, 0.100, 0.019, and 0.077" in text, "DOCX")
    check("Ra transfer not overclaimed", False, "Rayleigh-number-specific" in text, "DOCX")
    check("Leading-order wording corrected", False, "leading-order contribution" in text, "DOCX")
    check("Old prior term removed", False, "factorized prior" in text, "DOCX")
    check("Old field-loss term removed", False, "field-trained prior" in text, "DOCX")
    check("Old blind-prior term removed", False, "ε-blind prior" in text, "DOCX")

    failures = [row for row in checks if row["status"] == "FAIL"]
    report = {
        "document": str(DOCX),
        "checks": checks,
        "summary": {"pass": len(checks) - len(failures), "fail": len(failures)},
    }
    (PAPER / "revision_v15_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Revision v15 audit",
        "",
        f"- Checks: {len(checks)}",
        f"- Passed: {report['summary']['pass']}",
        f"- Failed: {report['summary']['fail']}",
        "",
        "| Item | Expected | Actual | Source | Status |",
        "|---|---:|---:|---|---|",
    ]
    for row in checks:
        lines.append(
            f"| {row['item']} | {row['expected']} | {row['actual']} | {row['source']} | {row['status']} |"
        )
    (PAPER / "revision_v15_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    for row in failures:
        print("FAIL", row)


if __name__ == "__main__":
    main()
