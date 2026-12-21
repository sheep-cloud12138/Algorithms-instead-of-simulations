# Revision v15 audit

- Checks: 93
- Passed: 93
- Failed: 0

| Item | Expected | Actual | Source | Status |
|---|---:|---:|---|---|
| Abstract word count <= 250 | True | True | DOCX | PASS |
| Abstract key results | True | True | DOCX | PASS |
| Family-level title | True | True | DOCX | PASS |
| Double-blind title note | True | True | DOCX | PASS |
| Abstract dataset referent | True | True | DOCX | PASS |
| Table 1 rows | [['u_x', '0.147', '1.023 ± 0.018', '0.84', '1.082', '1.030–1.136'], ['u_y', '0.193', '0.995 ± 0.019', '0.82', '1.001', '0.939–1.058'], ['p, fixed gauge', '0.148', '1.009 ± 0.015', '0.87', '1.121', '1.075–1.166']] | [['u_x', '0.147', '1.023 ± 0.018', '0.84', '1.082', '1.030–1.136'], ['u_y', '0.193', '0.995 ± 0.019', '0.82', '1.001', '0.939–1.058'], ['p, fixed gauge', '0.148', '1.009 ± 0.015', '0.87', '1.121', '1.075–1.166']] | law_quad + cluster_boot | PASS |
| Table 1 bootstrap note | True | True | DOCX | PASS |
| Table 2 rows | [['Return X', '0.302', '0.373', '0.056', '0.332', '0.266'], ['Plain residual', '0.142', '0.172', '0.023', '0.181', '0.129'], ['External ε/ε₀ scaling ≡ target D/ε', '0.091', '0.108', '0.012', '0.129', '0.085']] | [['Return X', '0.302', '0.373', '0.056', '0.332', '0.266'], ['Plain residual', '0.142', '0.172', '0.023', '0.181', '0.129'], ['External ε/ε₀ scaling ≡ target D/ε', '0.091', '0.108', '0.012', '0.129', '0.085']] | seed_sweep + transfer_corrected | PASS |
| Table 3 rows | [['Local data, extrap.', 'ε-aware factorized', '0.094', '0.106', '0.014', '0.113'], ['Local data, extrap.', 'Transferable prior', '0.121', '0.128', '0.016', '0.168'], ['Classical → random, extrap.', 'Plain', '0.325', '0.401', '0.054', '0.317'], ['Classical → random, extrap.', 'Transferable prior', '0.408', '0.490', '0.072', '0.322'], ['Classical → random, interp.', 'Plain', '0.294', '0.396', '0.056', '0.325'], ['Classical → random, interp.', 'Transferable prior', '0.307', '0.364', '0.053', '0.249']] | [['Local data, extrap.', 'ε-aware factorized', '0.094', '0.106', '0.014', '0.113'], ['Local data, extrap.', 'Transferable prior', '0.121', '0.128', '0.016', '0.168'], ['Classical → random, extrap.', 'Plain', '0.325', '0.401', '0.054', '0.317'], ['Classical → random, extrap.', 'Transferable prior', '0.408', '0.490', '0.072', '0.322'], ['Classical → random, interp.', 'Plain', '0.294', '0.396', '0.056', '0.325'], ['Classical → random, interp.', 'Transferable prior', '0.307', '0.364', '0.053', '0.249']] | manuscript_ijhmt ablation + transfer table | PASS |
| Table 4 values | [['Return X', '8.4%', '0.65%'], ['Field-loss prior', '0.09%', '2.14%'], ['Wall-flux prior', '0.10%', '0.11%']] | [['Return X', '8.4%', '0.65%'], ['Field-loss prior', '0.09%', '2.14%'], ['Wall-flux prior', '0.10%', '0.11%']] | seed_sweep + rigor_audit + reconciliation | PASS |
| Table 5 rows | [['Return X', '4.32', '4.12', '4.10', '4.17'], ['External ε/ε₀ scaling', '2.94 (2.62–3.29)', '3.40 (2.49–4.05)', '4.79 (3.53–5.82)', '8.32 (6.35–10.74)'], ['Field-loss prior', '3.13 (2.85–3.56)', '3.55 (2.72–4.12)', '4.73 (3.61–5.37)', '7.78 (6.41–8.95)'], ['Wall-flux prior', '2.25 (2.17–2.38)', '1.93 (1.72–2.15)', '2.94 (2.57–3.25)', '5.32 (4.88–6.06)']] | [['Return X', '4.32', '4.12', '4.10', '4.17'], ['External ε/ε₀ scaling', '2.94 (2.62–3.29)', '3.40 (2.49–4.05)', '4.79 (3.53–5.82)', '8.32 (6.35–10.74)'], ['Field-loss prior', '3.13 (2.85–3.56)', '3.55 (2.72–4.12)', '4.73 (3.61–5.37)', '7.78 (6.41–8.95)'], ['Wall-flux prior', '2.25 (2.17–2.38)', '1.93 (1.72–2.15)', '2.94 (2.57–3.25)', '5.32 (4.88–6.06)']] | seed_bin_nu.json | PASS |
| Table 6 rows | [['Return X', '0.78', '0.65', '0.65', '0.74'], ['Field-loss prior', '1.45', '2.14', '2.88', '3.93'], ['4-point wall loss', '0.13', '1.26', '2.37', '3.00'], ['6-point wall loss', '0.44', '0.11', '0.58', '1.60'], ['8-point wall loss', '0.84', '0.70', '0.12', '1.57'], ['10-point wall loss', '0.67', '0.77', '0.62', '0.11'], ['Mean of four targets', '0.95', '0.69', '0.27', '1.77']] | [['Return X', '0.78', '0.65', '0.65', '0.74'], ['Field-loss prior', '1.45', '2.14', '2.88', '3.93'], ['4-point wall loss', '0.13', '1.26', '2.37', '3.00'], ['6-point wall loss', '0.44', '0.11', '0.58', '1.60'], ['8-point wall loss', '0.84', '0.70', '0.12', '1.57'], ['10-point wall loss', '0.67', '0.77', '0.62', '0.11'], ['Mean of four targets', '0.95', '0.69', '0.27', '1.77']] | stencil_matrix_summary + reconciliation | PASS |
| Table 7 rows | [['10⁴', '1.09', '1.05', '1.14'], ['3×10⁴', '1.03', '1.04', '1.09'], ['10⁵', '1.01', '1.01', '1.09']] | [['10⁴', '1.09', '1.05', '1.14'], ['3×10⁴', '1.03', '1.04', '1.09'], ['10⁵', '1.01', '1.01', '1.09']] | law3d files | PASS |
| Fixed-flow and transfer experiments separated | True | True | DOCX | PASS |
| Fig. 1 cited in text | True | True | DOCX | PASS |
| Fig. 2 cited in text | True | True | DOCX | PASS |
| Fig. 3 cited in text | True | True | DOCX | PASS |
| Figure count excluding equations | 3 | 3 | DOCX | PASS |
| Local-data source explained | True | True | DOCX | PASS |
| Global-normalized Nu defined | True | True | DOCX | PASS |
| H1 limitation stated once | 1 | 1 | DOCX | PASS |
| No stale 4.25% | False | False | DOCX | PASS |
| No stale 0.48% | False | False | DOCX | PASS |
| No stale 0.01% | False | False | DOCX | PASS |
| No Nusselt keyword | False | False | DOCX | PASS |
| Manuscript contains: The high-fidelity member Y solves | True | True | DOCX | PASS |
| Manuscript contains: The low-fidelity member X solves | True | True | DOCX | PASS |
| Manuscript contains: Fr² = ΔT/T0 = ε | True | True | DOCX | PASS |
| Manuscript contains: wall family is defined by four Fourier dials | True | True | DOCX | PASS |
| Manuscript contains: q = −∂θ/∂n | True | True | DOCX | PASS |
| Manuscript contains: λ = 1 | True | True | DOCX | PASS |
| Manuscript contains: ε-aware factorized model | True | True | DOCX | PASS |
| Manuscript contains: transferable prior | True | True | DOCX | PASS |
| Manuscript contains: Le Quéré | True | True | DOCX | PASS |
| All references cited | True | True | DOCX | PASS |
| Reference count | 18 | 18 | DOCX | PASS |
| Related-work citations present | True | True | DOCX | PASS |
| Mean-of-four-target explanation | True | True | DOCX | PASS |
| 3D ROM u_x values | True | True | DOCX | PASS |
| 3D ROM u_y values | True | True | DOCX | PASS |
| 3D ROM theta and pressure values | True | True | DOCX | PASS |
| Reuse penalty quantified | True | True | DOCX | PASS |
| Second-order shape explanation | True | True | DOCX | PASS |
| Source split stated | True | True | DOCX | PASS |
| Reuse cost attributed to removed input | True | True | DOCX | PASS |
| Coverage wording in abstract | True | True | DOCX | PASS |
| Contrast-bin normalized field results | True | True | DOCX | PASS |
| Three-seed Nu results | True | True | DOCX | PASS |
| Three-seed ranges reported | True | True | DOCX | PASS |
| Field-loss stencil results separated | True | True | DOCX | PASS |
| Wall-flux stencil results separated | True | True | DOCX | PASS |
| Wall-flux caveat | True | True | DOCX | PASS |
| Wall-flux stencil boundary | True | True | DOCX | PASS |
| Conclusion includes Return X Nu baseline | True | True | DOCX | PASS |
| Curvature moved to field section | True | True | DOCX | PASS |
| Low-contrast seed ranges | True | True | DOCX | PASS |
| Engineering wording removed | False | False | DOCX | PASS |
| Grid threshold qualified | True | True | DOCX | PASS |
| Near-wall explanation qualified | True | True | DOCX | PASS |
| Surrogate Nu range limitation | True | True | DOCX | PASS |
| Field-use motivation | True | True | DOCX | PASS |
| Quantified reuse cost | True | True | DOCX | PASS |
| Unsupported replacement promise removed | False | False | DOCX | PASS |
| 4.4 defensive sentence removed | False | False | DOCX | PASS |
| Conclusion requirement wording removed | False | False | DOCX | PASS |
| Conclusion reports Nu with stencil | True | True | DOCX | PASS |
| Eight-point uncertainty stated | True | True | DOCX | PASS |
| Six-point improvement stated | True | True | DOCX | PASS |
| Old seed-0 Nu claim removed | False | False | DOCX | PASS |
| Old field-only term removed | False | False | DOCX | PASS |
| Le Quéré numerical check | True | True | DOCX | PASS |
| 100-contrast speedup | True | True | DOCX | PASS |
| Speedup timing protocol | True | True | DOCX | PASS |
| Speedup cost caveat | True | True | DOCX | PASS |
| Constant-property limitation | True | True | DOCX | PASS |
| Family-boundary wording downgraded | True | True | DOCX | PASS |
| ROM method defined | True | True | DOCX | PASS |
| Terminology unified | False | False | DOCX | PASS |
| 3D sample counts explained | True | True | DOCX | PASS |
| 3D fitting method explained | True | True | DOCX | PASS |
| Wall-flux training details | True | True | DOCX | PASS |
| Random-versus-classical wall-flux explanation | True | True | DOCX | PASS |
| Random-wall stencil table | True | True | DOCX | PASS |
| Table 4 cited | True | True | DOCX | PASS |
| Table 7 cited | True | True | DOCX | PASS |
| No 22-sample remnant | False | False | DOCX | PASS |
| P2 moved to future work | True | True | DOCX | PASS |
| 3D ROM dispersion reported | True | True | DOCX | PASS |
| Ra transfer not overclaimed | False | False | DOCX | PASS |
| Leading-order wording corrected | False | False | DOCX | PASS |
| Old prior term removed | False | False | DOCX | PASS |
| Old field-loss term removed | False | False | DOCX | PASS |
| Old blind-prior term removed | False | False | DOCX | PASS |
