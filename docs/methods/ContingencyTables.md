# Methods Card: Contingency Tables (`ContingencyTables`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, multi-layer $R \times C$ cross-tabulations, Pearson/Yates/Likelihood-Ratio/McNemar/Mantel–Haenszel chi-square tests, Wald and Fisher conditional odds ratios, nominal/ordinal/directional association measures, and small-count masking in `jasp-frequencies` (`src/jasp_frequencies/contingency.py`, `_common.py`) onto the shared frequentist engines in **`jasp-stats`** ([Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)).

- **Analysis ID(s):** `ContingencyTables`
- **Source:** `python/modules/jasp-frequencies/src/jasp_frequencies/contingency.py`, `python/modules/jasp-frequencies/src/jasp_frequencies/_common.py`
- **Core `jasp-stats` / `scipy.stats` Engines:** `scipy.stats.chi2_contingency`, `scipy.stats.fisher_exact`, `scipy.stats.contingency.odds_ratio`, `scipy.stats.nchypergeom_fisher`, `vovk_sellke_mpr` — linked to [Chapter 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)
- **Reference R Implementation:** `jaspFrequencies` (`ContingencyTables`), R `stats` (`chisq.test`, `mcnemar.test`, `fisher.test`, `mantelhaen.test`), `vcd` (`assocstats`), `DescTools` (`GoodmanKruskalGamma`, `Lambda`, `UncertCoef`, `SomersDelta`, `KendallTauB`, `StuartTauC`, `EtaSq`)

---

## 1. Statistical Models, Test Statistics & Formulas

For each `(row, column)` variable pair and each layer stratum (including marginal `"Total"` strata constructed in R `expand.grid` order), let $n_{ij}$ be the observed cell count in an $R \times C$ table with row sums $R_i = \sum_j n_{ij}$, column sums $C_j = \sum_i n_{ij}$, grand total $N = \sum_{i,j} n_{ij}$, and expected counts $E_{ij} = R_i C_j / N$.

### 1.1 Cell Counts, Proportions & Residuals (`_emit_main_table`)
- **Proportions:** Within-row $n_{ij} / R_i$, within-column $n_{ij} / C_j$, and total $n_{ij} / N$.
- **Residuals:** Unstandardized $e_{ij} = n_{ij} - E_{ij}$, Pearson $r_{P, ij} = (n_{ij} - E_{ij}) / \sqrt{E_{ij}}$, and Haberman standardized (adjusted) residual:
```math
r_{\mathrm{std}, ij} = \frac{n_{ij} - E_{ij}}{\sqrt{E_{ij}\bigl(1 - R_i / N\bigr)\bigl(1 - C_j / N\bigr)}}.
```

### 1.2 Independence, Symmetry & Stratified Tests (`_ct_chisq_step`, Mantel–Haenszel)
Whenever $N > 0$ and all row and column margins are strictly positive:
- **Pearson $\chi^2$ (`chi_squared`):** $\chi^2 = \sum_{i,j} (n_{ij} - E_{ij})^2 / E_{ij}$ with $\mathrm{df} = (R - 1)(C - 1)$ (`scipy.stats.chi2_contingency(..., correction=False)`).
- **Yates Continuity Correction (`chi_squared_continuity_correction`, $2 \times 2$ only):** $\chi^2_{\mathrm{Yates}} = \sum_{i,j} (\max(0, |n_{ij} - E_{ij}| - 0.5))^2 / E_{ij}$ with $\mathrm{df} = 1$.
- **Likelihood Ratio $G^2$ (`likelihood_ratio`):** $G^2 = 2 \sum_{i,j: n_{ij} > 0} n_{ij} \ln(n_{ij} / E_{ij})$ with $\mathrm{df} = (R - 1)(C - 1)$ (`lambda_="log-likelihood"`).
- **McNemar's $\chi^2$ (`mc_nemar_chi_squared` and continuity-corrected variant, $2 \times 2$ only, $b + c > 0$):**
```math
\chi^2_{\mathrm{McNemar}} = \frac{(b - c)^2}{b + c},
\qquad
\chi^2_{\mathrm{McNemar, cc}} = \frac{\bigl(\max(0, |b - c| - 1)\bigr)^2}{b + c},
\qquad
\mathrm{df} = 1.
```
- **Stratified Mantel–Haenszel Test (`cochran_and_mantel = True`, $\ge 2$ non-Total $2 \times 2$ layer strata):** Tests common odds ratio $H_0: \mathrm{OR} = \theta_0$ (`test_odds_ratio_equals > 0`):
```math
\chi^2_{\mathrm{MH}} = \frac{\left(\max\!\left(0,\; \left|\sum_{k=1}^K (a_k - E_k)\right| - 0.5\right)\right)^2}{\sum_{k=1}^K V_k} \sim \chi^2_1.
```
  For $\theta_0 = 1$, uses exact hypergeometric moments $E_k = R_{1k} C_{1k} / N_k$ and $V_k = \frac{R_{1k} R_{2k} C_{1k} C_{2k}}{N_k^2 (N_k - 1)}$. For $\theta_0 \ne 1$, evaluates exact Fisher noncentral hypergeometric moments via `scipy.stats.nchypergeom_fisher.stats` when stratum margins are integers, falling back to the asymptotic Cornfield quadratic root $E_k$ and inverse-variance $V_k = (E_k^{-1} + (R_{1k} - E_k)^{-1} + (C_{1k} - E_k)^{-1} + (N_k - R_{1k} - C_{1k} + E_k)^{-1})^{-1}$ otherwise.

### 1.3 Odds Ratios & Fisher's Exact Test ($2 \times 2$ tables)
- **Asymptotic Wald (Log) Odds Ratio:** Applies Haldane–Anscombe $+0.5$ correction to all four cells **only** if any cell equals $0$, then computes:
```math
\ln\widehat{\mathrm{OR}} = \ln\frac{a d}{b c},
\qquad
\mathrm{SE} = \sqrt{\frac{1}{a} + \frac{1}{b} + \frac{1}{c} + \frac{1}{d}},
\qquad
\mathrm{CI} = \ln\widehat{\mathrm{OR}} \pm z_{(1 + L_{\mathrm{CI}})/2}\,\mathrm{SE},
```
  exponentiating the point estimate and bounds when `odds_ratio_as_log_odds = False` (no $p$ value emitted on this row).
- **Fisher's Exact Test:** Rounds table entries to integers and computes the exact $p$ value (`scipy.stats.fisher_exact`) and conditional MLE odds ratio and exact confidence interval (`scipy.stats.contingency.odds_ratio(..., kind="conditional").confidence_interval(...)`) under `odds_ratio_alternative`, taking $\ln$ when `odds_ratio_as_log_odds = True`.

### 1.4 Nominal, Ordinal & Directional Association Measures
Let $C = \frac{1}{2}\sum_{i,j} n_{ij} \pi_{ij}^c$ and $D = \frac{1}{2}\sum_{i,j} n_{ij} \pi_{ij}^d$ be the numbers of concordant and discordant pairs (`_gk_gamma`), $N_0 = N(N-1)/2$, $T_r = \sum_i R_i(R_i-1)/2$, and $T_c = \sum_j C_j(C_j-1)/2$:

- **Contingency Coefficient:** $\mathrm{CC} = \sqrt{\chi^2 / (\chi^2 + N)}$.
- **Signed $\phi$ ($2 \times 2$ only) & Cramér's $V$:** $\phi = \mathrm{sign}(ad - bc)\sqrt{\chi^2 / N}$, $V = \sqrt{\chi^2 / (N (\min(R, C) - 1))}$.
- **Goodman–Kruskal $\lambda$ (`lambda_stat`):** $\lambda_{\mathrm{rows}} = \frac{\sum_i \max_j n_{ij} - \max_j C_j}{N - \max_j C_j}$, $\lambda_{\mathrm{cols}} = \frac{\sum_j \max_i n_{ij} - \max_i R_i}{N - \max_i R_i}$, and $\lambda_{\mathrm{sym}} = \frac{1}{2}(\lambda_{\mathrm{rows}} + \lambda_{\mathrm{cols}})$.
- **Theil's Uncertainty Coefficient (`uncertainty_coefficient`):** Using Shannon entropies $H(R) = -\sum_i p_{i\cdot}\ln p_{i\cdot}$, $H(C) = -\sum_j p_{\cdot j}\ln p_{\cdot j}$, and mutual information $I = H(R) + H(C) - H(R, C)$: $U_{\mathrm{rows}} = I / H(R)$, $U_{\mathrm{cols}} = I / H(C)$, and $U_{\mathrm{sym}} = 2I / (H(R) + H(C))$.
- **Goodman–Kruskal $\gamma$ (`gamma`):** $\gamma = (C - D) / (C + D)$ with asymptotic delta-method $\mathrm{SE} = \sqrt{\max(0, \sum n_{ij}\psi_{ij}^2 - (\sum n_{ij}\psi_{ij})^2)}$ where $\psi_{ij} = \frac{2(D\pi_{ij}^c - C\pi_{ij}^d)}{(C + D)^2}$, and clamped 95% normal CI.
- **Kendall's $\tau_b$ & Stuart–Kendall $\tau_c$ (`_kendall_from_matrix`):**
```math
\tau_b = \frac{C - D}{\sqrt{(N_0 - T_r)(N_0 - T_c)}},
\qquad
Z = \frac{C - D}{\sqrt{\mathrm{Var}_0(C - D)}},
\qquad
\tau_c = \frac{2 \min(R, C)(C - D)}{N^2(\min(R, C) - 1)},
```
  where $\mathrm{Var}_0(C - D)$ is the exact tie-corrected null variance (two-sided $p = 2\Phi(-|Z|)$ and optional VS-MPR reported for $\tau_b$; point estimate only for $\tau_c$).
- **Somers' $d$ (`somers_d`):** With $D_r = N^2 - \sum_i R_i^2$ and $D_c = N^2 - \sum_j C_j^2$, reports $d_{\mathrm{col\ dep}} = 2(C - D)/D_r$, $d_{\mathrm{row\ dep}} = 2(C - D)/D_c$, and $d_{\mathrm{sym}} = 4(C - D)/(D_r + D_c)$.
- **Nominal-by-Interval $\eta$ (`by_interval_eta`):** Scores dependent levels as $1, \dots, K$ and computes $\eta = \sqrt{\mathrm{SS}_{\mathrm{between}} / \mathrm{SS}_{\mathrm{total}}}$ for both row-dependent and column-dependent orientations.

---

## 2. QML Option Mapping & Defaults

| QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `rows`, `columns`, `counts`, `layers` | `rows`, `columns`, `counts`, `layers` | `[]`, `[]`, `""`, `[]` | Cross-tabulated factors (all `rows × columns` pairs), optional non-negative weights (integers or floats), and stratifying layers (`parse_layers`). |
| `chiSquared`, `chiSquaredContinuityCorrection`, `mcNemarChiSquared`, `mcNemarChiSquaredContinuityCorrection`, `likelihoodRatio` | `chi_squared`, `chi_squared_continuity_correction`, `mc_nemar_chi_squared`, `mc_nemar_chi_squared_continuity_correction`, `likelihood_ratio` | `True`, `False` × 4 | Selects rows in `chisq_<tag>` table (`_ct_chisq_step`). |
| `vovkSellke` | `vovk_sellke` | `False` | Appends `VS-MPR*` column to `chisq_<tag>` and `kendall_<tag>` tables. |
| `oddsRatio`, `oddsRatioAsLogOdds`, `oddsRatioCiLevel`, `oddsRatioAlternative` | `odds_ratio`, `odds_ratio_as_log_odds`, `odds_ratio_ci_level`, `odds_ratio_alternative` | `False`, `True`, `0.95`, `"twoSided"` | Emits `odds_<tag>` table with Wald + Fisher's exact (log) odds ratios ($2 \times 2$ only). |
| `contingencyCoefficient`, `phiAndCramersV`, `lambda`, `uncertaintyCoefficient` | `contingency_coefficient`, `phi_and_cramers_v`, `lambda_stat`, `uncertainty_coefficient` | all `False` | Emits `nominal_<tag>` table. |
| `gamma`, `somersD`, `kendallsTauB`, `kendallsTauC`, `byIntervalEta` | `gamma`, `somers_d`, `kendalls_tau_b`, `kendalls_tau_c`, `by_interval_eta` | all `False` | Emits `gamma_<tag>`, `somersd_<tag>`, `kendall_<tag>`, and `eta_<tag>` tables. |
| `cochranAndMantel`, `testOddsRatioEquals` | `cochran_and_mantel`, `test_odds_ratio_equals` | `False`, `1.0` | Emits stratified `mantel_<tag>` table when layers produce $\ge 2$ $2 \times 2$ strata. |
| `countsObserved`, `countsExpected`, `countsHiddenSmallCounts`, `countsHiddenSmallCountsThreshold` | `counts_observed`, `counts_expected`, `counts_hidden_small_counts`, `counts_hidden_small_counts_threshold` | `True`, `False`, `False`, `5` | Controls observed/expected count rows and masking of counts $0 < v < \mathrm{threshold}$. |
| `percentages{Row,Column,Total}`, `residuals{Unstandardized,Pearson,Standardized}`, `marginShowTotals` | `percentages_{row,column,total}`, `residuals_{unstandardized,pearson,standardized}`, `margin_show_totals` | `False` × 6, `True` | Controls displayed metrics and row/column totals in `main_<tag>`. |
| `rowOrder`, `columnOrder` | `row_order`, `column_order` | `"ascending"`, `"ascending"` | Reverses canonical level order when `"descending"`. |
| `zTestColumnComparison`, `zTestAdjustedPValues` | `z_test_column_comparison`, `z_test_adjusted_p_values` | `False`, `False` | Accepted for QML schema compatibility; not currently emitted as column-letter annotations (Section 5). |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Validation guards:** Emits info callout `hint` if either `rows` or `columns` is empty. When `counts` is supplied, raises `ValueError` on missing, infinite, or negative weights (fractional weights are allowed and tracked via `counts_fp`). Per `(row, col)` pair, drops rows with any null among `[rv, cv, *layer_vars]` or non-finite count; raises `ValueError` if no complete cases remain or either variable has $< 2$ observed levels.
2. **Factor level ordering & strata:** Preserves canonical `series_factor_levels` order (reversed when `row_order == "descending"` or `column_order == "descending"`). Multi-layer combinations follow R `expand.grid` ordering (first layer varies fastest) and append a `"Total"` marginal stratum per layer variable.
3. **Caching:** `_ct_chisq_step(cache="auto")` caches $\chi^2$, Yates, McNemar, $G^2$, contingency coefficient, $\phi$, and Cramér's $V$ per stratum matrix so toggling table display metrics or nominal/test checkboxes hits cache.

---

## 4. Output Tables, Plots & Footnotes

No plots are emitted by `ContingencyTables`. Up to 9 tables per `(row, column)` pair (suffixed by D11-safe `tag`):
- `main_<tag>` (*Contingency Tables*): multi-metric cross-tabulation (footnote notes displayed metric when single-metric).
- `chisq_<tag>` (*Chi-Squared Tests*): selected tests plus sample size `N` per stratum; footnotes document 2×2 restrictions for Yates/McNemar, zero-discordant McNemar failure, and VS-MPR.
- `odds_<tag>` (*Log Odds Ratio* / *Odds Ratio*): Wald and Fisher's exact rows per stratum (warning callout `or_warn_<tag>` if no stratum is $2 \times 2$; footnotes explain reference level direction and directional alternative).
- `nominal_<tag>`, `gamma_<tag>`, `kendall_<tag>`, `somersd_<tag>`, `eta_<tag>`, and `mantel_<tag>` (footnote notes $\theta_0$ when `test_odds_ratio_equals != 1.0`).

---

## 5. Known Differences vs. `jaspFrequencies` R & CRAN Packages

| Area | `jaspFrequencies` R (`stats`, `vcd`, `DescTools`) | `jasp-frequencies` (`scipy.stats`) |
|---|---|---|
| **Symmetric Goodman–Kruskal $\lambda$** | `DescTools::Lambda(..., direction="symmetric")` computes the pooled ratio $\frac{\sum \max_j n_{ij} + \sum \max_i n_{ij} - \max C_j - \max R_i}{2N - \max C_j - \max R_i}$. | Computes the arithmetic average $\lambda_{\mathrm{sym}} = \frac{1}{2}(\lambda_{\mathrm{rows}} + \lambda_{\mathrm{cols}})$. |
| **Wald Odds Ratio CI sidedness** | `jaspFrequencies` computes one-sided asymptotic bounds when `oddsRatioAlternative != "twoSided"`. | Wald Odds Ratio row always uses the two-sided normal critical value $z_{(1 + L_{\mathrm{CI}})/2}$; Fisher's exact test row honors `odds_ratio_alternative` for both $p$ value and conditional CI. |
| **Mantel–Haenszel test for $\theta_0 \ne 1$** | R `stats::mantelhaen.test` supports only unit null odds ratio $\theta_0 = 1$ (Cochran–Mantel–Haenszel test). | Supports arbitrary positive null common odds ratios `test_odds_ratio_equals` via exact `scipy.stats.nchypergeom_fisher.stats` (with Cornfield quadratic-root fallback) in addition to exact $\theta_0 = 1$. |
| **Column-proportion $z$ tests (`zTestColumnComparison`)** | Annotates contingency cells with subscript letters indicating pairwise column-proportion differences (with optional Bonferroni adjustment). | Option fields are accepted in `ContingencyTablesOptions` for QML compatibility, but column-comparison subscript letters are not yet rendered in `main_<tag>`. |
| **Small-count masking (`countsHiddenSmallCounts`)** | Replaces masked cell counts with `"< <thr>"` even alongside other cell metrics. | Emits `"< <thr>"` in single-metric observed-count mode and `NaN` in multi-metric mode to keep numeric table columns strongly typed. |
