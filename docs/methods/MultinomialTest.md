# Methods Card: Multinomial Test (`MultinomialTest`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, Pearson chi-square goodness-of-fit testing across multiple expected-proportion hypotheses, independent binomial category CIs, descriptives tables, and horizontal bar charts in `jasp-frequencies` (`src/jasp_frequencies/multinomial.py`, `_common.py`, `plots.py`) onto the shared frequentist engines in **`jasp-stats`** ([Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)).

- **Analysis ID(s):** `MultinomialTest`
- **Source:** `python/modules/jasp-frequencies/src/jasp_frequencies/multinomial.py`, `python/modules/jasp-frequencies/src/jasp_frequencies/_common.py`, `python/modules/jasp-frequencies/src/jasp_frequencies/plots.py`
- **Core `jasp-stats` / `scipy.stats` Engines:** `scipy.stats.chisquare`, `scipy.stats.binomtest` (exact Clopper–Pearson category CIs), `vovk_sellke_mpr` — linked to [Chapter 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)
- **Reference R Implementation:** `jaspFrequencies` (`MultinomialTest`), R `stats` (`chisq.test`, `binom.test`)

---

## 1. Statistical Models, Test Statistics & Formulas

### 1.1 Pearson Chi-Square Goodness-of-Fit Test (`_multinom_chisq_step`)
Let $O = (O_1, \dots, O_K)$ be the observed integer counts across the $K$ canonical levels of `factor`, with total sample size $N = \sum_{j=1}^K O_j$. For each null hypothesis vector of non-negative weights $h = (h_1, \dots, h_K)$ with $\sum_{j=1}^K h_j > 0$, expected counts are normalized to sum to $N$:
```math
E_j = N \frac{h_j}{\sum_{m=1}^K h_m},
\qquad
\chi^2 = \sum_{j=1}^K \frac{(O_j - E_j)^2}{E_j} \sim \chi^2_{K - 1},
\qquad
p = P\bigl(\chi^2_{K - 1} \ge \chi^2\bigr).
```
Evaluated via `scipy.stats.chisquare(f_obs=obs, f_exp=exp_arr)` with $\mathrm{df} = K - 1$. Hypothesis sources:
- **Equal proportions (`test_values = "equal"` and no `expected_count`):** $h_j = 1 / K$, labeled `"Multinomial"`.
- **Expected counts column (`expected_count` supplied with `count`):** $h_j$ read from the column (aligned to canonical factor levels), labeled by the column's display name.
- **Custom hypotheses (`test_values = "custom"`):** One or more rows from `test_values_custom`, labeled `"H₀ (a)"`, `"H₀ (b)"`, ... (if a custom row sums to $0$, it falls back to equal weights $h_j = 1$).

Edge cases and warnings:
- If $K = 1$ ($\mathrm{df} = 0$), returns $\chi^2 = \mathrm{NaN}$, $p = \mathrm{NaN}$.
- If any category has $E_j = 0$ while $O_j > 0$, returns $\chi^2 = \infty$, $p = 0.0$.
- Whenever any $E_j < 5$, appends the footnote `"Chi-squared approximation may be incorrect."`.

### 1.2 Independent Binomial Category CIs (`_multinom_ci_step`)
When `descriptives_table_ci = True` or `descriptives_plot = True`, each category $j \in \lbrace 1, \dots, K \rbrace$ receives a two-sided exact Clopper–Pearson interval for $O_j$ out of $N$ (`stats.binomtest(O_j, N).proportion_ci(confidence_level=L, method="exact")`):
```math
\mathrm{CI}_j^{(\mathrm{prop})} = \bigl[B_{\alpha/2}(O_j,\, N - O_j + 1),\; B_{1 - \alpha/2}(O_j + 1,\, N - O_j)\bigr],
\qquad
\mathrm{CI}_j^{(\mathrm{count})} = N \cdot \mathrm{CI}_j^{(\mathrm{prop})},
```
matching the `"counts"` vs. `"proportions"` display scale selected by `descriptives_type`.

---

## 2. QML Option Mapping & Defaults

| QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `factor` | `factor` | `""` | Categorical factor defining the $K$ multinomial categories. |
| `count` | `count` | `""` | Optional aggregated non-negative integer count column (1 unique level per row). |
| `expectedCount` | `expected_count` | `""` | Optional non-negative expected count/weight column (requires `count`). |
| `testValues` | `test_values` | `"equal"` | `"equal"` ($1/K$ null) or `"custom"` (multiple hypotheses from `testValuesCustom`). |
| `testValuesCustom` | `test_values_custom` | `[]` | Custom hypothesis table rows parsed via `parse_table_widget` and reordered to match canonical factor levels. |
| `vovkSellke` | `vovk_sellke` | `False` | Appends `VS-MPR*` column to `multinomial` table. |
| `descriptivesTable`, `descriptivesTableCi`, `descriptivesTableCiLevel` | `descriptives_table`, `descriptives_table_ci`, `descriptives_table_ci_level` | `False`, `False`, `0.95` | Emits `descriptives` table with observed and expected values and optional independent Clopper–Pearson CIs. |
| `descriptivesType` | `descriptives_type` | `"counts"` | `"counts"` or `"proportions"` scaling for `descriptives` table, CIs, and `descriptivesPlot`. |
| `descriptivesPlot`, `descriptivesPlotCiLevel` | `descriptives_plot`, `descriptives_plot_ci_level` | `False`, `0.95` | Emits horizontal bar chart (`plot_category_bars`) with Clopper–Pearson CI whiskers. |
| `plotWidth`, `plotHeight` | `plot_width`, `plot_height` | `480`, `320` | Output plot dimensions (clamped to $[50, 4000]$). |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Input validation (`_prepare_multinomial_counts`):** Emits info callout `hint` if `factor` is blank. Rejects `expected_count` without `count`, infinite or negative counts/expected counts, duplicate factor levels when `count` is provided, non-integer counts, total count $\le 0$, max count $> 10^8$, and non-positive expected-count totals.
2. **Missing values:** Filters rows with non-null `factor` (and finite `count`/`expected_count` when provided); raises `ValueError` if no valid rows remain.
3. **Canonical factor level ordering:** Preserves `series_factor_levels` order regardless of row order in aggregated tables or QML widget order. Both aggregated counts/expected counts and custom hypothesis rows (`item["levels"]`) are permuted to match canonical `lvls`.
4. **Caching:** `_multinom_chisq_step(cache="auto")` runs per hypothesis vector `(counts_vec, h)` and `_multinom_ci_step(cache="auto")` caches category CIs by `(counts_vec, ci_level, scale)`, so switching display options or adding a second custom hypothesis hits cache for unchanged hypotheses.

---

## 4. Output Tables, Plots & Footnotes

- **Table `multinomial` (*Multinomial Test*):** Columns `[Hypothesis, χ², df, p]` plus optional `[VS-MPR*]`. Footnotes report low-expected-count warnings ($E_j < 5$, deduplicated) and Vovk–Sellke MPR definition.
- **Table `descriptives` (*Descriptives*):** Columns `[<factor>, Observed, Expected: <hyp>]` (or grouped under overtitle `"Expected"` for multiple hypotheses) plus optional `[Lower, Upper]` (`<ci>% Confidence Interval`) with footnote `"Confidence intervals are based on independent binomial distributions."`.
- **Plot `plots/descriptives` (*Descriptives Plot*):** Horizontal bar chart (`plot_category_bars`) in canonical factor order with observed counts or proportions and Clopper–Pearson CI whiskers.

---

## 5. Known Differences vs. `jaspFrequencies` R & CRAN Packages

| Area | `jaspFrequencies` R (`stats::chisq.test`) | `jasp-frequencies` (`scipy.stats.chisquare`) |
|---|---|---|
| **Zero-expected cell with positive count** | `stats::chisq.test` returns `NaN` or warns when $p_j = 0$ and $O_j > 0$. | Explicitly returns $\chi^2 = \infty$ and $p = 0.0$ when any $E_j = 0$ has $O_j > 0$. |
| **Goodness-of-fit test statistic** | Classical Multinomial Test in `jaspFrequencies` computes Pearson's $\chi^2$ goodness-of-fit test (not $G$ test or exact multinomial simulation). | Matches `jaspFrequencies` R: computes Pearson's $\chi^2$ goodness-of-fit test only (no $G$ test or Monte Carlo $p$ value option). |
| **Category CIs** | Computes independent two-sided Clopper–Pearson intervals via `binom.test` (not simultaneous Sison–Glaz or Goodman multinomial CIs). | Matches `jaspFrequencies` R identically via `scipy.stats.binomtest(...).proportion_ci(method="exact")`, explicitly noted in the table footnote. |
