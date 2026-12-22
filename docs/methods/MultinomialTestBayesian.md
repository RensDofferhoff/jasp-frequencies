# Methods Card: Bayesian Multinomial Test (`MultinomialTestBayesian`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, preprocessing, missing-value handling, tables, plots, and footnotes in `jasp-frequencies` (`src/jasp_frequencies/{multinomial.py, _common.py, plots.py}`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 05: Bayesian Frequency Tests, Log-Linear Models & A/B Testing](../../../../../tmp/jaspbayes-rs/docs/methods/05-frequencies.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `MultinomialTestBayesian`
- **Source:** `python/modules/jasp-frequencies/src/jasp_frequencies/{multinomial.py, _common.py, plots.py}`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`) — Chapter 05 Equations `(0.1)`, `(2.1)`–`(2.2)` (`@method:freq-multinomial-bf`)
- **Shared Workflows:** `jasp-bayes` (`WORKFLOWS.md` Section 1)
- **Reference R Implementation:** `jaspFrequencies` (Bayesian Multinomial Test) + `stats::binom.test` (exact Clopper–Pearson interval shared with classical descriptives)

---

## 1. Statistical Model & Hypotheses

Given observed non-negative integer counts $x = (x_1, \dots, x_K)$ across $K \ge 2$ categories of a single factor with total $N = \sum_{i=1}^K x_i \ge 1$, the Bayesian multinomial test compares one or more point null hypotheses against an unconstrained conjugate Dirichlet alternative (Chapter 05, Eq. `(2.1)`):

- **Null hypothesis $\mathcal{H}_0$:** $\theta = p_0$, where non-negative user weights $\theta_0 = (\theta_{0,1}, \dots, \theta_{0,K})$ with positive sum are automatically normalized to $p_{0,i} = \theta_{0,i} / \sum_{j=1}^K \theta_{0,j}$ (equal proportions $p_{0,i} = 1/K$ by default).
- **Alternative hypothesis $\mathcal{H}_1$:** $\theta \sim \mathrm{Dirichlet}(\alpha_1, \dots, \alpha_K)$ with positive concentration parameters $\alpha_i > 0$ (default $\alpha = \mathbf{1}_K$ uniform on the simplex).
- **Exact log-Bayes factor:** Evaluated cancellation-free in log-space via `jaspbayes_rs.multinomial_bf` (`@method:freq-multinomial-bf`, Eq. `(2.1)`), returning $\ln \mathrm{BF}_{10} = +\infty$ if any category satisfies $x_i > 0$ with $p_{0,i} = 0$.

---

## 2. QML Option Mapping & Defaults

`MultinomialTestBayesianOptions` maps QML camelCase keys (`extra="ignore"`), unwraps `{value, types}` envelopes, parses QML `Chi2TestTableView` payloads (`parse_table_widget`), and normalizes percentage CI fields in $(1, 100]$ via `normalize_ci_level`.

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `factor` | `factor` | `""` | Single nominal variable; must have $K \ge 2$ observed levels. |
| `count` | `count` | `""` | Optional single scale column of non-negative integer counts (each retained row must represent a unique level of `factor`). |
| `expectedCount` | `expected_count` | `""` | Optional single scale column of non-negative expected counts/weights; requires `count` to be assigned and overrides `testValues` (disabling `testValues` in QML). |
| `testValues`, `testValuesCustom` | `test_values`, `test_values_custom` | `"equal"`, `[]` | `"equal"` tests uniform $p_{0,i} = 1/K$ (labeled `"Multinomial"`). `"custom"` evaluates each hypothesis table row (up to 5 in QML `Chi2TestTableView`), labeled `H₀ (a)`, `H₀ (b)`, ...; an all-zero custom weight row falls back to uniform `[1, ..., 1]`. |
| `priorCounts` | `prior_counts` | `[]` | Dirichlet prior concentration vector $\alpha = (\alpha_1, \dots, \alpha_K)$ (QML `JASP.Integer`, `minimum: 1`; Python accepts positive finite floats). Defaults to $\alpha = \mathbf{1}_K$ when omitted or when length mismatches $K$. |
| `bayesFactorType` | `bayes_factor_type` | `"BF10"` | Display transform via `jasp_bayes.recode_bf`: `"BF10"`, `"BF01"`, or `"LogBF10"` (always two-sided column symbol). |
| `descriptivesTable`, `descriptivesTableCi`, `descriptivesTableCiLevel` | `descriptives_table*` | `False`, `False`, `0.95` | Emits `Descriptives` table with observed and expected values plus optional per-category intervals (`_multinom_ci_step`). |
| `descriptivesType` | `descriptives_type` | `"counts"` | `"counts"` or `"proportions"`, controlling the scale of both the `Descriptives` table and `Descriptives Plot`. |
| `descriptivesPlot`, `descriptivesPlotCiLevel` | `descriptives_plot*` | `False`, `0.95` | Horizontal bar plot of observed counts or proportions with error bars (`plot_category_bars`). |
| `plotWidth`, `plotHeight` | `plot_width`, `plot_height` | `480`, `320` | Plot dimensions in pixels (`[50, 4000]`). |

---

## 3. Data Preprocessing, Level Ordering, Guardrails & Caching

1. **Empty selection guard:** If `factor` is empty, emits an info callout (`hint`) and returns early.
2. **Expected-without-counts guard:** Raises `ValueError("Expected counts not supported without observed counts.")` if `expectedCount` is assigned while `count` is empty.
3. **Missing-value & numeric validation (`_prepare_multinomial_counts`):**
   - Rejects `±Inf` or negative finite values anywhere in `count` or `expectedCount` before filtering.
   - Drops rows listwise where `factor` is null or `count` / `expectedCount` is non-finite (`NaN`); raises `ValueError` if no valid rows remain.
   - When `count` is assigned, enforces that every retained row has a unique factor level, counts are non-negative integers with $\sum x_i > 0$ and $\max x_i \le 10^8$, and (when `expectedCount` is assigned) expected weights are finite, non-negative, and sum to $> 0$.
   - Requires $K \ge 2$ categories for `MultinomialTestBayesian`.
4. **Canonical level ordering & widget alignment:** Uses `series_factor_levels` (`pl.Enum` order preserved, numeric sorted numerically, booleans `["FALSE", "TRUE"]`, raw strings lexicographic). Aggregated counts, `expectedCount`, `testValuesCustom` rows, and `priorCounts` entries are automatically permuted by level name to match canonical `lvls` if their input ordering differs.
5. **Prior & custom-null validation:** Every entry in `testValuesCustom` must match length $K$ and be finite and $\ge 0$. When `priorCounts` is non-empty and its length equals $K$, every entry must be finite and $> 0$ (if `len(raw_vals) != K`, falls back silently to uniform $\alpha = \mathbf{1}_K$).
6. **Per-hypothesis CAS caching (`@jasp.step(cache="auto")`):** `_multinom_bayes_step` caches each `(counts_vec, h, alphas)` hypothesis evaluation independently, and `_multinom_ci_step` caches the per-category interval vector by `(counts_vec, ci_level, scale)`. Adding or editing one custom null hypothesis reuses cached results for all unchanged hypotheses.

---

## 4. Tables, Plots & Auxiliary Formulas

### Main Inference Table (`multinomial`, *Bayesian Multinomial Test*)
- **Columns:** `["", Levels, <BF symbol>]`, with one row per null hypothesis (`"Multinomial"`, display name of `expectedCount`, or `H₀ (a)`..`H₀ (e)`), `Levels = K`, and recoded Bayes factor via `recode_bf(bf10, bf_type, log_bf10=log_bf10)`. No footnotes are attached to the main table.

### Descriptives Table (`descriptives`, *Descriptives*)
- **Columns:** `[<factor>, Observed, Expected: <name>]` (or grouped under overtitle `"Expected"` when $\ge 2$ hypotheses are evaluated), plus optional `[Lower, Upper]` under overtitle `<pct>% Credible Interval`.
- **Expected values:** Derived from `multinomial_bf`'s normalized `expected_prop`: $E_i = N p_{0,i}$ under `"counts"` and $p_{0,i}$ under `"proportions"`.
- **Interval formula (`_multinom_ci_step`) & footnote:** Computes exact two-sided Clopper–Pearson intervals per category via `scipy.stats.binomtest(x_i, N).proportion_ci(ci_level, method="exact")`, scaled by $N$ under `"counts"` or $1$ under `"proportions"`:
```math
\mathrm{CI}_i = \left[
  I^{-1}\!\left(\frac{1 - c}{2};\, x_i,\, N - x_i + 1\right),\;
  I^{-1}\!\left(1 - \frac{1 - c}{2};\, x_i + 1,\, N - x_i\right)
\right] \times M,
\qquad
M = \begin{cases} N & \text{counts}, \\ 1 & \text{proportions}, \end{cases}
```
  with boundary endpoints $0$ when $x_i = 0$ and $1$ when $x_i = N$, and attaches the footnote *"Credible intervals are based on independent binomial distributions with flat priors."*

### Descriptives Plot (`plots/descriptives`, *Descriptives Plot*)
- Horizontal bar chart (`plot_category_bars`) ordered strictly by canonical `lvls`, displaying observed counts or proportions with error bars from `_multinom_ci_step` at `descriptivesPlotCiLevel`.

---

## 5. Known Differences vs. `jaspFrequencies` R

| Area | `jaspFrequencies` R | `jasp-frequencies` + `jaspBayesCore` |
|---|---|---|
| **Descriptives Table & Plot Intervals** | Computes Bayesian independent-binomial equal-tailed credible intervals from the flat-prior posterior $\mathrm{Beta}(x_i + 1, N - x_i + 1)$ (while `jaspBayesCore::multinomial_bf` itself returns marginal Dirichlet posteriors $\mathrm{Beta}(\alpha_i + x_i, \sum_{j \neq i}(\alpha_j + x_j))$, Chapter 05 Eq. `(2.2)`). | Shares `_multinom_ci_step` with classical `MultinomialTest`, emitting exact Clopper–Pearson bounds ($\mathrm{Beta}(x_i, N - x_i + 1)$ lower and $\mathrm{Beta}(x_i + 1, N - x_i)$ upper) scaled by $N$ or $1$. These intervals are slightly wider than $\mathrm{Beta}(x_i + 1, N - x_i + 1)$, notably giving exact `0` lower bound at $x_i = 0$ and exact `1` (or $N$) upper bound at $x_i = N$. |
| **Log-Space Precision & Extreme Cells** | Evaluates `lgamma` sums in R. | Evaluates Eq. `(2.1)` strictly in log-space inside `jaspBayesCore` (`max abs error 1.29e-13` vs. 35-digit `mpmath`), explicitly mapping any $x_i > 0$ with $p_{0,i} = 0$ to $\ln\mathrm{BF}_{10} = +\infty$. |
| **Custom Zero-Sum Nulls & Float Priors** | Expects positive custom null sums and integer QML prior counts. | Custom null rows summing to $0$ fall back to uniform `[1, ..., 1]`; Python accepts any positive finite floats in `priorCounts` and falls back to uniform $\mathbf{1}_K$ if `len(priorCounts) != K`. |
