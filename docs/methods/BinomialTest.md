# Methods Card: Binomial Test (`BinomialTest`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, exact binomial hypothesis tests, Clopper–Pearson confidence intervals, Vovk–Sellke bounds, and Vega-Lite v6 descriptives plots in `jasp-frequencies` (`src/jasp_frequencies/binomial.py`, `_common.py`, `plots.py`) onto the shared frequentist engines in **`jasp-stats`** ([Chapter 01: Foundations, Moments, Quantiles & Normality](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)).

- **Analysis ID(s):** `BinomialTest`
- **Source:** `python/modules/jasp-frequencies/src/jasp_frequencies/binomial.py`, `python/modules/jasp-frequencies/src/jasp_frequencies/_common.py`, `python/modules/jasp-frequencies/src/jasp_frequencies/plots.py`
- **Core `jasp-stats` / `scipy.stats` Engines:** `scipy.stats.binomtest` (exact test & Clopper–Pearson CI), `vovk_sellke_mpr` (re-exported via `jasp_bayes`) — linked to [Chapter 01](../../../../packages/jasp-stats/docs/methods/01-foundations-moments-quantiles-normality.md)
- **Reference R Implementation:** `jaspFrequencies` (`BinomialTest`), R `stats` (`binom.test`)

---

## 1. Statistical Models, Test Statistics & Formulas

For each selected categorical variable and each observed factor level $l$, let $k$ be the count (or summed integer weight from `counts`) of observations in level $l$ out of $n$ total valid observations, with sample proportion $\hat{p} = k / n$. Under the binomial model $K \sim \mathrm{Binomial}(n, \theta)$, `_binom_test_step` tests $H_0: \theta = \theta_0$ against $H_1$ using `scipy.stats.binomtest(k, n, p=theta0, alternative=...)`:

```math
P(K = j \mid \theta_0) = \binom{n}{j}\theta_0^j(1 - \theta_0)^{n - j},
\qquad
p_{\mathrm{greater}} = \sum_{j = k}^{n} P(K = j \mid \theta_0),
\qquad
p_{\mathrm{less}} = \sum_{j = 0}^{k} P(K = j \mid \theta_0),
```
and for `"twoSided"`, the exact probability-ordered sum over all outcomes $j \in \lbrace 0, \dots, n \rbrace$ with $P(K = j \mid \theta_0) \le P(K = k \mid \theta_0)$ (matching R `stats::binom.test`).

### Clopper–Pearson Exact Confidence Intervals (`_binom_ci_step`)
Requested table CIs (`ci = True`) and descriptives-plot error bars (`descriptives_plot = True`) use exact Clopper–Pearson Beta-quantile intervals via `stats.binomtest(k, n, alternative=...).proportion_ci(confidence_level=L, method="exact")` ($\alpha = 1 - L$):
```math
\mathrm{CI}_{\mathrm{two\text{-}sided}} = \bigl[B_{\alpha/2}(k,\, n - k + 1),\; B_{1 - \alpha/2}(k + 1,\, n - k)\bigr],
```
with $B_{\alpha/2}(0, n + 1) = 0$ and $B_{1 - \alpha/2}(n + 1, 0) = 1$. One-sided table intervals use $[B_{\alpha}(k, n - k + 1), 1]$ for `"greater"` and $[0, B_{1 - \alpha}(k + 1, n - k)]$ for `"less"`. Descriptives-plot intervals always use the two-sided Clopper–Pearson CI at `descriptives_plot_ci_level`.

### Vovk–Sellke Maximum $p$ Ratio (`vovk_sellke = True`)
Evaluates $\mathrm{VS\text{-}MPR}(p) = 1 / (-e p \ln p)$ for $0 < p < e^{-1}$ and $1$ for $p \ge e^{-1}$.

---

## 2. QML Option Mapping & Defaults

`BinomialTestOptions` inherits `jasp.OptionsModel`, mapping camelCase QML option keys to snake_case Python attributes automatically.

| QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `variables` | `variables` | `[]` | Categorical variables (`max_levels=50`); each level of each variable is tested independently against `testValue`. |
| `counts` | `counts` | `""` | Optional non-negative integer frequency column summed per observed level. |
| `testValue` | `test_value` | `"0.5"` | Null proportion $\theta_0 \in [0, 1]$ parsed via `jasp.parse_formula_num` (supports fractions such as `"1/3"`). |
| `alternative` | `alternative` | `"twoSided"` | `"twoSided"`, `"greater"` ($\theta > \theta_0$), or `"less"` ($\theta < \theta_0$); governs exact $p$ value and table CI sidedness. |
| `ci`, `ciLevel` | `ci`, `ci_level` | `False`, `0.95` | Appends exact Clopper–Pearson lower/upper bounds for $\theta$ ($0 < L < 1$). |
| `vovkSellke` | `vovk_sellke` | `False` | Appends `VS-MPR*` column and Sellke–Bayarri–Berger (2001) footnote. |
| `descriptivesPlot`, `descriptivesPlotCiLevel` | `descriptives_plot`, `descriptives_plot_ci_level` | `False`, `0.95` | Emits one proportion + two-sided Clopper–Pearson CI error-bar chart per variable with dashed $\theta_0$ line. |
| `plotWidth`, `plotHeight` | `plot_width`, `plot_height` | `480`, `320` | Output plot dimensions (clamped to $[50, 4000]$). |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Empty & domain guards:** Emits info callout `hint` if `variables` is empty. Validates $\theta_0 \in [0, 1]$ and rejects incompatible boundary one-sided hypotheses (`test_val == 1.0` with `"greater"`, `test_val == 0.0` with `"less"`). Raises `ValueError` if a variable has no valid non-null levels or $n_{\mathrm{tot}} \le 0$.
2. **Counts validation (`_validate_binom_counts`):** When `counts` is supplied, raises `ValueError` on infinite, missing (`NaN`), negative, or non-integer values across the projected counts column before aggregating counts per non-null factor level.
3. **Factor level ordering (`series_factor_levels`):** Preserves Arrow `pl.Enum` dictionary order before any string conversion, sorts numeric columns numerically (stripping trailing `.0` on integer-valued floats via `format_level_value`), orders booleans as `["FALSE", "TRUE"]`, and preserves `jasp.factor_levels` order otherwise.
4. **D11 safety & caching:** Display labels decode via `data.display_name(var)` and plot IDs use `jasp.safe_slug_id`. Both `_binom_test_step(cache="auto")` and `_binom_ci_step(cache="auto")` are keyed on scalar integers `(counts, n_tot)` plus hypothesis/CI parameters, so adding variables or toggling display options reuses cached per-level results.

---

## 4. Output Tables, Plots & Footnotes

- **Table `binomial` (*Binomial Test*):** Columns `[Variable, Level, Counts, Total, Proportion, p]` plus optional `[VS-MPR*]` and `[Lower, Upper]` under overtitle `<ci>% CI for Proportion`. Footnotes document the null proportion (and directional alternative) and, when enabled, the Vovk–Sellke MPR definition.
- **Plots `plots/descriptives_<slug>` (*Descriptives Plot — `<var>`*):** Built by `plot_binom_descriptives` with `[0, 1]` y-axis domain, horizontal dashed reference rule at $\theta_0$, filled proportion markers, and two-sided Clopper–Pearson error bars ordered by canonical factor levels.

---

## 5. Known Differences vs. `jaspFrequencies` R & CRAN Packages

| Area | `jaspFrequencies` R (`stats::binom.test`) | `jasp-frequencies` (`scipy.stats.binomtest`) |
|---|---|---|
| **Exact two-sided $p$ value tie tolerance** | R `stats::binom.test` uses a relative tolerance `relErr = 1 + 1e-7` when deciding which tail outcomes have PMF $\le P(K = k)$. | `scipy.stats.binomtest` uses an exact machine-precision probability comparison; boundary ties near exact symmetry agree to $< 10^{-12}$ except at pathological floating-point boundaries. |
| **Counts column missing values** | R drops rows with missing values pairwise per variable before summing counts. | `_validate_binom_counts` checks the entire projected `counts` column for missing/non-integer values up front and raises `ValueError` if any entry in `counts` is missing. |
| **Confidence interval family** | `stats::binom.test` reports exact Clopper–Pearson intervals only. | Matches R exactly (Clopper–Pearson exact intervals only; Wilson/Jeffreys/Wald proportion CIs live in `jasp-classical-tests`). |
