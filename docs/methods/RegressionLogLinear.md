# Methods Card: Log-Linear Regression (`RegressionLogLinear`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, Poisson log-linear GLM estimation, sequential Type I analysis-of-deviance tables, and Wald coefficient inference in `jasp-frequencies` (`src/jasp_frequencies/loglinear.py`, `_common.py`) onto the shared frequentist engines in **`jasp-stats`** ([Chapter 03: Linear Models, GLMs, Mixed Models & Time Series](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)).

- **Analysis ID(s):** `RegressionLogLinear`
- **Source:** `python/modules/jasp-frequencies/src/jasp_frequencies/loglinear.py`, `python/modules/jasp-frequencies/src/jasp_frequencies/_common.py`
- **Core `jasp-stats` Engines:** `build_design_matrix`, `fit_glm_irls` (`family="poisson"`, `link="log"`), `vovk_sellke_mpr` — linked to [Chapter 03](../../../../packages/jasp-stats/docs/methods/03-linear-glm-lmm-timeseries.md)
- **Reference R Implementation:** `jaspFrequencies` (`RegressionLogLinear`), R `stats` (`glm(..., family = poisson())`, `anova.glm(..., test = "Chisq")`, `summary.glm`, `confint.default`)

---

## 1. Statistical Models, Test Statistics & Formulas

### 1.1 Poisson Log-Linear Model & Damped IRLS (`_fit_poisson_glm`)
Given categorical factors $F_1, \dots, F_m$ (each with $L_j \ge 2$ canonical levels) and non-negative cell counts $y_i$ (either supplied directly via `count` or aggregated across unique factor-level combinations when `count` is blank), `_loglin_fit_step` constructs an R-compatible treatment-coded design matrix $X$ (`jasp_stats.build_design_matrix(..., contrast="treatment", ref=0, intercept=True)`) and fits the canonical Poisson log-linear model via `jasp_stats.fit_glm_irls(..., family="poisson", link="log", max_iter=60, tol=1e-11, has_intercept=True)`:
```math
Y_i \sim \mathrm{Poisson}(\mu_i),
\qquad
\ln \mu_i = x_i^\top \beta,
\qquad
D = 2 \sum_{i=1}^n \left[y_i \ln\frac{y_i}{\hat{\mu}_i} - (y_i - \hat{\mu}_i)\right],
```
with fixed dispersion $\phi = 1$ and residual degrees of freedom $\mathrm{df}_{\mathrm{res}} = n - \mathrm{rank}(X)$.

### 1.2 Sequential Type I Analysis of Deviance (`anova`)
Starting from the intercept-only model `NULL` ($X_{\cdot, 0:1}$, residual deviance $D_0$, residual df $\mathrm{df}_0$), `_loglin_fit_step` sequentially fits nested submodels $X_{\cdot, 0:\mathrm{end}_k}$ adding each term $k$ in `model_terms` order:
```math
\Delta \mathrm{df}_k = \mathrm{df}_{k-1} - \mathrm{df}_k,
\qquad
\Delta D_k = \max\bigl(0,\; D_{k-1} - D_k\bigr),
\qquad
p_k = P\bigl(\chi^2_{\Delta \mathrm{df}_k} \ge \Delta D_k\bigr).
```
Residual deviances with $|D_{\mathrm{res}}| < 10^{-4}$ are snapped to `0.0` (matching saturated-model display). When $\Delta \mathrm{df}_k = 0$, $p_k$ is reported as `NaN`.

### 1.3 Wald Coefficient Estimates & Confidence Intervals (`coefficients`)
For the full model (last sequential fit), each design-matrix parameter $j$ receives MLE $\hat{\beta}_j$, Fisher-information standard error $\mathrm{SE}_j = \sqrt{[(X_{\mathrm{act}}^\top \mathrm{diag}(\hat{\mu}) X_{\mathrm{act}})^{-1}]_{jj}}$, Wald statistic, two-sided $p$ value, and symmetric normal Wald CI:
```math
Z_j = \frac{\hat{\beta}_j}{\mathrm{SE}_j},
\qquad
p_j = 2\Phi\bigl(-|Z_j|\bigr),
\qquad
\mathrm{CI}_j = \hat{\beta}_j \pm z_{(1 + L_{\mathrm{CI}})/2}\,\mathrm{SE}_j.
```
Optional Vovk–Sellke MPR (`vovk_sellke_mpr`) applies to both ANOVA $p$ values (excluding `NULL`) and coefficient $p$ values.

---

## 2. QML Option Mapping & Defaults

| QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `factors` | `factors` | `[]` | One or more categorical predictors ($\ge 2$ levels each). |
| `count` | `count` | `""` | Optional non-negative cell-count column; when empty, rows are aggregated into cell counts per unique observed factor combination. |
| `modelTerms` | `model_terms` | `[]` *(auto)* | Hierarchical list of model terms (`parse_model_terms`); defaults to the saturated model (all main effects and interactions up to order $m$). |
| `regressionCoefficientsEstimates` | `regression_coefficients_estimates` | `False` | Emits the full-model `coefficients` table. |
| `regressionCoefficientsCi`, `regressionCoefficientsCiLevel` | `regression_coefficients_ci`, `regression_coefficients_ci_level` | `False`, `0.95` | Appends symmetric normal Wald confidence bounds to `coefficients`. |
| `vovkSellke` | `vovk_sellke` | `False` | Appends `VS-MPR*` column to both `anova` and `coefficients` tables. |
| `plotWidth`, `plotHeight` | `plot_width`, `plot_height` | `480`, `320` | Declared options (classical Log-Linear Regression emits tables only). |

---

## 3. Data Preprocessing, Factor Ordering, Guardrails & Caching

1. **Strict completeness & domain guards (`_prepare_loglinear_data`):** Emits info callout `hint` if `factors` is empty. Raises `ValueError` if **any** factor contains missing values, if `count` contains missing, infinite, or negative values, if any factor has $< 2$ levels, or if no model terms remain.
2. **Strong hierarchical closure:** Every interaction term in `model_terms` is validated to ensure all non-empty lower-order subterms are also present; otherwise raises `ValueError`.
3. **Factor level ordering & contrast alignment:** Preserves canonical `series_factor_levels` order (`shift_ref_to_last = False`, so the first canonical level is the reference level under `contrast="treatment", ref=0`). Interaction parameter columns follow R `model.matrix` convention (first factor in the term varies fastest).
4. **D11 safety & caching:** `_loglin_fit_step(cache="auto")` accepts purely numeric integer factor indices, level counts, and term index lists—completely decoupled from display names, CI level, and `vovk_sellke`—so toggling `regression_coefficients_estimates`, `regression_coefficients_ci`, `regression_coefficients_ci_level`, or `vovk_sellke` reuses the cached GLM fits.

---

## 4. Output Tables, Plots & Footnotes

No plots are emitted.
- **Table `anova` (*ANOVA*):** Columns `[Term, df, Deviance, Residual df, Residual Deviance, p]` plus optional `[VS-MPR*]`. Row 0 is `"NULL"` (blank `df`, `Deviance`, `p`, `VS-MPR*`); interaction terms join decoded factor display names with `" ✻ "`.
- **Table `coefficients` (*Coefficients*):** Emitted when `regression_coefficients_estimates = True`; columns `[Parameter, Estimate, Standard Error, (optional Lower, Upper), Z, p, (optional VS-MPR*)]`. Parameters display as `"(Intercept)"` or `"<Factor> = <level>"` joined by `"*"`. Footnote notes the Vovk–Sellke MPR formula when enabled.

---

## 5. Known Differences vs. `jaspFrequencies` R & CRAN Packages

| Area | `jaspFrequencies` R (`stats::glm`, `stats::anova.glm`) | `jasp-frequencies` (`jasp-stats`) |
|---|---|---|
| **Confidence intervals** | Uses asymptotic normal Wald CIs (`confint.default` / `est ± z * se`) in `RegressionLogLinear`. | Matches `jaspFrequencies` R exactly (`est ± z_crit * se`). |
| **Unobserved cells when `count` is omitted** | `table()` / `as.data.frame()` constructs the full Cartesian table including zero-count cells across all factor-level combinations. | Aggregates only observed unique factor combinations into `counts_vec`; when all cells of the contingency table have at least 1 observation the results are identical, whereas structural/sampling zero cells are omitted unless provided explicitly via `count`. |
| **Missing values in factors** | `jaspFrequencies` drops rows with `NA` via `na.omit` before tabulating. | `_prepare_loglinear_data` explicitly raises `ValueError` if any selected factor or `count` column contains missing values. |
| **Tiny residual deviance rounding** | Saturated models may display numerical noise around $10^{-14}$ unless rounded by formatting. | Explicitly snaps residual deviance with $\lvert D_{\mathrm{res}} \rvert < 10^{-4}$ to `0.0` in the ANOVA table. |
