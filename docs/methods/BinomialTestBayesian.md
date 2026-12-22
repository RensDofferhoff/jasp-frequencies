# Methods Card: Bayesian Binomial Test (`BinomialTestBayesian`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, preprocessing, missing-value handling, tables, plots, and footnotes in `jasp-frequencies` (`src/jasp_frequencies/{binomial.py, _common.py, plots.py}`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 05: Bayesian Frequency Tests, Log-Linear Models & A/B Testing](../../../../../tmp/jaspbayes-rs/docs/methods/05-frequencies.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `BinomialTestBayesian`
- **Source:** `python/modules/jasp-frequencies/src/jasp_frequencies/{binomial.py, _common.py, plots.py}`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`) — Chapter 05 Equations `(0.1)`–`(0.2)`, `(1.1)`–`(1.4)` (`@method:freq-binomial-bf`, `@method:freq-binomial-sequential`)
- **Shared Workflows:** `jasp-bayes` (`WORKFLOWS.md` Sections 1, 3)
- **Reference R Implementation:** `jaspFrequencies` (Bayesian Binomial Test) + `stats::binom.test` (exact Clopper–Pearson interval in Descriptives Plot)

---

## 1. Statistical Model & Hypotheses

Each selected categorical variable is evaluated level-by-level: for every observed level $\ell$, the observed success count $k_\ell$ against all other levels combined out of $n_{\mathrm{tot}}$ valid observations is modeled as $k_\ell \sim \mathrm{Binomial}(n_{\mathrm{tot}}, \theta)$ (so variables with more than 2 levels emit one test row per level). Under the conjugate Beta prior $\theta \mid \mathcal{H}_1 \sim \mathrm{Beta}(a, b)$ ($a, b > 0$, default $a = b = 1$) against point null $\mathcal{H}_0: \theta = \theta_0 \in [0, 1]$, the posterior under $\mathcal{H}_1$ is $\theta \mid k_\ell, \mathcal{H}_1 \sim \mathrm{Beta}(a + k_\ell, b + n_{\mathrm{tot}} - k_\ell)$ (Chapter 05, Eq. `(1.1)`):

- `twoSided` ($\mathcal{H}_1: \theta \neq \theta_0$): Exact log-space Beta-Binomial Bayes factor (Eq. `(1.1)`).
- `greater` ($\mathcal{H}_+: \theta > \theta_0$, requiring $\theta_0 < 1$) and `less` ($\mathcal{H}_-: \theta < \theta_0$, requiring $\theta_0 > 0$): Encompassing-prior directional Bayes factors and truncated Beta posterior summaries evaluated strictly in log-space via `log_pbeta_pair` and `inv_log_beta_cdf` (Eq. `(0.2)`, `(1.2)`–`(1.3)`).
- **Sequential trajectory:** Evaluates all prefixes $m = 1, \dots, n_{\mathrm{tot}}$ in parallel via $O(N)$ cumulative success counts (`binomial_sequential`, Eq. `(1.4)`).

---

## 2. QML Option Mapping & Defaults

`BinomialTestBayesianOptions` maps QML camelCase keys (`extra="ignore"`), unwraps `{value, types}` envelopes, and auto-divides percentage CI inputs in $(1, 100]$ by $100$.

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `variables` | `variables` | `[]` | One or more nominal variables (QML `maxLevels: 50`); each observed level of each variable is tested independently against all other levels. |
| `counts` | `counts` | `""` | Optional single scale column of non-negative integer frequency weights. |
| `testValue` | `test_value` | `"0.5"` | Null proportion $\theta_0 \in [0, 1]$ parsed from QML `FormulaField` via `jasp.parse_formula_num` (raw text retained for footnote). |
| `alternative` | `alternative` | `"twoSided"` | `"twoSided"`, `"greater"`, or `"less"`; normalized via `jasp_bayes.normalize_hypothesis` for `binomial_bf` and `binomial_sequential`. |
| `priorA`, `priorB` | `prior_a`, `prior_b` | `"1"`, `"1"` | Beta prior shapes $a, b > 0$ parsed from QML `FormulaField` (QML range `(0, 10000)`; Python accepts any positive finite float). |
| `bayesFactorType` | `bayes_factor_type` | `"BF10"` | Display transform via `jasp_bayes.recode_bf`: `"BF10"`, `"BF01"`, or `"LogBF10"`. |
| `priorPosteriorPlot`, `priorPosteriorPlotAdditionalInfo` | `prior_posterior_plot`, `prior_posterior_plot_additional_info` | `False`, `True` | Per-(variable, level) Prior and Posterior density plot (`_binom_bayes_pp_data` + `plot_prior_posterior_at`); `AdditionalInfo` toggles BF pizza wheel/header and 95% CrI bar (CrI level fixed at `0.95`). |
| `bfSequentialPlot` | `bf_sequential_plot` | `False` | Per-(variable, level) sequential BF plot via `jaspbayes_rs.binomial_sequential` + `jasp_bayes.build_sequential_chart` (`show_pizza = True`). |
| `descriptivesPlot`, `descriptivesPlotCiLevel` | `descriptives_plot`, `descriptives_plot_ci_level` | `False`, `0.95` | Per-variable proportion plot with two-sided error bars and dashed reference rule at $\theta_0$ (`_binom_ci_step` + `plot_binom_descriptives`). |
| `plotWidth`, `plotHeight` | `plot_width`, `plot_height` | `480`, `320` | Plot dimensions in pixels (`[50, 4000]`). |

---

## 3. Data Preprocessing, Level Ordering, Guardrails & Caching

1. **Empty selection guard:** If `variables` is empty, emits an info callout (`hint`) and returns early.
2. **Parameter validation (`_validate_binom_inputs`):** Rejects non-finite `testValue` or values outside $[0, 1]$, rejects `testValue == 1` under `greater` and `testValue == 0` under `less`, and rejects non-finite or $\le 0$ values for `priorA` or `priorB`.
3. **Counts validation (`_validate_binom_counts`):** When `counts` is assigned, inspects the full column upfront and raises `ValueError` on any `±Inf`, `NaN`/missing, negative, or non-integer value. For each variable, only rows with a non-null factor label contribute to `counts_by_lvl` and `n_tot` (requiring `n_tot > 0`). When `bfSequentialPlot = True` with `counts`, rows are expanded by repeating each non-null label `c_val` times in dataset row order.
4. **Per-variable missing values & level ordering:** Missing (`None`) factor entries are excluded per variable (raising `ValueError` if no valid levels or observations remain). Canonical level ordering uses `series_factor_levels`: preserves Arrow `pl.Enum` category order, sorts numeric columns numerically, orders booleans as `["FALSE", "TRUE"]`, and sorts raw strings lexicographically.
5. **D11-safe rendering:** Display labels decode via `data.display_name(var)` (and `jg.decode_label` in plots); plot node IDs sanitize via `clean_id`.
6. **Per-level CAS caching (`@jasp.step(cache="auto")`):** `_binom_bayes_step`, `_binom_bayes_seq_step`, `_binom_bayes_pp_data`, and `_binom_ci_step` execute inside the per-(variable, level) loop on primitive scalar counts or the per-level Boolean list `is_level`. Adding a variable or toggling a plot reuses cached results for all unchanged levels.

---

## 4. Tables, Plots & Auxiliary Formulas

### Main Inference Table (`binomial`, *Bayesian Binomial Test*)
- **Columns:** `[Variable, Level, Counts, Total, Proportion, <BF symbol>]`, where `<BF symbol>` follows `jasp_bayes.bf_header(bf_type, alternative)` (`BF₁₀`, `BF₊₀`, `BF₋₀`, `BF₀₁`, `log(BF₁₀)`, etc.).
- **Footnote:** Single footnote combining the test direction (citing raw `testValue` expression) and prior specification: *"The shape of the prior distribution under the alternative hypothesis is specified by Beta(`<priorA>`, `<priorB>`)."*

### Prior and Posterior Plot (`plots/prior_post_<idx>_<var>_<lv>`)
- Raises `ValueError("The Bayes factor cannot be computed.")` if `log_bf10` is `NaN`.
- Evaluates 600-point Beta densities on $[0, 1]$ when $a = b = 1$ and $[0.001, 0.999]$ otherwise (clamping infinite endpoint densities when $a < 1$ or $b < 1$ to `0.0`). For `greater` and `less`, truncated prior and posterior densities (and Savage–Dickey ordinates $p_0, q_0$ at $\theta_0$) are normalized in log-space via `scipy.stats.beta.logsf` / `logcdf`:
```math
f_{\mathrm{trunc}}(\theta) = \exp\!\bigl(\ln f_{\mathrm{Beta}}(\theta; \alpha, \beta) - \ln P_{\mathrm{tail}}(\theta_0; \alpha, \beta)\bigr),
\qquad
\theta \in \mathcal{H}_{\pm}.
```
- The displayed posterior median and equal-tailed 95% credible interval come directly from `jaspbayes_rs.binomial_bf` (Chapter 05, Eq. `(1.3)`).

### Sequential Analysis Plot (`plots/sequential_<idx>_<var>_<lv>`)
- Dispatches `is_level` to `jaspbayes_rs.binomial_sequential` (Eq. `(1.4)`) and renders via `jasp_bayes.build_sequential_chart(..., show_pizza=True)`.
- Raises `ValueError` if any trajectory step produces a `NaN` `log_bf10` or infinite `bf10` (e.g., $\theta_0 \in \lbrace 0, 1\rbrace$ once an opposing outcome arrives).

### Descriptives Plot (`plots/descriptives_<idx>_<var>`)
- Renders sample proportions $\hat{p}_\ell = k_\ell / n_{\mathrm{tot}}$ with a dashed horizontal reference line at $\theta_0$ and two-sided error bars computed by `_binom_ci_step` via exact Clopper–Pearson inversion (`scipy.stats.binomtest(k, n, alternative="two-sided").proportion_ci(descriptivesPlotCiLevel, method="exact")`).

---

## 5. Known Differences vs. `jaspFrequencies` R

| Area | `jaspFrequencies` R | `jasp-frequencies` + `jaspBayesCore` |
|---|---|---|
| **Opposing-Tail Directional BFs & Truncated Summaries** | Linear-space `pbeta` calls underflow to `0` on extreme opposing data (e.g., $1400/1500$ testing $\theta < 0.5$). | Strictly log-space `log_pbeta_pair` and `inv_log_beta_cdf` (Chapter 05, Eq. `(0.2)`, `(1.2)`–`(1.3)`), yielding finite log-BFs and truncated posterior summaries to $10^{-11}\text{–}10^{-15}$ even at $n = 100{,}000$. |
| **Prior & Posterior Plot Extreme Tails** | Evaluates truncated densities in R on a fixed grid. | Main table BF, median, and 95% CrI use underflow-free `jaspBayesCore`, while the 600-point plot curve (`_binom_bayes_pp_data`) uses `scipy.stats.beta.logsf`/`logcdf` and can underflow to `0` if $\ln P_{\mathrm{tail}}$ falls below SciPy's precision floor. |
| **Descriptives Plot Interval** | QML labels the control *"Credible interval"* and plots posterior credible bounds. | QML retains the *"Credible interval"* label, but Python shares `_binom_ci_step` with classical `BinomialTest`, plotting exact two-sided Clopper–Pearson intervals ($\mathrm{Beta}(k, n - k + 1)$ lower, $\mathrm{Beta}(k + 1, n - k)$ upper) rather than $\mathrm{Beta}(a + k, b + n - k)$ quantiles. |
| **Sequential Plot with `counts`** | Requires individual-level observations for meaningful arrival ordering. | Expands integer `counts` into repeated Bernoulli trials in dataset row order, enabling sequential trajectories (order reflects row aggregation) and raising an explicit error if any step hits `Inf` or `NaN`. |
