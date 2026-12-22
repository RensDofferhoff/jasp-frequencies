# Methods Card: Bayesian Log-Linear Regression (`RegressionLogLinearBayesian`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, preprocessing, contrast coding, RJMCMC settings, tables, and footnotes in `jasp-frequencies` (`src/jasp_frequencies/{loglinear.py, _common.py}`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 05: Bayesian Frequency Tests, Log-Linear Models & A/B Testing](../../../../../tmp/jaspbayes-rs/docs/methods/05-frequencies.md) and [Chapter 07: BMA & Posterior Summarization](../../../../../tmp/jaspbayes-rs/docs/methods/07-bma-posteriors.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `RegressionLogLinearBayesian`
- **Source:** `python/modules/jasp-frequencies/src/jasp_frequencies/{loglinear.py, _common.py}`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`) — Chapter 05 Equations `(5.1)`–`(5.6)` (`@method:freq-loglinear-bf`, `@method:freq-loglinear-map`, `@method:freq-loglinear-hierarchy`, `@method:freq-loglinear-iwls-mh`) and Chapter 07 Equations `(5.1)`–`(5.2)` (`@method:post-hpd-interval`)
- **Shared Workflows:** `jasp-bayes` (`WORKFLOWS.md` Section 1)
- **Reference R Implementation:** `jaspFrequencies` + `conting` (`conting::bcct`, `conting::sub_model`, Overstall & King, 2014) + `coda 0.19.4.1` (`HPDinterval`)

---

## 1. Statistical Model, Prior Hierarchy & RJMCMC

Cross-classified cell counts $y_1, \dots, y_n \ge 0$ over two or more categorical factors (each with $L_f \ge 2$ levels) are modeled by a hierarchical Poisson log-linear regression using sum-to-zero (`contr.sum`) contrasts ($L_f - 1$ columns per factor, with the last level coded $-1$; Chapter 05, Eq. `(5.1)`):

```math
y_i \stackrel{\text{ind}}{\sim} \mathrm{Poisson}(\mu_i),
\qquad
\ln \mu_i = (X_m \beta)_i,
\qquad
p(\beta_0) \propto 1,
\qquad
\beta_{-0} \mid \sigma, m \sim \mathcal{N}\!\bigl(\mathbf{0},\, \sigma I_{P,m}^{-1}\bigr),
```

where $I_P = \frac{1}{n} X^\top X$ (intercept row and column zeroed). `RegressionLogLinearBayesian` always dispatches to `jaspbayes_rs.loglinear_bf` with the **Sabanés Bové & Held (`prior = "SBH"`)** hyperprior $p(\sigma) \propto \sigma^{-a/2 - 1} \exp(-b/(2\sigma))$ (`priorShape` $= a$, `priorScale` $= b \ge 0$; default $a = -1, b = 0$). *(While `jaspBayesCore` also implements fixed-scale `UIP`, this analysis always uses `SBH`, matching `jaspFrequencies`.)*

Model search runs hierarchical reversible-jump MCMC (`null_move_prob = 0.5`) keeping all main effects ($|t| = 1$) in every model and adding/dropping higher-order interactions under strong marginality (Eq. `(5.3)`), combining full-model damped Newton–Raphson MAP weights (Eq. `(5.2)`), within-model IWLS Metropolis–Hastings steps with exact unclamped Poisson likelihood (Eq. `(5.4)`), Forster–Gill–Overstall SWIP reversible-jump proposals, and conjugate Inverse-Gamma Gibbs updates for $\sigma$ (Eq. `(5.5)`).

---

## 2. QML Option Mapping & Defaults

`RegressionLogLinearBayesianOptions` binds QML camelCase keys (`extra="ignore"`), unwraps `{value, types}` envelopes, and normalizes percentage CI inputs in $(1, 100]$.

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `count` | `count` | `""` | Optional single scale column of finite non-negative cell counts; when omitted, raw rows are aggregated into cell counts per observed factor combination. |
| `factors` | `factors` | `[]` | Two or more nominal factors (`len(factors) >= 2` required). |
| `modelTerms` | `model_terms` | `[]` *(auto)* | List of `{components}` terms defining the maximal hierarchical model; when omitted, `parse_model_terms` builds the saturated model (all main effects and interactions up to full order). |
| `bayesFactorType` | `bayes_factor_type` | `"BF10"` | Display transform via `jasp_bayes.recode_bf`: `"BF10"`, `"BF01"`, or `"LogBF10"`. |
| `priorShape`, `priorScale` | `prior_shape`, `prior_scale` | `-1.0`, `0.0` | SBH hyperprior parameters $a \ge -1$ and $b \ge 0$ (Chapter 05, Eq. `(5.1)`, `(5.5)`). |
| `modelCutOffBestDisplayed` | `model_cut_off_best_displayed` | `2` | Maximum number of top posterior-ranked models displayed in `Model Comparison` (`[2, 10000]`). |
| `modelCutOffPosteriorProbability` | `model_cut_off_posterior_probability` | `0.1` | Inclusion-probability threshold (`[0.0, 0.5]`) filtering non-intercept rows in `Posterior Summary Statistics` (intercept is always shown). |
| `regressionCoefficientsEstimates`, `regressionCoefficientsCi`, `regressionCoefficientsCiLevel` | `regression_coefficients_estimates`, `regression_coefficients_ci*` | `False`, `False`, `0.95` | Emits `Posterior Summary Statistics` (conditional-on-inclusion mean, sample variance, and optional Chen–Shao HPD credible interval). |
| `regressionCoefficientsSubmodel`, `regressionCoefficientsSubmodelNo`, `regressionCoefficientsSubmodelCi`, `regressionCoefficientsSubmodelCiLevel` | `regression_coefficients_submodel*` | `False`, `1`, `False`, `0.95` | Emits `Posterior Summary Statistics For Submodel <k>` for the rank $k$ visited model (`[1, 10000]`) with optional HPD credible interval. |
| `samplingMethod`, `samplingMethodManualSamples` | `sampling_method`, `sampling_method_manual_samples` | `"auto"`, `10000` | `"auto"` runs **`2000`** total RJMCMC iterations; `"manual"` runs **`2000 + samplingMethodManualSamples`** (default `12000`). Burn-in is always `int(0.2 * n_samples)` (20%). |
| `setSeed`, `seed` | `set_seed`, `seed` | `False`, `1` | RNG seed (`StdRng`); effective seed is `seed` when `setSeed = True`, else **`1`**. |
| `plotWidth`, `plotHeight` | `plot_width`, `plot_height` | `480`, `320` | Accepted for schema compatibility (no plots are emitted). |

---

## 3. Data Preprocessing, Level Ordering, Guardrails & Caching

1. **Minimum factors guard:** If `len(factors) < 2`, emits an info callout (`hint`) and returns early.
2. **Strict no-missing-values rule (`_prepare_loglinear_data`):** Unlike contingency tables or multinomial tests, missing values are **not dropped** — any `None` in any factor or `NaN` in `count` immediately raises `ValueError`. Also rejects `±Inf` or negative `count`, empty datasets, and any factor with fewer than 2 observed levels.
3. **Canonical level ordering & sum-to-zero reference:** Uses `series_factor_levels` (`shift_ref_to_last = False`), preserving Arrow `pl.Enum` order (numeric order for numeric factors; `["FALSE", "TRUE"]` for booleans; lexicographic for raw strings). Under `contr.sum`, the **last** canonical level is the omitted reference level (`-1`) and contrast coefficients correspond to levels `0 .. L - 2`.
4. **Raw-row aggregation when `count` is omitted:** Counts are tallied per **observed** combination of factor levels sorted by level-index tuples (unobserved zero-count structural cells are not padded). Requires `len(term_indices) > 1` when `count` is omitted.
5. **Marginality & SBH propriety guards:**
   - Every interaction in `modelTerms` requires all lower-order main effects and sub-interactions to be present; otherwise raises `ValueError`.
   - When `priorScale == 0`, `jaspBayesCore` enforces $d_{\min} + a > 0$ where $d_{\min} = \sum_{|t|=1} (L_t - 1)$ (Eq. `(5.1)`), cleanly rejecting improper SBH specifications upfront.
6. **Conditional CAS caching & dual-CI rerun:**
   - `_bloglin_bf_step` (`@jasp.step(cache="always")`) is invoked **only when `setSeed = True`**; when `setSeed = False`, `_bloglin_bf_impl` runs directly with `seed_val = 1` without CAS caching.
   - Because `jaspbayes_rs.loglinear_bf` computes HPD intervals inside Rust at a single `ci_level` and does not return raw draws, enabling both `regressionCoefficientsCi` and `regressionCoefficientsSubmodelCi` at **different** credible levels (`abs(sub_ci - primary_ci) > 1e-9`) executes a second identical-seed `loglinear_bf` call at `sub_ci`.

---

## 4. Tables, Footnotes & Posterior Summaries

### 1. Model Comparison (`model_comparison`, *Model Comparison*)
- **Columns:** `["", Models, P(M|data), <BF symbol>]`, displaying the top `min(total_models_visited, modelCutOffBestDisplayed)` models ranked descending by empirical post-burn-in visit frequency $P(m \mid y) = n_m / N_{\mathrm{kept}}$ (Chapter 05, Eq. `(5.6)`).
- Relative Bayes factor against the top-ranked model is $\mathrm{BF}_{m, m^{\ast}} = P(m \mid y) / \max_{m'} P(m' \mid y)$, transformed via `recode_bf(bf10, bf_type)` (row 1 reports `1.0` under `BF10`/`BF01` and `0.0` under `LogBF10`). Interaction terms join with `" ✻ "`.
- **Footnote:** *"Total number of models visited = `<n_visited>`"*.

### 2. Posterior Summary Statistics (`posterior_summary`, *Posterior Summary Statistics*)
- **Columns:** `["", P(incl|data), Mean, Variance]` plus optional `[Lower, Upper]` under overtitle `<pct>% Credible intervals`.
- Retains `(Intercept)` unconditionally and all non-intercept coefficients with `P(incl|data) >= modelCutOffPosteriorProbability`.
- Reports marginal inclusion probability, conditional-on-inclusion posterior mean and sample variance ($n_{\mathrm{active}} - 1$ denominator; `NaN` when $n_{\mathrm{active}} < 2$), and Chen–Shao (1999) shortest HPD interval (`hpd_interval_sorted`, Chapter 07 Eq. `(5.1)`–`(5.2)`). Parameter labels format as `(Intercept)` or `Factor1 = Level1*Factor2 = Level2`.

### 3. Submodel Summary (`submodel_summary`, *Posterior Summary Statistics For Submodel `<k>`*)
- Validates `1 <= sub_no <= len(submodels)` and `n_draws >= 2` (raising `ValueError` if out of range or visited too rarely after burn-in).
- **Columns:** `["", Mean, Variance]` plus optional `[Lower, Upper]` under overtitle `<pct:.0f>% Credible intervals` (integer-rounded percentage label).
- **Footnotes:** *"Model formula: `<terms>`"* and *"Posterior model probability = `<prob:.3f>`"*.

---

## 5. Known Differences vs. `jaspFrequencies` R & `conting`

| Area | `jaspFrequencies` R + `conting` | `jasp-frequencies` + `jaspBayesCore` |
|---|---|---|
| **Within-Model IWLS-MH Exactness** | `conting::bcct` proposes from IWLS approximations during RJMCMC. | Clamps $\eta \in [-25, 25]$ strictly inside the Gaussian IWLS proposal while always evaluating the Metropolis–Hastings target ratio with the exact unclamped Poisson log-likelihood (Chapter 05, Eq. `(5.4)`), preserving exact detailed balance. |
| **Unobserved Zero Cells without `count`** | `jaspFrequencies` R tabulates raw data via `table()` / `as.data.frame()`, retaining zero-count structural cells across the full Cartesian factor product. | `_prepare_loglinear_data` aggregates only observed factor combinations when `count` is omitted, omitting unobserved zero-count cells (supply an explicit `count` column containing `0` rows to include structural zeros). |
| **HPD Half-Integer Rounding** | Uses `coda 0.19.4.1` (`HPDinterval`) with R IEC 60559 round-half-to-even for $c \cdot n$. | Uses Rust `f64::round()` (round-half-away-from-zero, Chapter 07 Eq. `(5.1)`–`(5.2)`), matching `coda` to `0.00` on integer and even-plus-half $c \cdot n$ and differing by at most 1 order statistic on odd-plus-half products. |
| **Submodel Posterior Predictive $p$ Value** | `conting::sub_model` computes and reports the posterior predictive Pearson $\chi^2$ Bayesian $p$ value. | `jaspBayesCore` computes `bayesian_p_value` (Chapter 05, Eq. `(5.6)`), but `RegressionLogLinearBayesian` does not currently display it in the submodel table or footnotes. |
| **Missing Values & Default Seeding** | Listwise filters or handles NAs in R; uses session RNG when `setSeed = FALSE`. | Rejects any missing value in `factors` or `count` with `ValueError`; uses deterministic `seed = 1` when `setSeed = False` (direct uncached dispatch) and `@jasp.step(cache="always")` when `setSeed = True`. |
