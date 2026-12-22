# Methods Card: Bayesian A/B Test (`ABTestBayesian`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, preprocessing, deterministic quadrature engines, tables, plots, and footnotes in `jasp-frequencies` (`src/jasp_frequencies/{abtest.py, _common.py, plots.py}`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 05: Bayesian Frequency Tests, Log-Linear Models & A/B Testing](../../../../../tmp/jaspbayes-rs/docs/methods/05-frequencies.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `ABTestBayesian`
- **Source:** `python/modules/jasp-frequencies/src/jasp_frequencies/{abtest.py, _common.py, plots.py}`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`) — Chapter 05 Equations `(6.1)`–`(6.5)` (`@method:freq-abtest-bf`, `@method:freq-abtest-inner-beta`)
- **Shared Workflows:** `jasp-bayes` (`WORKFLOWS.md` Section 1)
- **Reference R Implementation:** `jaspFrequencies` + `abtest` (`abtest::ab_test`, Gronau, Raj K.N., & Wagenmakers, 2021)

---

## 1. Statistical Model & Hypotheses

Given two independent binomial groups $y_1 \sim \mathrm{Binomial}(n_1, p_1)$ (Group 1, control) and $y_2 \sim \mathrm{Binomial}(n_2, p_2)$ (Group 2, experimental), the Kass & Vaidyanathan (1992) / Gronau et al. (2021) logit-normal parameterization (Chapter 05, Eq. `(6.1)`) sets:

```math
\mathrm{logit}(p_1) = \beta - \tfrac{1}{2}\psi,
\qquad
\mathrm{logit}(p_2) = \beta + \tfrac{1}{2}\psi,
\qquad
\beta \sim \mathcal{N}(0, 1),
\qquad
\psi \sim \mathcal{N}(\mu_\psi, \sigma_\psi^2),
```

where positive log-odds ratio $\psi = \ln\frac{p_2/(1 - p_2)}{p_1/(1 - p_1)} > 0$ means Group 2 has a higher success rate than Group 1. Four hypotheses compete with user-specified prior model probabilities (default $[P(\mathcal{H}_0), P(\mathcal{H}_+), P(\mathcal{H}_-), P(\mathcal{H}_1)] = [0.5, 0.25, 0.25, 0.0]$):

- $\mathcal{H}_0: \psi = 0$ (`"Log odds ratio = 0"`),
- $\mathcal{H}_+: \psi > 0$ (`"Log odds ratio > 0"`),
- $\mathcal{H}_-: \psi < 0$ (`"Log odds ratio < 0"`),
- $\mathcal{H}_1: \psi \neq 0$ (`"Log odds ratio ≠ 0"`).

All marginal likelihoods, directional Bayes factors, and posterior probabilities are evaluated **deterministically** via `jaspbayes_rs.ab_test_bf` (`@method:freq-abtest-inner-beta`, `@method:freq-abtest-bf`, Eq. `(6.2)`–`(6.4)`), with 128-panel trapezoidal $\psi$ posterior moments and quantiles under $\mathcal{H}_1$ (Eq. `(6.5)`).

---

## 2. QML Option Mapping & Defaults

`ABTestBayesianOptions` maps QML camelCase keys (`extra="ignore"`) and unwraps single-variable envelopes via `coerce_single_str`.

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `y1`, `n1`, `y2`, `n2` | `y1`, `n1`, `y2`, `n2` | `""` each | Scale columns of successes and sample sizes for Group 1 and Group 2. The **last complete row** supplies headline counts; all complete rows supply the sequential trajectory. |
| `normalPriorMean`, `normalPriorSd` | `normal_prior_mean`, `normal_prior_sd` | `0.0`, `1.0` | Prior $\psi \sim \mathcal{N}(\mu_\psi, \sigma_\psi^2)$ ($\sigma_\psi > 0$); nuisance prior is fixed at $\beta \sim \mathcal{N}(0, 1)$. |
| `bayesFactorType` | `bayes_factor_type` | `"BF10"` | Display transform via `jasp_bayes.recode_bf`: `"BF10"`, `"BF01"`, or `"LogBF10"`. |
| `bayesFactorOrder` | `bayes_factor_order` | `"bestModelTop"` | `"bestModelTop"` sorts active models descending by `post_prob` and re-references BFs against row 0; `"nullModelTop"` keeps fixed order `[H0, H+, H-, H1]` relative to $\mathcal{H}_0$. |
| `priorModelProbability{Equal,Greater,Less,TwoSided}` | `prior_model_probability_*` | `0.5`, `0.25`, `0.25`, `0.0` | Prior model weights in $[0, 1]$ (renormalized to sum to $1$; hypotheses with weight $0$ are excluded from tables and sequential plots). |
| `descriptivesTable` | `descriptives_table` | `False` | Emits `Descriptives` table (`Counts`, `Total`, `Proportion`) for the final complete row. |
| `priorPosteriorPlot`, `priorPosteriorPlotType` | `prior_posterior_plot`, `prior_posterior_plot_type` | `False`, `"logOddsRatio"` | Deterministic prior and posterior density plot for `"logOddsRatio"`, `"oddsRatio"`, `"relativeRisk"`, `"absoluteRisk"`, or `"p1P2"`. |
| `priorPlot`, `priorPlotType` | `prior_plot`, `prior_plot_type` | `False`, `"logOddsRatio"` | Standalone prior density plot (rendered even before data variables are assigned) for `"logOddsRatio"`, `"oddsRatio"`, `"relativeRisk"`, `"absoluteRisk"`, `"p1P2"`, `"p1"`, or `"p2"`. *(See QML note in Section 5.)* |
| `bfSequentialPlot` | `bf_sequential_plot` | `False` | Sequential posterior probability trajectories across all complete rows (`_ab_seq_step`). |
| `bfRobustnessPlot`, `bfRobustnessPlotType`, `bfRobustnessPlotStepsPrior{Mean,Sd}`, `bfRobustnessPlot{Lower,Upper}Prior{Mean,Sd}` | `bf_robustness_plot*` | `False`, `"BF10"`, `5`, `5`, `-0.5`, `0.5`, `0.1`, `1.0` | 2D $(\mu_\psi, \sigma_\psi)$ robustness heatmap for `BF10`, `BF+0`, `BF-0`, `BF01`, `BF0+`, or `BF0-` (QML sets default `muLower = 0` for `BF+0` and `muUpper = 0` for `BF-0`). |
| `samples`, `setSeed`, `seed` | `samples`, `set_seed`, `seed` | `10000`, `False`, `1` | Accepted for QML compatibility; **unused** because both `jaspBayesCore` and all Python plots are 100% deterministic quadrature with zero RNG. |
| `plotWidth`, `plotHeight` | `plot_width`, `plot_height` | `480`, `320` | Plot dimensions in pixels (`[50, 4000]`). |

---

## 3. Data Preprocessing, Guardrails & Caching

1. **Empty input guard:** If any of `y1`, `n1`, `y2`, or `n2` is unassigned, emits an info callout (`hint`), still emits `plots/prior` if `priorPlot = True`, and returns early.
2. **Strict listwise finite filtering:** Converts all four columns via `series_to_numeric` and retains rows where all four values satisfy `np.isfinite`; raises `ValueError` if zero complete rows remain.
3. **Domain validation:** Requires $n_1 \ge 0$, $n_2 \ge 0$, $0 \le y_1 \le n_1$, and $0 \le y_2 \le n_2$ across all retained rows (zero-sample rows with $n_1 = 0$ and/or $n_2 = 0$ are explicitly supported), rounding numeric entries via `int(round(v))`.
4. **Prior & robustness range validation:** Requires finite strictly positive sum of the four prior model probabilities (auto-renormalized). When `bfRobustnessPlot = True`, requires `mu_lo < mu_hi` and `sg_lo < sg_hi` (`sg_lo > 0`, steps in `[3, 100]`).
5. **Deterministic CAS caching (`@jasp.step(cache="auto")`):** `_ab_fit_step`, `_ab_seq_step` (cooperative cancellation every 16 rows), `_ab_rob_step` (cancellation at every grid point), `_ab_prior_curve`, and `_ab_posterior_curves` are fully deterministic and content-addressed in CAS.

---

## 4. Tables, Plots & Auxiliary Formulas

### Main Inference Table (`ab_test`, *Bayesian A/B Test*)
- **Columns:** `[Models, P(M), P(M|data), <BF symbol>]`, including only hypotheses with positive prior probability.
- Under `bayesFactorOrder = "bestModelTop"`, rows sort descending by `P(M|data)` and re-reference in log-space ($\ln\mathrm{BF}_{k,\mathrm{best}} = \ln\mathrm{BF}_{k0} - \ln\mathrm{BF}_{\mathrm{best},0}$, `bf10 = safe_exp(...)`).
- **Footnote:** *"A positive log odds ratio means that the success rate in Group 2 is higher than in Group 1."*

### Descriptives Table (`descriptives`, *Descriptives*)
- **Columns:** `["", Counts, Total, Proportion]` for `"Group 1"` and `"Group 2"` using the final complete row (`Proportion = NaN` if $n_g = 0$).

### Deterministic Prior & Posterior Plot Kernels (Zero MCMC)
- **Prior plots (`_ab_prior_curve_impl`, `plots/prior`):**
  - `logOddsRatio`: Exact $\mathcal{N}(\mu_\psi, \sigma_\psi^2)$ on 250 points over $\mu_\psi \pm 3.5\sigma_\psi$.
  - `oddsRatio`: Exact log-normal density $\phi((\ln x - \mu_\psi)/\sigma_\psi) / (\sigma_\psi x)$ on $[\max(10^{-4}, e^{\mu_\psi - 2.5\sigma_\psi}), \min(100, e^{\mu_\psi + 2.5\sigma_\psi})]$.
  - `p1`, `p2`, `p1P2`: Exact marginal logit-normal density for $\eta_g \sim \mathcal{N}(\mp \frac{1}{2}\mu_\psi, 1 + \frac{1}{4}\sigma_\psi^2)$ with Jacobian $1 / (p(1 - p))$ on $[0.002, 0.998]$.
  - `relativeRisk` ($p_2 / p_1$) & `absoluteRisk` ($p_2 - p_1$): Deterministic $51 \times 51$ Gauss–Hermite product quadrature (`_ab_prior_quad_grid`) smoothed via `scipy.stats.gaussian_kde(..., weights=w)`.
- **Prior and Posterior plots (`_ab_posterior_curves`, `plots/prior_posterior`):**
  - `logOddsRatio` & `oddsRatio`: 1D marginalization `_ab_exact_logor_posterior` over $\beta \in [-8, 8]$ (201-point trapezoid, normalized over 301 $\psi$ points; multiplied by $1/x$ for `oddsRatio`). Median and 95% CrI come from `ab_test_bf` (Chapter 05, Eq. `(6.5)`, exponentiated for `oddsRatio`); `plot_prior_posterior_at` always passes two-sided `bf10` (`show_pizza = True`, `show_cri = True`, `show_savage_dickey = (type == "logOddsRatio")`).
  - `p1P2`, `relativeRisk`, `absoluteRisk`: Deterministic 2D Laplace-centered quadrature (`_ab_posterior_quad_grid`): finds joint MAP $(\hat{\beta}, \hat{\psi})$ via `trust-ncg` (BFGS fallback), evaluates a $71 \times 71$ Cholesky-transformed grid on $[-5.5, 5.5]^2$ (5,041 normalized posterior weights), and computes weighted CDF quantiles (`_weighted_quantile`) and weighted Gaussian KDEs (`bw_method = 0.15`; evaluated on $\ln(p_2/p_1)$ with Jacobian $1/x$ for `relativeRisk`).
- **Sequential & Robustness plots (`plots/sequential`, `plots/robustness`):**
  - Sequential plot (`plot_sequential_probs`) graphs `P(M|data)` for all active hypotheses against cumulative $n_1 + n_2$, anchored at step `0` to prior probabilities.
  - Robustness check (`plot_ab_robustness_heatmap` via `jg.heatmap`) renders a `redblue` $\log_{10}(\mathrm{BF})$ heatmap centered at `1.0` over the `mu_steps` $\times$ `sg_steps` grid, displaying numeric cell annotations whenever both dimensions are $\le 10$.

---

## 5. Known Differences vs. `jaspFrequencies` R & `abtest`

| Area | `jaspFrequencies` R + `abtest` | `jasp-frequencies` + `jaspBayesCore` |
|---|---|---|
| **Marginal Likelihood & BF Engine** | Importance / bridge sampling (`abtest::ab_test`) with Monte Carlo error controlled by `samples` and `seed`; can struggle on extreme opposing tails. | Deterministic nested Newton–Laplace / Euler–Maclaurin + split-at-zero parallel GK15 quadrature (Chapter 05, Eq. `(6.2)`–`(6.4)`), accurate to 13–15 digits even on $(10/1000, 990/1000)$ (`max error 2.86e-13`) and supporting zero-sample groups ($n_g = 0$). `samples`, `setSeed`, and `seed` have no effect. |
| **Posterior Summaries of $\psi$** | Empirical quantiles from importance-resampled posterior draws. | Deterministic 128-panel trapezoidal grid (Eq. `(6.5)`): mean and SD accurate to $\le 5.3 \times 10^{-15}$; 95% CrI endpoints exhibit a predictable deterministic $O(\Delta x^2) \approx 3\text{–}4 \times 10^{-3}$ outward widening relative to exact continuous inversion. |
| **Prior & Posterior Plot Curves** | Density estimates from `abtest` posterior samples. | Fully deterministic analytical / 1D trapezoidal (`logOddsRatio`, `oddsRatio`) and 5,041-point 2D Laplace-Cholesky quadrature (`p1P2`, `relativeRisk`, `absoluteRisk`). |
| **Sequential & Robustness Visuals** | `abtest::plot_sequential` adds prior/posterior probability wheels; `abtest::plot_robustness` plots contour/tile panels. | `plots/sequential` renders multi-series posterior probability curves without probability wheels; `plots/robustness` renders an annotated $\log_{10}(\mathrm{BF})$ `jg.heatmap` (annotations auto-enabled for grids $\le 10 \times 10$). |
| **QML `priorPlotType` Dropdown** | Exposes both `"p1"` and `"p2"`. | `ABTestBayesian.qml` inadvertently lists `{ value: "p1", label: "p1" }` twice (omitting `"p2"` from the UI dropdown, although Python implements `"p2"` fully). |
