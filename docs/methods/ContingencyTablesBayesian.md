# Methods Card: Bayesian Contingency Tables (`ContingencyTablesBayesian`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, preprocessing, strata construction, tables, plots, and footnotes in `jasp-frequencies` (`src/jasp_frequencies/{contingency.py, _common.py, plots.py}`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 05: Bayesian Frequency Tests, Log-Linear Models & A/B Testing](../../../../../tmp/jaspbayes-rs/docs/methods/05-frequencies.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis ID:** `ContingencyTablesBayesian`
- **Source:** `python/modules/jasp-frequencies/src/jasp_frequencies/{contingency.py, _common.py, plots.py}`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`) — Chapter 05 Equations `(0.1)`–`(0.2)`, `(3.1)`–`(3.7)` (`@method:freq-contingency-bf`, `@method:freq-contingency-one-sided-or`, `@method:freq-contingency-lor-summary`)
- **Shared Workflows:** `jasp-bayes` (`WORKFLOWS.md` Section 1)
- **Reference R Implementation:** `jaspFrequencies` + `BayesFactor 0.9.12-4.8` (`contingencyTableBF`) + `stats::chisq.test` (Yates-corrected Cramér's $V$)

---

## 1. Statistical Model & Sampling Plans

For every `(row, column)` pair (and each layer stratum plus marginal `"Total"` strata), let $Y = (y_{rc})$ be an $R \times C$ ($R, C \ge 2$) contingency table with Gunel & Dickey (1974) conjugate prior concentration $a \ge 1$. Testing independence ($\mathcal{H}_0$) against association ($\mathcal{H}_1$) dispatches to `jaspbayes_rs.contingency_table_bf` (`@method:freq-contingency-bf`) across five sampling plans:

- `poisson` (`"poisson"`): Independent Poisson cell counts (Chapter 05, Eq. `(3.1)`).
- `jointMultinomial` (`"jointMulti"`): Fixed grand total $N$ (Eq. `(3.2)`).
- `independentMultinomialRowsFixed` (`"indepMultiRows"`, **default**): Fixed row sums $y_{r\cdot}$ (Eq. `(3.3)`).
- `independentMultinomialColumnsFixed` (`"indepMultiCols"`): Fixed column sums $y_{\cdot c}$ (Eq. `(3.3)` on transposed table).
- `hypergeometric` (`"hypergeom"`): Fixed row and column margins, restricted strictly to $2 \times 2$ tables (Eq. `(3.4)`).

For $2 \times 2$ non-hypergeometric tables, directional alternatives (`greater`: $\ln\mathrm{OR} > 0$; `less`: $\ln\mathrm{OR} < 0$) are evaluated **deterministically** via logit-space quadrature (`@method:freq-contingency-one-sided-or`, Eq. `(3.5)`). Group orientation follows the first two levels of the fixed margin (`col_lvls[0]` vs. `col_lvls[1]` under `independentMultinomialColumnsFixed`; `row_lvls[0]` vs. `row_lvls[1]` for all other plans).

---

## 2. QML Option Mapping & Defaults

`ContingencyTablesBayesianOptions` binds QML camelCase keys (`extra="ignore"`), unwraps `{value, types}` payloads, flattens `layers` (`parse_layers`), and normalizes percentage CI fields in $(1, 100]$.

| UI / QML Option | Python Field | Default | Mathematical Role & Engine Dispatch |
|---|---|---|---|
| `rows`, `columns` | `rows`, `columns` | `[]`, `[]` | Nominal variables; every Cartesian pair `(rv, cv)` produces its own tables and plots. |
| `counts` | `counts` | `""` | Optional scale column of finite non-negative cell weights (preserved as floats in cross-tabs; rounded via `np.rint` to integers for `contingency_table_bf`). |
| `layers` | `layers` | `[]` | Optional stratification variables flattened across layer boxes; strata match R `expand.grid` order (first layer variable varies fastest, each appending `"Total"`). |
| `samplingModel` | `sampling_model` | `"independentMultinomialRowsFixed"` | Gunel–Dickey sampling plan (`poisson`, `jointMultinomial`, `independentMultinomialRowsFixed`, `independentMultinomialColumnsFixed`, `hypergeometric`). |
| `priorConcentration` | `prior_concentration` | `1.0` | Gunel–Dickey prior concentration $a \ge 1$. |
| `alternative` | `alternative` | `"twoSided"` | `"twoSided"`, `"greater"`, or `"less"` (disabled in QML under `hypergeometric`; applies to $2 \times 2$ non-hypergeometric tables). |
| `bayesFactorType` | `bayes_factor_type` | `"BF10"` | Display transform via `jasp_bayes.recode_bf`: `"BF10"`, `"BF01"`, or `"LogBF10"`. |
| `oddsRatio`, `oddsRatioCiLevel`, `posteriorOddsRatioPlot`, `posteriorOddsRatioPlotAdditionalInfo` | `odds_ratio*`, `posterior_odds_ratio_plot*` | `False`, `0.95`, `False`, `True` | $2 \times 2$ Log Odds Ratio summary table and posterior density plot (not implemented for `hypergeometric`; warning callout for larger tables). |
| `cramersV`, `cramersVCiLevel`, `cramersVPlot` | `cramers_v*` | `False`, `0.95`, `False` | Posterior Cramér's $V$ summary table and KDE plot (marked `debug: true` in QML; not implemented for `hypergeometric`). |
| `countsObserved`, `countsExpected`, `residuals{Unstandardized,Pearson,Standardized}`, `percentages{Row,Column,Total}`, `marginShowTotals` | `counts_*`, `residuals_*`, `percentages_*`, `margin_show_totals` | `countsObserved = True`, `marginShowTotals = True`, rest `False` | Cell metrics shown in the main cross-tabulation table (residuals marked `debug: true` in QML). |
| `rowOrder`, `columnOrder` | `row_order`, `column_order` | `"ascending"`, `"ascending"` | Reverses canonical row or column level order when `"descending"` (flips log-OR sign and directional hypothesis orientation). |
| `setSeed`, `seed` | `set_seed`, `seed` | `False`, `1` | RNG seed for the 10,000 conjugate Gamma posterior draws (`ChaCha8Rng`); effective seed is `seed` when `setSeed = True`, else **`42`**. |
| `plotWidth`, `plotHeight` | `plot_width`, `plot_height` | `320`, `240` | Plot dimensions in pixels (`[50, 4000]`; QML Form default `320 x 240`). |

---

## 3. Data Preprocessing, Level Ordering, Guardrails & Caching

1. **Empty selection guard:** If `rows` or `columns` is empty, emits an info callout (`hint`) and returns early.
2. **Counts validation:** When `counts` is assigned, rejects any `NaN`, `±Inf`, or negative value anywhere in the column upfront. Fractional counts display as floats in cross-tabs (`counts_fp = True`) and are rounded via `np.rint` to `int64` before `jaspbayes_rs.contingency_table_bf`.
3. **Pairwise complete-case filtering:** For each `(rv, cv)` pair, retains rows where `rv`, `cv`, and all `layer_vars` are non-null (and `counts` is finite). Raises `ValueError` if no complete cases remain or if either `row_lvls` or `col_lvls` has fewer than 2 observed levels.
4. **Canonical level ordering:** Uses `series_factor_levels` (`pl.Enum` preserved, numeric sorted numerically, booleans `["FALSE", "TRUE"]`, raw strings lexicographic), then reverses `row_lvls` / `col_lvls` if `"descending"` is selected.
5. **Posterior sampling budget & hypergeometric gating:** Every non-hypergeometric stratum draws `posterior_samples = 10000` (`return_samples = True`, `ci_level = 0.95`) from conjugate Gamma posteriors (`rate = 1 + RCa/N` for `poisson`, `rate = 1` otherwise; Chapter 05, Eq. `(3.6)`–`(3.7)`). Under `hypergeometric`, strata larger than $2 \times 2$ return `bf10 = NaN` without calling Rust, and $2 \times 2$ strata pass `posterior_samples = 0, return_samples = False`.
6. **Conditional CAS caching:** `_ct_bayes_fit_step` (`@jasp.step(cache="always")`) is invoked **only when `setSeed = True`**; when `setSeed = False`, `_ct_bayes_fit_impl` executes directly with `seed_val = 42` without CAS step caching.

---

## 4. Tables, Plots & Auxiliary Formulas

### 1. Cross-Tabulation Table (`main_<tag>`, *Contingency Tables (`row` × `col`)*)
- Emitted whenever at least one cell metric is enabled; single-metric tables attach footnote *"Each cell displays: `<metric>`"*.
- Computes expected counts $E_{rc} = y_{r\cdot} y_{\cdot c} / N$, row/column/total proportions in $[0, 1]$, unstandardized residuals $y_{rc} - E_{rc}$, Pearson residuals $(y_{rc} - E_{rc}) / \sqrt{E_{rc}}$, and Haberman standardized residuals:
```math
r_{rc}^{\mathrm{std}} = \frac{y_{rc} - E_{rc}}{\sqrt{E_{rc}\bigl(1 - y_{r\cdot}/N\bigr)\bigl(1 - y_{\cdot c}/N\bigr)}}.
```

### 2. Bayes Factor Test Table (`bf_<tag>`, *Bayesian Contingency Tables Tests (`row` × `col`)*)
- Emits two rows per stratum: `(<BF symbol> <sampling label>, value)` and `(N, total_count)`.
- **Footnotes:** Tables larger than $2 \times 2$ attach *"Hypergeometric contingency tables test restricted to 2 × 2 tables."* (for `hypergeometric`) or *"Proportion test restricted to 2 × 2 tables."* (otherwise). For $2 \times 2$ non-hypergeometric tables, attaches *"For all tests, the alternative hypothesis specifies that group `<gp1>` `<direction>` `<gp2>`."*

### 3. Log Odds Ratio Table (`log_odds_<tag>`) & Plot (`plots/log_or_<tag>_<si>`)
- **Auxiliary normal / truncated-normal approximation (`_summarize_lor_ci`):** Takes the 10,000 unconstrained conjugate Gamma log-odds ratio draws $\omega^{(s)} = \ln G_{11}^{(s)} + \ln G_{22}^{(s)} - \ln G_{12}^{(s)} - \ln G_{21}^{(s)}$ returned by `jaspBayesCore`, fits sample mean $\hat{\mu}$ and $\hat{\sigma} = \max(s_{\mathrm{ddof}=1}, 10^{-12})$, and computes closed-form normal quantiles (`twoSided`) or log-space truncated-normal quantiles (`greater`: $\omega \ge 0$; `less`: $\omega \le 0$) using `scipy.special.log_ndtr` and `scipy.special.ndtri_exp` at the user's `oddsRatioCiLevel`:
```math
q_p^{(+)} = \hat{\mu} - \hat{\sigma}\,\Phi^{-1}\!\Bigl((1 - p)\,\Phi(\hat{\mu}/\hat{\sigma})\Bigr),
\qquad
q_p^{(-)} = \hat{\mu} + \hat{\sigma}\,\Phi^{-1}\!\Bigl(p\,\Phi(-\hat{\mu}/\hat{\sigma})\Bigr).
```
- The posterior plot renders the same normal / log-space truncated-normal PDF on 300 points via `plot_prior_posterior_at` (`prior_density = None`, `show_savage_dickey = False`, `show_cri = True`, `show_pizza = posteriorOddsRatioPlotAdditionalInfo`, `median_prefix = "median Log OR"`).
- Tables larger than $2 \times 2$ emit a warning callout (`log_or_warn_<tag>`); `hypergeometric` emits `NaN` with footnote *"Odds ratio for this model not yet implemented."* and a warning callout for the plot.

### 4. Cramér's $V$ Table (`cramers_v_<tag>`) & Plot (`plots/cramers_v_<tag>_<si>`)
- Summarizes the 10,000 posterior Cramér's $V$ draws from `jaspBayesCore` (Chapter 05, Eq. `(3.7)`, including Yates continuity correction on $2 \times 2$ tables) via empirical median (`np.median`) and equal-tailed quantiles (`np.quantile`) at `cramersVCiLevel`.
- Plot evaluates `scipy.stats.gaussian_kde(arr)` on 200 grid points in $[0, 1]$ (`plot_single_density`). `hypergeometric` emits `NaN` with footnote *"Cramer's V for this model not yet implemented."* and a warning callout for the plot.

---

## 5. Known Differences vs. `jaspFrequencies` R & `BayesFactor 0.9.12-4.8`

| Area | `jaspFrequencies` R + `BayesFactor 0.9.12-4.8` | `jasp-frequencies` + `jaspBayesCore` |
|---|---|---|
| **One-Sided $2 \times 2$ Bayes Factors** | Counts Monte Carlo draws with $\ln\mathrm{OR} \gtrless 0$; suffers MC noise and collapses to `0` ($\ln\mathrm{BF} = -\infty$) on opposing tables (e.g., `[500, 10; 10, 500]`, `less`). | Deterministic logit-space quadrature (`@method:freq-contingency-one-sided-or`, Eq. `(3.5)`) accurate to $\sim 12$ digits even at $P = 10^{-5000}$, with zero MC error. |
| **Log Odds Ratio Summary & Plot** | Summarizes empirical posterior draws (or normal-approximated density) in `jaspFrequencies`. | Fits $\mathcal{N}(\hat{\mu}, \hat{\sigma}^2)$ to the 10,000 unconstrained conjugate Gamma log-OR draws in Python (`_summarize_lor_ci`), evaluating exact log-space truncated-normal median, CrI, and 300-point curve for directional hypotheses so any `oddsRatioCiLevel` works without re-sampling Rust. *(Rust's Eq. `(3.6)` Mills fallback is computed internally, while Python summarizes `log_or_draws` directly.)* |
| **Two-Sided Gunel–Dickey BFs** | `BayesFactor::contingencyTableBF` across all four plans. | Exact parity across all four plans (`max abs error 3.67e-13` vs. `BayesFactor 0.9.12-4.8` and 35-digit `mpmath`). |
| **Cramér's $V$ Posterior Draws** | Applies `stats::chisq.test(correct = TRUE)` per posterior cell draw. | Exact analytical Yates-corrected $2 \times 2$ formula (Eq. `(3.7)`) with posterior total rate $S^{(s)}$ under `poisson` (`gamma_scale = 1 / (1 + RCa/N)`). |
| **Default Seeding & Caching** | Uses session R RNG when `setSeed = FALSE`. | Uses deterministic `seed = 42` when `setSeed = False` (direct uncached dispatch) and `@jasp.step(cache="always")` when `setSeed = True`. |
