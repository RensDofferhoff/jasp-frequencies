# Methods Card: Informed Bayesian Multinomial & Multi-Binomial Tests (`InformedMultinomialTestBayesian`, `InformedBinomialTestBayesian`)

> **Tier 2 Analysis Specification** — Maps JASP UI options, preprocessing, order-restriction syntax, tables, plots, and footnotes in `jasp-frequencies` (`src/jasp_frequencies/{informed.py, _common.py, plots.py}`) onto the mathematical derivations in **`jaspBayesCore`** ([Chapter 05: Bayesian Frequency Tests, Log-Linear Models & A/B Testing](../../../../../tmp/jaspbayes-rs/docs/methods/05-frequencies.md)) and shared workflows in **`jasp-bayes`** ([`WORKFLOWS.md`](../../../../packages/jasp-bayes/docs/WORKFLOWS.md)).

- **Analysis IDs:** `InformedMultinomialTestBayesian`, `InformedBinomialTestBayesian`
- **Source:** `python/modules/jasp-frequencies/src/jasp_frequencies/{informed.py, _common.py, plots.py}`
- **Core Engine:** `jaspBayesCore` (`jaspbayes_rs`) — Chapter 05 Equations `(0.1)`–`(0.2)`, `(4.1)`–`(4.7)` (`@method:freq-informed-multinomial-bf`, `@method:freq-informed-binomial-bf`, `@method:freq-informed-multinomial-gibbs`, `@method:freq-informed-dirichlet-transform`, `@method:freq-informed-binomial-transform`, `@method:freq-informed-bridge`)
- **Shared Workflows:** `jasp-bayes` (`WORKFLOWS.md` Section 1)
- **Reference R Implementation:** `jaspFrequencies` + `multibridge` (`mult_bf_informed`, `binom_bf_informed`, Sarafoglou et al., 2023)

---

## 1. Statistical Models, Hypotheses & Constraint Syntax

Both analyses evaluate competing equality- and order-restricted hypotheses $\mathcal{H}_{r,1}, \dots, \mathcal{H}_{r,M}$ alongside an optional equal-proportion null $\mathcal{H}_0$ and unconstrained encompassing hypothesis $\mathcal{H}_e$ across $K \ge 2$ factor levels (Chapter 05, Eq. `(4.1)`):

- **`InformedMultinomialTestBayesian`:** Multinomial cell counts $x = (x_1, \dots, x_K)$ ($N = \sum x_i$) under $\mathcal{H}_e: \theta \sim \mathrm{Dirichlet}(\alpha_1, \dots, \alpha_K)$ (default $\alpha = \mathbf{1}_K$) vs. point null $\mathcal{H}_0: \theta_1 = \dots = \theta_K = 1/K$, dispatched to `jaspbayes_rs.informed_multinomial_bf` (`@method:freq-informed-multinomial-bf`).
- **`InformedBinomialTestBayesian`:** $K \ge 2$ independent binomial groups $x_i \sim \mathrm{Binomial}(n_i, \theta_i)$ under $\mathcal{H}_e: \theta_i \stackrel{\text{ind}}{\sim} \mathrm{Beta}(\alpha_i, \beta_i)$ (default $\alpha_i = \beta_i = 1$) vs. collapsed equal-rate null $\mathcal{H}_0: \theta_1 = \dots = \theta_K = \theta$ with $\theta \sim \mathrm{Beta}(\sum \alpha_i - K + 1, \sum \beta_i - K + 1)$, dispatched to `jaspbayes_rs.informed_binomial_bf` (`@method:freq-informed-binomial-bf`).
- **Restriction grammar (`parse_constraint_syntax`):** Each hypothesis tab specifies constraints over exact factor level names using equality (`=`, `==`), strict order (`<`, `>`), free peers within a stage (`,`), and independent conjunction (`&`, requiring disjoint parameter sets across clauses). Equality clusters collapse analytically with zero Monte Carlo error (Eq. `(4.2)`). Inequality clauses use truncated Gamma/Beta Gibbs sampling (Eq. `(4.4)`), stick-breaking / sequential probit bijections (Eq. `(4.5)`–`(4.6)`), and Meng–Wong iterative log-space bridge sampling with Frühwirth-Schnatter relative MSE `re2` (Eq. `(4.7)`), short-circuiting analytically to $-\ln(G!)$ on uniform priors without free peers or multinomial clusters (Eq. `(4.3)`).

---

## 2. QML Option Mapping & Defaults

`InformedMultinomialTestBayesianOptions` and `InformedBinomialTestBayesianOptions` bind QML camelCase keys (`extra="ignore"`), parse `Chi2TestTableView` / `SimpleTableView` tables (`parse_table_widget`), parse `TabView` models (`parse_models_tab`), and normalize CI percentages in $(1, 100]$.

| UI / QML Option (Python Field) | Default (Multinomial / Binomial) | Mathematical Role & Engine Dispatch |
|---|---|---|
| `factor` | `""` / `""` | Single nominal grouping factor; must have $K \ge 2$ observed levels. |
| `count` *(Multinomial)* | `""` | Optional integer count column (1 unique row per factor level); omit for individual-level rows. |
| `successes`, `sampleSize` *(Binomial)* | `""`, `""` | Required `successes`; optional `sampleSize` (`sample_size`). Providing `sampleSize` uses aggregated mode; omitting it treats `successes` as a 2-level individual-level binary outcome. |
| `models` | `[]` | QML `TabView` (up to 10 tabs of `{modelName, syntax}`); each non-empty hypothesis is evaluated independently. *(Standalone `syntax` and `vs` fields are accepted and unused.)* |
| `bfComparison`, `bfVsHypothesis` | `"Null"` / `"Encompassing"`, `"Model 1"` | Reference model `cmp_mod` for pairwise BFs (`"Null"`, `"encompassing"`/`"Encompassing"`, or `"vs"` selecting `bfVsHypothesis`; falls back to first active model if unavailable). |
| `bayesFactorType` | `"BF10"` | Display transform via `jasp_bayes.recode_bf`: `"BF10"`, `"BF01"`, or `"LogBF10"`. |
| `priorCounts` | `[]` | Per-level Dirichlet $\alpha_i$ (1-column table, Multinomial, default `1`) or Beta $(\alpha_i, \beta_i)$ ("Successes", "Failures" 2-column table, Binomial, default `1, 1`). |
| `priorModelProbability` | `[]` | Prior model weights parsed via `jasp.parse_formula_num` (default `1.0` per active model, renormalized to sum to $1$). |
| `includeNullModel`, `includeEncompassingModel` | `True`, `True` | Include or omit `Null` and `Encompassing` in the summary table and sequential analysis. |
| `mcmcBurnin`, `mcmcSamples`, `bridgeSamples` | `500`, `10000`, `10000` / `500`, `5000`, `1000` | Gibbs burn-in, post-burn-in iterations, and Meng–Wong bridge max iterations (Rust floors: `burnin >= 50`, `samples >= 500`, `bridge >= 100`). |
| `setSeed`, `seed` | `False`, `1` | RNG seed (`StdRng`); effective seed is `seed` when `setSeed = True`, else **`42`**. |
| `descriptivesTable`, `descriptivesPlot`, `descriptivesDisplay` | `False`, `False`, `"counts"` | Observed counts or proportions table and horizontal bar chart (`"counts"` vs. `"proportions"`). |
| `posteriorPlot`, `posteriorPlotCiCoverage` | `False`, `0.95` | Unrestricted posterior proportion bar chart with equal-tailed credible intervals. |
| `sequentialAnalysisPlot`, `sequentialAnalysisPlotType`, `sequentialAnalysisNumberOfSteps` | `False`, `"bayesFactor"`, `10` | Sequential BF (`"bayesFactor"`) or posterior probability (`"posteriorProbability"`) trajectories across individual-level prefixes (`0` = all $1 \dots N$). |
| `plotWidth`, `plotHeight` | `480`, `320` | Plot dimensions in pixels (`[50, 4000]`). |

---

## 3. Data Preprocessing, Level Ordering, Guardrails & Caching

1. **Empty input guard:** Missing `factor` (Multinomial) or missing `factor` / `successes` (Binomial) emits an info callout (`hint`) and returns early.
2. **Individual-level vs. aggregated data modes:**
   - **Multinomial:** Without `count`, keeps non-null `factor` rows in original row order (enabling sequential analysis). With `count`, rejects `±Inf` or negative counts upfront, drops rows with missing `factor` or `NaN` count, enforces unique factor level per row and integer counts summing to $> 0$, and disables sequential analysis (info callout `seq_agg`).
   - **Multi-Binomial:** With `sampleSize`, rejects `±Inf` or negative values upfront, retains complete `(factor, successes, sampleSize)` rows, enforces unique factor levels, non-negative integer successes, positive integer sample sizes, $x_i \le n_i$, and disables sequential analysis (`seq_agg`). Without `sampleSize`, retains rows where both `factor` and `successes` are non-null, requires **exactly 2 observed levels** in `successes`, and codes the **second canonical level** (`s_lvls[1]`) as success (`1`) and `s_lvls[0]` as failure (`0`), preserving row order for sequential analysis.
3. **Canonical level ordering & alignment:** Uses `series_factor_levels` (`pl.Enum` preserved, numeric sorted numerically, booleans `["FALSE", "TRUE"]`, raw strings lexicographic; requires $K \ge 2$). Aggregated rows and `priorCounts` columns align by level name to canonical `lvls`.
4. **Prior & syntax guardrails:** Positive finite floats required in `priorCounts` (falls back silently to `1.0` if column length $\neq K$) and `priorModelProbability`. Unknown level names in `syntax` raise a clear JASP error; mixed `<` and `>` within one clause, overlapping levels across `&` clauses, or improper collapsed equality priors ($a_{\mathrm{coll}} \le 0$ or $b_{\mathrm{coll}} \le 0$, Eq. `(4.2)`) raise `ValueError`.
5. **Per-model conditional CAS caching:** Each hypothesis tab in `models` is fitted and sequentially evaluated independently per tab (never bundling all tabs into one step). The `@jasp.step(cache="always")` wrappers (`_inf_{mult,binom}_fit_step`, `_inf_{mult,binom}_seq_{base,model}_step`) are invoked **only when `setSeed = True`**; when `setSeed = False`, direct `_impl` calls run uncached with `seed_val = 42`. Sequential loops call `jasp.check_cancelled()` at every step.

---

## 4. Tables, Plots & Auxiliary Formulas

### Main Summary Table (`summary`, *Bayesian evaluation of `<multinomial|binomial>` order constraints*)
- **Columns:** `["", Log marglik, Error, Error %, P(M), P(M|Data), BFₘ, <BF symbol>]`.
- Baseline `Null` and `Encompassing` log marginal likelihoods are obtained by evaluating `",".join(lvls)` (leaving `Error` and `Error %` blank/`None`).
- Posterior model probabilities use log-space `scipy.special.logsumexp` (`_post_probs_from_logml`). Pairwise `<BF symbol>` compares each row to `cmp_mod` via $\ln\mathrm{BF}_{i,\mathrm{cmp}} = \ln m_i - \ln m_{\mathrm{cmp}}$.
- **Model-odds column (`BFₘ`):** Blank (`None`) if only 1 model is active; otherwise computed linearly in Python as:
```math
\mathrm{BF}_{M_i} = \frac{P(M_i \mid y) / \max\bigl(10^{-300},\, 1 - P(M_i \mid y)\bigr)}{P(M_i) / \max\bigl(10^{-300},\, 1 - P(M_i)\bigr)}.
```
- **Footnotes:** Always notes *"Model in each row (denoted as '1') is compared to the `<cmp_mod>` (denoted as 0)."*; appends *"Specify informed hypothesis tests in the 'Order Restricted Hypotheses' section."* when no non-empty restricted models exist.

### Descriptives Table & Plot (`descriptives`, `plots/descriptives`)
- Displays observed counts or proportions per factor level (plus `"Sample size"` column for Multi-Binomial). In Multi-Binomial counts mode, `plot_category_bars` renders stacked `"Successes"` + `"Remaining"` bars up to `n_i`.

### Unrestricted Posterior Plot (`plots/posterior`, *Unrestricted posterior plot*)
Computed analytically in Python from unconstrained conjugate Beta marginals (not from restricted MCMC draws) with equal-tailed `posteriorPlotCiCoverage` credible bounds:
- **Multinomial:** Plots marginal Beta **medians** $I^{-1}(0.5; a_i^{\ast}, b_i^{\ast})$ for $\mathrm{Beta}\bigl(\alpha_i + x_i, \sum_{j \neq i}(\alpha_j + x_j)\bigr)$.
- **Multi-Binomial:** Plots independent Beta posterior **means** $(\alpha_i + x_i) / (\alpha_i + \beta_i + n_i)$ for $\mathrm{Beta}(\alpha_i + x_i, \beta_i + n_i - x_i)$.

### Sequential Analysis Plots (`plots/sequential_<hyp>` or `plots/sequential_probs`)
- Requires individual-level data and $\ge 2$ active models (otherwise emits an info/warning callout).
- **Step schedule (`_compute_steps(N, k)`):** `k = 0` evaluates $1, \dots, N$; `k = 1` evaluates `[N]`; `k >= 2` matches R `unique(round(c(seq.int(0, N, length.out = k), N)))[-1]`.
- `"bayesFactor"` emits one `jg.bf_sequential` plot (`show_pizza = True`) per non-reference model against `cmp_mod` (prepended with `(0, log_bf = 0)`). `"posteriorProbability"` emits a single multi-series `plot_sequential_probs` chart across all active models (prepended with prior probabilities at step `0`).

---

## 5. Known Differences vs. `jaspFrequencies` R & `multibridge`

| Area | `jaspFrequencies` R + `multibridge` | `jasp-frequencies` + `jaspBayesCore` |
|---|---|---|
| **Constraint Syntax Operators** | `jaspFrequencies` QML help text mentions `<=` and newline-separated clauses (`restriktor` style). | `jaspBayesCore::parse_constraint_syntax` tokenizes `<`, `>`, `=`, `==`, `,`, `&` (matching `multibridge`'s core grammar); `<=`, `>=`, and newline conjunctions are not parsed as operators. |
| **Equality Collapse, Deep Tails & Partial Rescaling** | `multibridge` uses linear-space truncated sampling and bridge sampling via R `bridgesampling`. | Collapses equality clusters analytically (Eq. `(4.2)`), uses log-space `inv_log_beta_cdf` + Neal slice fallback inside Gibbs (Eq. `(4.4)`), rescales partial-clause multinomial draws by $S_{\mathrm{clause}} \sim \mathrm{Beta}(A_{\mathrm{in}}, A_{\mathrm{out}})$ (Eq. `(4.7)`), and rejects improper collapsed priors upfront. |
| **Unrestricted Posterior Plot Point Estimate** | Reports consistent unrestricted summary estimates across both analyses. | Multinomial plots marginal Beta **medians** while Multi-Binomial plots independent Beta **means** (both with equal-tailed Beta CrIs). |
| **Extreme `BFₘ` Saturation** | Linear-scale $p / (1 - p)$ overflows to `Inf` when $P(M_i \mid y) > 1 - 10^{-16}$. | Clamps `1 - P(M|Data)` at `1e-300` in linear arithmetic (`_emit_summary_table`) rather than calling `jasp_bayes.compute_model_posteriors`, so `BFₘ` saturates cleanly instead of producing exact log-space leave-one-out odds. |
| **Default Seeding & Caching** | Uses session R RNG when `setSeed = FALSE`. | Uses deterministic `seed = 42` when `setSeed = False` (uncached direct dispatch) and `@jasp.step(cache="always")` when `setSeed = True`. |
