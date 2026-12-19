"""Informed Bayesian Multinomial and Multi-Binomial Tests (`InformedMultinomialTestBayesian`, `InformedBinomialTestBayesian`)."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import special, stats

import jasp
import jasp_graphs as jg

from ._common import (
    bf_col_label,
    clean_id,
    coerce_single_str,
    import_jaspbayes,
    is_numeric_dtype,
    make_footnotes,
    normalize_ci_level,
    parse_formula_num,
    parse_models_tab,
    parse_table_widget,
    recode_bf,
    safe_exp,
    series_factor_levels,
    series_to_factor_labels,
    series_to_numeric,
    sorted_levels,
)
from .plots import plot_category_bars, plot_sequential_probs


class InformedMultinomialTestBayesianOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    factor: str = ""
    count: str = ""
    bf_comparison: Literal["Null", "encompassing", "Encompassing", "vs"] = Field(
        default="Null", alias="bfComparison"
    )
    vs: Any = None
    bf_vs_hypothesis: str = Field(default="Model 1", alias="bfVsHypothesis")
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    descriptives_table: bool = Field(default=False, alias="descriptivesTable")
    descriptives_plot: bool = Field(default=False, alias="descriptivesPlot")
    descriptives_display: Literal["counts", "proportions"] = Field(
        default="counts", alias="descriptivesDisplay"
    )
    posterior_plot: bool = Field(default=False, alias="posteriorPlot")
    posterior_plot_ci_coverage: float = Field(
        default=0.95, alias="posteriorPlotCiCoverage", gt=0.0, lt=1.0
    )
    sequential_analysis_plot: bool = Field(default=False, alias="sequentialAnalysisPlot")
    sequential_analysis_plot_type: Literal["bayesFactor", "posteriorProbability"] = Field(
        default="bayesFactor", alias="sequentialAnalysisPlotType"
    )
    prior_counts: list[dict[str, Any]] = Field(default_factory=list, alias="priorCounts")
    prior_model_probability: list[dict[str, Any]] = Field(
        default_factory=list, alias="priorModelProbability"
    )
    models: list[dict[str, str]] = Field(default_factory=list)
    syntax: str = ""
    mcmc_burnin: int = Field(default=500, alias="mcmcBurnin", ge=50, le=1000000)
    mcmc_samples: int = Field(default=10000, alias="mcmcSamples", ge=100, le=1000000)
    bridge_samples: int = Field(default=10000, alias="bridgeSamples", ge=5, le=1000000)
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = 1
    sequential_analysis_number_of_steps: int = Field(
        default=10, alias="sequentialAnalysisNumberOfSteps", ge=0, le=100000
    )
    include_null_model: bool = Field(default=True, alias="includeNullModel")
    include_encompassing_model: bool = Field(
        default=True, alias="includeEncompassingModel"
    )
    plot_width: int = Field(default=480, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=320, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("factor", "count"):
            if k in out:
                out[k] = coerce_single_str(out[k])
        for k in ("posteriorPlotCiCoverage", "posterior_plot_ci_coverage"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        for k in ("priorCounts", "prior_counts"):
            if k in out:
                out[k] = parse_table_widget(out[k])
        for k in ("priorModelProbability", "prior_model_probability"):
            if k in out:
                out[k] = parse_table_widget(out[k])
        if "models" in out:
            out["models"] = parse_models_tab(out["models"])
        return out


class InformedBinomialTestBayesianOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    factor: str = ""
    successes: str = ""
    sample_size: str = Field(default="", alias="sampleSize")
    bf_comparison: Literal["Encompassing", "encompassing", "Null", "vs"] = Field(
        default="Encompassing", alias="bfComparison"
    )
    vs: Any = None
    bf_vs_hypothesis: str = Field(default="Model 1", alias="bfVsHypothesis")
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    descriptives_table: bool = Field(default=False, alias="descriptivesTable")
    descriptives_plot: bool = Field(default=False, alias="descriptivesPlot")
    descriptives_display: Literal["counts", "proportions"] = Field(
        default="counts", alias="descriptivesDisplay"
    )
    posterior_plot: bool = Field(default=False, alias="posteriorPlot")
    posterior_plot_ci_coverage: float = Field(
        default=0.95, alias="posteriorPlotCiCoverage", gt=0.0, lt=1.0
    )
    sequential_analysis_plot: bool = Field(default=False, alias="sequentialAnalysisPlot")
    sequential_analysis_plot_type: Literal["bayesFactor", "posteriorProbability"] = Field(
        default="bayesFactor", alias="sequentialAnalysisPlotType"
    )
    prior_counts: list[dict[str, Any]] = Field(default_factory=list, alias="priorCounts")
    prior_model_probability: list[dict[str, Any]] = Field(
        default_factory=list, alias="priorModelProbability"
    )
    models: list[dict[str, str]] = Field(default_factory=list)
    syntax: str = ""
    mcmc_burnin: int = Field(default=500, alias="mcmcBurnin", ge=50, le=1000000)
    mcmc_samples: int = Field(default=5000, alias="mcmcSamples", ge=100, le=1000000)
    bridge_samples: int = Field(default=1000, alias="bridgeSamples", ge=5, le=1000000)
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = 1
    sequential_analysis_number_of_steps: int = Field(
        default=10, alias="sequentialAnalysisNumberOfSteps", ge=0, le=100000
    )
    include_null_model: bool = Field(default=True, alias="includeNullModel")
    include_encompassing_model: bool = Field(
        default=True, alias="includeEncompassingModel"
    )
    plot_width: int = Field(default=480, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=320, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("factor", "successes", "sampleSize", "sample_size"):
            if k in out:
                out[k] = coerce_single_str(out[k])
        for k in ("posteriorPlotCiCoverage", "posterior_plot_ci_coverage"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        for k in ("priorCounts", "prior_counts"):
            if k in out:
                out[k] = parse_table_widget(out[k])
        for k in ("priorModelProbability", "prior_model_probability"):
            if k in out:
                out[k] = parse_table_widget(out[k])
        if "models" in out:
            out["models"] = parse_models_tab(out["models"])
        return out


def _parse_prior_model_probs(parsed: list[dict[str, Any]]) -> dict[str, float]:
    if not parsed:
        return {}
    p0 = parsed[0]
    lvls = p0.get("levels") or []
    vals = p0.get("values") or []
    if not lvls or not vals:
        return {}
    out: dict[str, float] = {}
    for lv, raw_v in zip(lvls, vals):
        v = parse_formula_num(
            raw_v, default=float("nan"), name=f"priorModelProbability[{lv}]"
        )
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(
                f"Prior model probability input for '{lv}' must be a positive number."
            )
        out[str(lv)] = float(v)
    return out


def _select_bf_comparison(
    opts: InformedMultinomialTestBayesianOptions | InformedBinomialTestBayesianOptions,
    active_models: list[str],
) -> str:
    cmp_low = opts.bf_comparison.lower()
    if cmp_low == "encompassing" and "Encompassing" in active_models:
        return "Encompassing"
    if cmp_low == "null" and "Null" in active_models:
        return "Null"
    if opts.bf_vs_hypothesis and opts.bf_vs_hypothesis in active_models:
        return opts.bf_vs_hypothesis
    return active_models[0]


def _post_probs_from_logml(logmls: list[float], priors: list[float]) -> np.ndarray:
    log_u = np.log(np.asarray(priors, dtype=np.float64)) + np.asarray(
        logmls, dtype=np.float64
    )
    log_z = float(special.logsumexp(log_u))
    return np.exp(log_u - log_z)


def _compute_steps(n_tot: int, n_steps: int) -> list[int]:
    if n_tot <= 0:
        return []
    if n_steps == 0:
        return list(range(1, n_tot + 1))
    if n_steps == 1:
        return [n_tot]
    # Match Classic R: unique(round(c(seq.int(0, n_tot, length.out = k), n_tot)))[-1]
    grid = np.round(np.linspace(0.0, float(n_tot), int(n_steps))).astype(int).tolist()
    seen: list[int] = []
    for s in [*grid, int(n_tot)]:
        if s not in seen:
            seen.append(s)
    return [s for s in seen[1:] if 1 <= s <= n_tot]


def _parse_dirichlet_priors(
    prior_obj: dict[str, Any], lvls: list[str], *, label: str = "Dirichlet prior counts"
) -> list[float] | None:
    raw_vals = prior_obj.get("values") or []
    nlev = len(lvls)
    if len(raw_vals) != nlev:
        return None
    try:
        vals = [float(v) for v in raw_vals]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must all be positive finite numbers.") from exc
    p_lvls = prior_obj.get("levels") or []
    if len(p_lvls) == nlev and p_lvls != lvls and set(p_lvls) == set(lvls):
        pos = {lv: i for i, lv in enumerate(p_lvls)}
        vals = [vals[pos[lv]] for lv in lvls]
    if not all(math.isfinite(v) and v > 0.0 for v in vals):
        raise ValueError(f"{label} must all be positive finite numbers.")
    return vals


def _inf_mult_fit_impl(
    counts: list[int],
    alphas: list[float],
    lvls: list[str],
    hr_str: str,
    mcmc_samples: int,
    mcmc_burnin: int,
    bridge_samples: int,
    seed: int,
) -> dict[str, Any]:
    jb = import_jaspbayes()
    try:
        res = jb.informed_multinomial_bf(
            [int(c) for c in counts],
            [float(a) for a in alphas],
            [str(l) for l in lvls],
            str(hr_str),
            mcmc_samples=int(mcmc_samples),
            mcmc_burnin=int(mcmc_burnin),
            bridge_samples=int(bridge_samples),
            ci_level=0.95,
            seed=int(seed),
        )
    except Exception as exc:
        msg = str(exc)
        if "do not match known levels" in msg:
            raise ValueError(
                "Factor level names in 'Order Restricted Hypotheses' do not match the factor levels in the data."
            ) from exc
        raise ValueError(msg) from exc
    return {
        "log_marglik": float(res["log_marglik"]),
        "marglik_error": float(res["marglik_error"]),
        "marglik_pct_error": float(res["marglik_pct_error"]),
        "log_marglik_null": float(res["log_marglik_null"]),
        "log_marglik_encompassing": float(res["log_marglik_encompassing"]),
    }


@jasp.step(cache="always")
def _inf_mult_fit_step(
    counts: list[int],
    alphas: list[float],
    lvls: list[str],
    hr_str: str,
    mcmc_samples: int,
    mcmc_burnin: int,
    bridge_samples: int,
    seed: int,
) -> dict[str, Any]:
    return _inf_mult_fit_impl(
        counts, alphas, lvls, hr_str, mcmc_samples, mcmc_burnin, bridge_samples, seed
    )


def _inf_binom_fit_impl(
    succ: list[int],
    trials: list[int],
    alphas: list[float],
    betas: list[float],
    lvls: list[str],
    hr_str: str,
    mcmc_samples: int,
    mcmc_burnin: int,
    bridge_samples: int,
    seed: int,
) -> dict[str, Any]:
    jb = import_jaspbayes()
    try:
        res = jb.informed_binomial_bf(
            [int(x) for x in succ],
            [int(n) for n in trials],
            [float(a) for a in alphas],
            [float(b) for b in betas],
            [str(l) for l in lvls],
            str(hr_str),
            mcmc_samples=int(mcmc_samples),
            mcmc_burnin=int(mcmc_burnin),
            bridge_samples=int(bridge_samples),
            ci_level=0.95,
            seed=int(seed),
        )
    except Exception as exc:
        msg = str(exc)
        if "do not match known levels" in msg:
            raise ValueError(
                "Factor level names in 'Order Restricted Hypotheses' do not match the factor levels in the data."
            ) from exc
        raise ValueError(msg) from exc
    return {
        "log_marglik": float(res["log_marglik"]),
        "marglik_error": float(res["marglik_error"]),
        "marglik_pct_error": float(res["marglik_pct_error"]),
        "log_marglik_null": float(res["log_marglik_null"]),
        "log_marglik_encompassing": float(res["log_marglik_encompassing"]),
    }


@jasp.step(cache="always")
def _inf_binom_fit_step(
    succ: list[int],
    trials: list[int],
    alphas: list[float],
    betas: list[float],
    lvls: list[str],
    hr_str: str,
    mcmc_samples: int,
    mcmc_burnin: int,
    bridge_samples: int,
    seed: int,
) -> dict[str, Any]:
    return _inf_binom_fit_impl(
        succ,
        trials,
        alphas,
        betas,
        lvls,
        hr_str,
        mcmc_samples,
        mcmc_burnin,
        bridge_samples,
        seed,
    )


def _inf_mult_seq_base_impl(
    indiv_chr: list[str],
    lvls: list[str],
    alphas: list[float],
    n_steps: int,
    mcmc_samples: int,
    mcmc_burnin: int,
    bridge_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    jb = import_jaspbayes()
    steps = _compute_steps(len(indiv_chr), n_steps)
    lvls_map = {lv: i for i, lv in enumerate(lvls)}
    base_syn = ",".join(lvls)
    out: list[dict[str, Any]] = []
    for st in steps:
        jasp.check_cancelled()
        cnts = [0] * len(lvls)
        for item in indiv_chr[:st]:
            cnts[lvls_map[item]] += 1
        try:
            m0 = jb.informed_multinomial_bf(
                cnts,
                alphas,
                lvls,
                base_syn,
                mcmc_samples=int(mcmc_samples),
                mcmc_burnin=int(mcmc_burnin),
                bridge_samples=int(bridge_samples),
                ci_level=0.95,
                seed=int(seed),
            )
            lml_h0 = float(m0["log_marglik_null"])
            lml_he = float(m0["log_marglik_encompassing"])
        except Exception:
            lml_h0 = float("nan")
            lml_he = float("nan")
        out.append({"step": st, "null": lml_h0, "encompassing": lml_he})
    return out


@jasp.step(cache="always")
def _inf_mult_seq_base_step(
    indiv_chr: list[str],
    lvls: list[str],
    alphas: list[float],
    n_steps: int,
    mcmc_samples: int,
    mcmc_burnin: int,
    bridge_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    return _inf_mult_seq_base_impl(
        indiv_chr, lvls, alphas, n_steps, mcmc_samples, mcmc_burnin, bridge_samples, seed
    )


def _inf_mult_seq_model_impl(
    indiv_chr: list[str],
    lvls: list[str],
    hr_str: str,
    alphas: list[float],
    n_steps: int,
    mcmc_samples: int,
    mcmc_burnin: int,
    bridge_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    jb = import_jaspbayes()
    steps = _compute_steps(len(indiv_chr), n_steps)
    lvls_map = {lv: i for i, lv in enumerate(lvls)}
    out: list[dict[str, Any]] = []
    for st in steps:
        jasp.check_cancelled()
        cnts = [0] * len(lvls)
        for item in indiv_chr[:st]:
            cnts[lvls_map[item]] += 1
        try:
            mr = jb.informed_multinomial_bf(
                cnts,
                alphas,
                lvls,
                str(hr_str),
                mcmc_samples=int(mcmc_samples),
                mcmc_burnin=int(mcmc_burnin),
                bridge_samples=int(bridge_samples),
                ci_level=0.95,
                seed=int(seed),
            )
            lml_hr = float(mr["log_marglik"])
        except Exception:
            lml_hr = float("nan")
        out.append({"step": st, "marglik": lml_hr})
    return out


@jasp.step(cache="always")
def _inf_mult_seq_model_step(
    indiv_chr: list[str],
    lvls: list[str],
    hr_str: str,
    alphas: list[float],
    n_steps: int,
    mcmc_samples: int,
    mcmc_burnin: int,
    bridge_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    return _inf_mult_seq_model_impl(
        indiv_chr,
        lvls,
        hr_str,
        alphas,
        n_steps,
        mcmc_samples,
        mcmc_burnin,
        bridge_samples,
        seed,
    )


def _inf_binom_seq_base_impl(
    indiv_fac: list[str],
    indiv_succ: list[int],
    lvls: list[str],
    a_vec: list[float],
    b_vec: list[float],
    n_steps: int,
    mcmc_samples: int,
    mcmc_burnin: int,
    bridge_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    jb = import_jaspbayes()
    steps = _compute_steps(len(indiv_fac), n_steps)
    lvls_map = {lv: i for i, lv in enumerate(lvls)}
    base_syn = ",".join(lvls)
    out: list[dict[str, Any]] = []
    for st in steps:
        jasp.check_cancelled()
        succ_v = [0] * len(lvls)
        size_v = [0] * len(lvls)
        for f_val, s_val in zip(indiv_fac[:st], indiv_succ[:st]):
            idx = lvls_map[f_val]
            size_v[idx] += 1
            succ_v[idx] += int(s_val)
        try:
            m0 = jb.informed_binomial_bf(
                succ_v,
                size_v,
                a_vec,
                b_vec,
                lvls,
                base_syn,
                mcmc_samples=int(mcmc_samples),
                mcmc_burnin=int(mcmc_burnin),
                bridge_samples=int(bridge_samples),
                ci_level=0.95,
                seed=int(seed),
            )
            lml_h0 = float(m0["log_marglik_null"])
            lml_he = float(m0["log_marglik_encompassing"])
        except Exception:
            lml_h0 = float("nan")
            lml_he = float("nan")
        out.append({"step": st, "null": lml_h0, "encompassing": lml_he})
    return out


@jasp.step(cache="always")
def _inf_binom_seq_base_step(
    indiv_fac: list[str],
    indiv_succ: list[int],
    lvls: list[str],
    a_vec: list[float],
    b_vec: list[float],
    n_steps: int,
    mcmc_samples: int,
    mcmc_burnin: int,
    bridge_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    return _inf_binom_seq_base_impl(
        indiv_fac,
        indiv_succ,
        lvls,
        a_vec,
        b_vec,
        n_steps,
        mcmc_samples,
        mcmc_burnin,
        bridge_samples,
        seed,
    )


def _inf_binom_seq_model_impl(
    indiv_fac: list[str],
    indiv_succ: list[int],
    lvls: list[str],
    hr_str: str,
    a_vec: list[float],
    b_vec: list[float],
    n_steps: int,
    mcmc_samples: int,
    mcmc_burnin: int,
    bridge_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    jb = import_jaspbayes()
    steps = _compute_steps(len(indiv_fac), n_steps)
    lvls_map = {lv: i for i, lv in enumerate(lvls)}
    out: list[dict[str, Any]] = []
    for st in steps:
        jasp.check_cancelled()
        succ_v = [0] * len(lvls)
        size_v = [0] * len(lvls)
        for f_val, s_val in zip(indiv_fac[:st], indiv_succ[:st]):
            idx = lvls_map[f_val]
            size_v[idx] += 1
            succ_v[idx] += int(s_val)
        try:
            mr = jb.informed_binomial_bf(
                succ_v,
                size_v,
                a_vec,
                b_vec,
                lvls,
                str(hr_str),
                mcmc_samples=int(mcmc_samples),
                mcmc_burnin=int(mcmc_burnin),
                bridge_samples=int(bridge_samples),
                ci_level=0.95,
                seed=int(seed),
            )
            lml_hr = float(mr["log_marglik"])
        except Exception:
            lml_hr = float("nan")
        out.append({"step": st, "marglik": lml_hr})
    return out


@jasp.step(cache="always")
def _inf_binom_seq_model_step(
    indiv_fac: list[str],
    indiv_succ: list[int],
    lvls: list[str],
    hr_str: str,
    a_vec: list[float],
    b_vec: list[float],
    n_steps: int,
    mcmc_samples: int,
    mcmc_burnin: int,
    bridge_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    return _inf_binom_seq_model_impl(
        indiv_fac,
        indiv_succ,
        lvls,
        hr_str,
        a_vec,
        b_vec,
        n_steps,
        mcmc_samples,
        mcmc_burnin,
        bridge_samples,
        seed,
    )


def _emit_summary_table(
    report: jasp.Report,
    type_lbl: str,
    m0: dict[str, Any],
    rest_fits: list[dict[str, Any]],
    pmp_map: dict[str, float],
    opts: InformedMultinomialTestBayesianOptions | InformedBinomialTestBayesianOptions,
) -> None:
    rows_list: list[dict[str, Any]] = []
    if opts.include_null_model:
        rows_list.append(
            {
                "model": "Null",
                "marglik": m0["log_marglik_null"],
                "marglik_error": None,
                "marglik_prec": None,
                "prior_w": pmp_map.get("Null", 1.0),
            }
        )
    if opts.include_encompassing_model:
        rows_list.append(
            {
                "model": "Encompassing",
                "marglik": m0["log_marglik_encompassing"],
                "marglik_error": None,
                "marglik_prec": None,
                "prior_w": pmp_map.get("Encompassing", 1.0),
            }
        )
    for rf in rest_fits:
        mod = rf["model"]
        if mod is None:
            continue
        rows_list.append(
            {
                "model": rf["name"],
                "marglik": mod["log_marglik"],
                "marglik_error": mod["marglik_error"],
                "marglik_prec": mod["marglik_pct_error"],
                "prior_w": pmp_map.get(rf["name"], 1.0),
            }
        )

    if not rows_list:
        report.callout(
            "hint",
            "Include at least one hypothesis (Null, Encompassing, or Order Restricted).",
            level="info",
            title=f"Bayesian evaluation of {type_lbl} order constraints",
        )
        return

    mod_nms = [r["model"] for r in rows_list]
    logmls = [float(r["marglik"]) for r in rows_list]
    priors_raw = np.array([float(r["prior_w"]) for r in rows_list], dtype=np.float64)
    priors = (priors_raw / float(np.sum(priors_raw))).tolist()
    post_p = _post_probs_from_logml(logmls, priors).tolist()

    cmp_mod = _select_bf_comparison(opts, mod_nms)
    ref_logml = logmls[mod_nms.index(cmp_mod)]
    bf_incl: list[float | None] = []
    if len(mod_nms) > 1:
        for p_post, p_prior in zip(post_p, priors):
            num = p_post / max(1e-300, 1.0 - p_post)
            den = p_prior / max(1e-300, 1.0 - p_prior)
            bf_incl.append(num / den)
    else:
        bf_incl = [None] * len(mod_nms)

    lbf10 = [lm - ref_logml for lm in logmls]
    bf10 = [safe_exp(l) for l in lbf10]
    bf_lbl = bf_col_label(opts.bayes_factor_type, "twoSided")

    cols = [
        jasp.TableColumn(key="model", label="", type="string"),
        jasp.TableColumn(key="marglik", label="Log marglik", type="number"),
        jasp.TableColumn(key="marglik_error", label="Error", type="number"),
        jasp.TableColumn(key="marglik_prec", label="Error %", type="number"),
        jasp.TableColumn(key="prior_prob", label="P(M)", type="number"),
        jasp.TableColumn(key="post_prob", label="P(M|Data)", type="number"),
        jasp.TableColumn(key="bf_inclusion", label="BFₘ", type="number"),
        jasp.TableColumn(key="bf", label=bf_lbl, type="number"),
    ]
    rows = []
    for i, r in enumerate(rows_list):
        rows.append(
            {
                "model": mod_nms[i],
                "marglik": logmls[i],
                "marglik_error": r["marglik_error"],
                "marglik_prec": r["marglik_prec"],
                "prior_prob": priors[i],
                "post_prob": post_p[i],
                "bf_inclusion": bf_incl[i],
                "bf": recode_bf(bf10[i], opts.bayes_factor_type, log_bf10=lbf10[i]),
            }
        )

    fns = [
        f"Model in each row (denoted as '1') is compared to the {cmp_mod} (denoted as 0)."
    ]
    if not rest_fits or all(rf["model"] is None for rf in rest_fits):
        fns.append(
            "Specify informed hypothesis tests in the 'Order Restricted Hypotheses' section."
        )
    report.table(
        "summary",
        f"Bayesian evaluation of {type_lbl} order constraints",
        columns=cols,
        rows=rows,
        footnotes=make_footnotes(fns),
    )


def _emit_sequential_plots(
    report: jasp.Report,
    seq_rows: list[dict[str, Any]],
    pmp_map: dict[str, float],
    opts: InformedMultinomialTestBayesianOptions | InformedBinomialTestBayesianOptions,
) -> None:
    filtered = [
        r
        for r in seq_rows
        if (opts.include_null_model or r["model"] != "Null")
        and (opts.include_encompassing_model or r["model"] != "Encompassing")
    ]
    mods = list(dict.fromkeys(r["model"] for r in filtered))
    if len(mods) < 2:
        report.callout(
            "seq_hint",
            "At least two active models are required for sequential analysis.",
            level="warning",
            title="Sequential analysis",
        )
        return

    if opts.sequential_analysis_plot_type == "bayesFactor":
        cmp_mod = _select_bf_comparison(opts, mods)
        ref_by_step = {
            r["step"]: r["marglik"] for r in filtered if r["model"] == cmp_mod
        }
        for hyp in mods:
            if hyp == cmp_mod:
                continue
            h_rows = [r for r in filtered if r["model"] == hyp]
            steps_all = [0]
            lbfs_all = [0.0]
            for r in h_rows:
                st = int(r["step"])
                ref_ml = ref_by_step.get(st, float("nan"))
                lbf = float(r["marglik"]) - float(ref_ml)
                if math.isfinite(lbf):
                    steps_all.append(st)
                    lbfs_all.append(lbf)
            if len(steps_all) < 2:
                continue
            bfs_all = [safe_exp(l) for l in lbfs_all]
            spec_sq = jg.bf_sequential(
                n=steps_all,
                bf10=bfs_all,
                log_bf10=lbfs_all,
                hypothesis="two-sided",
                bf_type=opts.bayes_factor_type,
                show_pizza=True,
                width=opts.plot_width,
                height=opts.plot_height,
            )
            report.plot(
                f"plots/sequential_{clean_id(hyp)}",
                f"Sequential Analysis — {hyp} vs. {cmp_mod}",
                spec_sq,
                width=opts.plot_width,
                height=opts.plot_height,
            )
    else:
        priors_raw = np.array([pmp_map.get(m, 1.0) for m in mods], dtype=np.float64)
        priors = (priors_raw / float(np.sum(priors_raw))).tolist()
        steps_u = sorted({int(r["step"]) for r in filtered})
        all_steps: list[int] = [0] * len(mods)
        all_probs: list[float] = list(priors)
        all_mods: list[str] = list(mods)
        for st in steps_u:
            by_m = {r["model"]: r["marglik"] for r in filtered if int(r["step"]) == st}
            ll = [float(by_m.get(m, float("nan"))) for m in mods]
            if any(not math.isfinite(v) for v in ll):
                continue
            pp = _post_probs_from_logml(ll, priors).tolist()
            all_steps.extend([st] * len(mods))
            all_probs.extend(pp)
            all_mods.extend(mods)
        spec_sp = plot_sequential_probs(
            step=all_steps,
            prob=all_probs,
            model=all_mods,
            x_title="Observation",
            y_title="Posterior probability",
            legend_title="Model",
            width=opts.plot_width,
            height=opts.plot_height,
        )
        report.plot(
            "plots/sequential_probs",
            "Sequential Analysis",
            spec_sp,
            width=opts.plot_width,
            height=opts.plot_height,
        )


@jasp.analysis("InformedMultinomialTestBayesian")
def informed_multinomial_test_bayesian(
    data: jasp.Dataset, opts: InformedMultinomialTestBayesianOptions
) -> jasp.Report:
    """Informed Bayesian Multinomial Test powered by `jaspbayes_rs.informed_multinomial_bf`."""
    report = jasp.Report()
    if not opts.factor:
        report.callout(
            "hint",
            "Select a Factor to run the Informed Bayesian Multinomial Test.",
            level="info",
            title="Informed Bayesian Multinomial Test",
        )
        return report

    fac_col = opts.factor
    cnt_col = opts.count
    fac_disp = data.display_name(fac_col)
    req = [c for c in dict.fromkeys([fac_col, cnt_col]) if c]
    df = data.select(req).to_polars()

    fac_series = df.get_column(fac_col)
    fac_is_num = is_numeric_dtype(fac_series.dtype)
    fac_level_order = series_factor_levels(fac_series)
    fac_labels = series_to_factor_labels(fac_series)
    keep = [v is not None for v in fac_labels]
    cnt_arr: np.ndarray | None = None
    if cnt_col:
        cnt_arr = series_to_numeric(df.get_column(cnt_col))
        if np.any(np.isinf(cnt_arr)):
            raise ValueError("Counts must not contain infinite values.")
        finite_c = cnt_arr[np.isfinite(cnt_arr)]
        if np.any(finite_c < 0.0):
            raise ValueError("Counts must be non-negative.")
        keep = [k and bool(np.isfinite(c)) for k, c in zip(keep, cnt_arr)]

    kept_idx = [i for i, ok in enumerate(keep) if ok]
    if not kept_idx:
        raise ValueError("No valid observations found.")

    prior_parsed = opts.prior_counts
    indiv_chr: list[str] | None = None

    if cnt_col:
        assert cnt_arr is not None
        f_chr = [str(fac_labels[i]) for i in kept_idx]
        if len(set(f_chr)) != len(f_chr):
            raise ValueError(
                "Invalid counts: each row must represent a unique level of the factor."
            )
        cnts = np.array([cnt_arr[i] for i in kept_idx], dtype=np.float64)
        if np.any(cnts < 0.0) or np.any(cnts != np.round(cnts)) or float(np.sum(cnts)) <= 0.0:
            raise ValueError("Counts must be non-negative integers summing to > 0.")
        lvls = sorted_levels(f_chr, numeric=fac_is_num, level_order=fac_level_order)
        if lvls != f_chr:
            pos = {lv: i for i, lv in enumerate(f_chr)}
            cnts = cnts[[pos[lv] for lv in lvls]]
        counts_vec = [int(round(x)) for x in cnts.tolist()]
    else:
        indiv_chr = [str(fac_labels[i]) for i in kept_idx]
        lvls = sorted_levels(indiv_chr, numeric=fac_is_num, level_order=fac_level_order)
        cmap = {lv: 0 for lv in lvls}
        for item in indiv_chr:
            cmap[item] += 1
        counts_vec = [cmap[lv] for lv in lvls]

    nlev = len(lvls)
    if nlev < 2:
        raise ValueError("Factor must have at least 2 levels.")

    alphas = [1.0] * nlev
    if prior_parsed:
        parsed_a = _parse_dirichlet_priors(
            prior_parsed[0], lvls, label="Dirichlet prior counts"
        )
        if parsed_a is not None:
            alphas = parsed_a

    pmp_map = _parse_prior_model_probs(opts.prior_model_probability)
    models_parsed = opts.models
    seed_val = int(opts.seed) if opts.set_seed else 42
    mult_fit_fn = _inf_mult_fit_step if opts.set_seed else _inf_mult_fit_impl

    m0 = mult_fit_fn(
        counts_vec,
        alphas,
        lvls,
        ",".join(lvls),
        opts.mcmc_samples,
        opts.mcmc_burnin,
        opts.bridge_samples,
        seed_val,
    )
    rest_fits: list[dict[str, Any]] = []
    for md in models_parsed:
        if not md["syntax"]:
            rest_fits.append({"name": md["modelName"], "model": None})
        else:
            mr = mult_fit_fn(
                counts_vec,
                alphas,
                lvls,
                md["syntax"],
                opts.mcmc_samples,
                opts.mcmc_burnin,
                opts.bridge_samples,
                seed_val,
            )
            rest_fits.append({"name": md["modelName"], "model": mr})

    _emit_summary_table(report, "multinomial", m0, rest_fits, pmp_map, opts)

    is_cnt = opts.descriptives_display == "counts"
    n_sum = float(sum(counts_vec))
    obs_vals = (
        [float(c) for c in counts_vec]
        if is_cnt
        else [float(c) / n_sum for c in counts_vec]
    )
    if opts.descriptives_table:
        d_cols = [
            jasp.TableColumn(key="fact", label=fac_disp, type="string"),
            jasp.TableColumn(
                key="observed",
                label="Observed counts" if is_cnt else "Observed proportions",
                type="int" if is_cnt else "number",
            ),
        ]
        d_rows = [
            {"fact": lvls[i], "observed": counts_vec[i] if is_cnt else obs_vals[i]}
            for i in range(nlev)
        ]
        report.table("descriptives", "Descriptives", columns=d_cols, rows=d_rows)

    if opts.descriptives_plot:
        spec_dp = plot_category_bars(
            categories=lvls,
            values=obs_vals,
            x_label=fac_disp,
            y_label="Observed Counts" if is_cnt else "Observed Proportions",
            width=opts.plot_width,
            height=opts.plot_height,
        )
        report.plot(
            "plots/descriptives",
            "Descriptives plot",
            spec_dp,
            width=opts.plot_width,
            height=opts.plot_height,
        )

    if opts.posterior_plot:
        ci_cov = opts.posterior_plot_ci_coverage
        tail = 0.5 * (1.0 - ci_cov)
        sum_xa = sum(a + c for a, c in zip(alphas, counts_vec))
        meds: list[float] = []
        los: list[float] = []
        his: list[float] = []
        for a, c in zip(alphas, counts_vec):
            ai = a + c
            bi = max(sum_xa - ai, 1e-12)
            qs = stats.beta.ppf([tail, 0.5, 1.0 - tail], ai, bi)
            los.append(float(qs[0]))
            meds.append(float(qs[1]))
            his.append(float(qs[2]))
        spec_pp = plot_category_bars(
            categories=lvls,
            values=meds,
            ci_lower=los,
            ci_upper=his,
            x_label=fac_disp,
            y_label="Estimated Proportions",
            ci_level=ci_cov,
            width=opts.plot_width,
            height=opts.plot_height,
        )
        report.plot(
            "plots/posterior",
            "Unrestricted posterior plot",
            spec_pp,
            width=opts.plot_width,
            height=opts.plot_height,
        )

    if opts.sequential_analysis_plot:
        if indiv_chr is None:
            report.callout(
                "seq_agg",
                "Sequential analysis requires individual-level observations (no Counts variable).",
                level="info",
                title="Sequential analysis",
            )
        else:
            base_fn = _inf_mult_seq_base_step if opts.set_seed else _inf_mult_seq_base_impl
            model_fn = _inf_mult_seq_model_step if opts.set_seed else _inf_mult_seq_model_impl
            base_seq = base_fn(
                indiv_chr,
                lvls,
                alphas,
                opts.sequential_analysis_number_of_steps,
                opts.mcmc_samples,
                opts.mcmc_burnin,
                opts.bridge_samples,
                seed_val,
            )
            model_seqs: list[tuple[str, dict[int, float]]] = []
            for md in models_parsed:
                sx = md["syntax"]
                if not sx:
                    continue
                ms = model_fn(
                    indiv_chr,
                    lvls,
                    sx,
                    alphas,
                    opts.sequential_analysis_number_of_steps,
                    opts.mcmc_samples,
                    opts.mcmc_burnin,
                    opts.bridge_samples,
                    seed_val,
                )
                model_seqs.append((md["modelName"], {int(r["step"]): float(r["marglik"]) for r in ms}))
            seq_rows: list[dict[str, Any]] = []
            for br in base_seq:
                st = int(br["step"])
                seq_rows.append({"model": "Null", "marglik": float(br["null"]), "step": st})
                seq_rows.append(
                    {"model": "Encompassing", "marglik": float(br["encompassing"]), "step": st}
                )
                for mname, by_step in model_seqs:
                    seq_rows.append({"model": mname, "marglik": by_step[st], "step": st})
            _emit_sequential_plots(report, seq_rows, pmp_map, opts)

    return report


@jasp.analysis("InformedBinomialTestBayesian")
def informed_binomial_test_bayesian(
    data: jasp.Dataset, opts: InformedBinomialTestBayesianOptions
) -> jasp.Report:
    """Informed Bayesian Multi-Binomial Test powered by `jaspbayes_rs.informed_binomial_bf`."""
    report = jasp.Report()
    fac_col = opts.factor
    suc_col = opts.successes
    siz_col = opts.sample_size

    if not fac_col or not suc_col:
        report.callout(
            "hint",
            "Assign Factor and Successes (and optionally Sample Size) to run the Informed Binomial Test.",
            level="info",
            title="Informed Bayesian Multi-Binomial Test",
        )
        return report

    fac_disp = data.display_name(fac_col)
    req = [c for c in dict.fromkeys([fac_col, suc_col, siz_col]) if c]
    df = data.select(req).to_polars()

    fac_series = df.get_column(fac_col)
    fac_is_num = is_numeric_dtype(fac_series.dtype)
    fac_level_order = series_factor_levels(fac_series)
    fac_labels = series_to_factor_labels(fac_series)
    prior_parsed = opts.prior_counts
    indiv_fac: list[str] | None = None
    indiv_succ_bin: list[int] | None = None

    if siz_col:
        succ_arr = series_to_numeric(df.get_column(suc_col))
        size_arr = series_to_numeric(df.get_column(siz_col))
        if np.any(np.isinf(succ_arr)) or np.any(np.isinf(size_arr)):
            raise ValueError("Successes and sample size must not contain infinite values.")
        if np.any(succ_arr[np.isfinite(succ_arr)] < 0.0) or np.any(size_arr[np.isfinite(size_arr)] < 0.0):
            raise ValueError("Successes and sample size must not contain negative values.")
        kept_idx = [
            i
            for i in range(df.height)
            if fac_labels[i] is not None
            and np.isfinite(succ_arr[i])
            and np.isfinite(size_arr[i])
        ]
        if not kept_idx:
            raise ValueError("No valid observations found.")
        f_chr = [str(fac_labels[i]) for i in kept_idx]
        if len(set(f_chr)) != len(f_chr):
            raise ValueError(
                "Factor must contain unique levels that map successes to sample size."
            )
        succ_f = np.array([succ_arr[i] for i in kept_idx], dtype=np.float64)
        size_f = np.array([size_arr[i] for i in kept_idx], dtype=np.float64)
        if np.any(succ_f < 0.0) or np.any(succ_f != np.round(succ_f)):
            raise ValueError(
                "Invalid successes: variable must contain only non-negative integer values."
            )
        if np.any(size_f <= 0.0) or np.any(size_f != np.round(size_f)):
            raise ValueError(
                "Invalid sample size: variable must contain only positive integer values."
            )
        if np.any(succ_f > size_f):
            raise ValueError("Sample size must be >= the number of successes.")

        lvls = sorted_levels(f_chr, numeric=fac_is_num, level_order=fac_level_order)
        if lvls != f_chr:
            pos = {lv: i for i, lv in enumerate(f_chr)}
            perm = [pos[lv] for lv in lvls]
            succ_f = succ_f[perm]
            size_f = size_f[perm]
        succ_v = [int(round(x)) for x in succ_f.tolist()]
        size_v = [int(round(x)) for x in size_f.tolist()]
    else:
        suc_series = df.get_column(suc_col)
        suc_labels = series_to_factor_labels(suc_series)
        kept_idx = [
            i
            for i in range(df.height)
            if fac_labels[i] is not None and suc_labels[i] is not None
        ]
        if not kept_idx:
            raise ValueError("No valid observations found.")
        indiv_fac = [str(fac_labels[i]) for i in kept_idx]
        indiv_suc_str = [str(suc_labels[i]) for i in kept_idx]
        lvls = sorted_levels(indiv_fac, numeric=fac_is_num, level_order=fac_level_order)
        s_lvls = sorted_levels(
            indiv_suc_str,
            numeric=is_numeric_dtype(suc_series.dtype),
            level_order=series_factor_levels(suc_series),
        )
        if len(s_lvls) != 2:
            raise ValueError(
                "The Successes variable must have exactly two levels when Sample Size is omitted."
            )
        pos_lbl = s_lvls[1]
        indiv_succ_bin = [1 if s == pos_lbl else 0 for s in indiv_suc_str]
        cmap_s = {lv: 0 for lv in lvls}
        cmap_n = {lv: 0 for lv in lvls}
        for fv, sb in zip(indiv_fac, indiv_succ_bin):
            cmap_n[fv] += 1
            cmap_s[fv] += sb
        succ_v = [cmap_s[lv] for lv in lvls]
        size_v = [cmap_n[lv] for lv in lvls]

    nlev = len(lvls)
    if nlev < 2:
        raise ValueError("Multi-binomial test requires at least 2 groups.")

    a_vec = [1.0] * nlev
    b_vec = [1.0] * nlev
    if len(prior_parsed) >= 1:
        parsed_a = _parse_dirichlet_priors(prior_parsed[0], lvls, label="Beta prior counts")
        if parsed_a is not None:
            a_vec = parsed_a
    if len(prior_parsed) >= 2:
        parsed_b = _parse_dirichlet_priors(prior_parsed[1], lvls, label="Beta prior counts")
        if parsed_b is not None:
            b_vec = parsed_b

    pmp_map = _parse_prior_model_probs(opts.prior_model_probability)
    models_parsed = opts.models
    seed_val = int(opts.seed) if opts.set_seed else 42
    binom_fit_fn = _inf_binom_fit_step if opts.set_seed else _inf_binom_fit_impl

    m0 = binom_fit_fn(
        succ_v,
        size_v,
        a_vec,
        b_vec,
        lvls,
        ",".join(lvls),
        opts.mcmc_samples,
        opts.mcmc_burnin,
        opts.bridge_samples,
        seed_val,
    )
    rest_fits: list[dict[str, Any]] = []
    for md in models_parsed:
        if not md["syntax"]:
            rest_fits.append({"name": md["modelName"], "model": None})
        else:
            mr = binom_fit_fn(
                succ_v,
                size_v,
                a_vec,
                b_vec,
                lvls,
                md["syntax"],
                opts.mcmc_samples,
                opts.mcmc_burnin,
                opts.bridge_samples,
                seed_val,
            )
            rest_fits.append({"name": md["modelName"], "model": mr})

    _emit_summary_table(report, "binomial", m0, rest_fits, pmp_map, opts)

    is_cnt = opts.descriptives_display == "counts"
    obs_vals = (
        [float(s) for s in succ_v]
        if is_cnt
        else [float(s) / float(n) for s, n in zip(succ_v, size_v)]
    )
    if opts.descriptives_table:
        d_cols = [
            jasp.TableColumn(key="fact", label=fac_disp, type="string"),
            jasp.TableColumn(
                key="observed",
                label="Observed counts" if is_cnt else "Observed proportions",
                type="int" if is_cnt else "number",
            ),
            jasp.TableColumn(key="size", label="Sample size", type="int"),
        ]
        d_rows = [
            {
                "fact": lvls[i],
                "observed": succ_v[i] if is_cnt else obs_vals[i],
                "size": size_v[i],
            }
            for i in range(nlev)
        ]
        report.table("descriptives", "Descriptives", columns=d_cols, rows=d_rows)

    if opts.descriptives_plot:
        spec_dp = plot_category_bars(
            categories=lvls,
            values=obs_vals,
            totals=[float(n) for n in size_v] if is_cnt else None,
            x_label=fac_disp,
            y_label="Observed Counts" if is_cnt else "Observed Proportions",
            width=opts.plot_width,
            height=opts.plot_height,
        )
        report.plot(
            "plots/descriptives",
            "Descriptives plot",
            spec_dp,
            width=opts.plot_width,
            height=opts.plot_height,
        )

    if opts.posterior_plot:
        ci_cov = opts.posterior_plot_ci_coverage
        tail = 0.5 * (1.0 - ci_cov)
        est_p: list[float] = []
        lo_p: list[float] = []
        hi_p: list[float] = []
        for a, b, s, n in zip(a_vec, b_vec, succ_v, size_v):
            pa = a + s
            pb = b + (n - s)
            est_p.append(pa / (pa + pb))
            lo_p.append(float(stats.beta.ppf(tail, pa, pb)))
            hi_p.append(float(stats.beta.ppf(1.0 - tail, pa, pb)))
        spec_pp = plot_category_bars(
            categories=lvls,
            values=est_p,
            ci_lower=lo_p,
            ci_upper=hi_p,
            x_label=fac_disp,
            y_label="Estimated Proportions",
            ci_level=ci_cov,
            width=opts.plot_width,
            height=opts.plot_height,
        )
        report.plot(
            "plots/posterior",
            "Unrestricted posterior plot",
            spec_pp,
            width=opts.plot_width,
            height=opts.plot_height,
        )

    if opts.sequential_analysis_plot:
        if indiv_fac is None or indiv_succ_bin is None:
            report.callout(
                "seq_agg",
                "Sequential analysis requires individual-level observations (omit Sample Size).",
                level="info",
                title="Sequential analysis",
            )
        else:
            base_fn = _inf_binom_seq_base_step if opts.set_seed else _inf_binom_seq_base_impl
            model_fn = _inf_binom_seq_model_step if opts.set_seed else _inf_binom_seq_model_impl
            base_seq = base_fn(
                indiv_fac,
                indiv_succ_bin,
                lvls,
                a_vec,
                b_vec,
                opts.sequential_analysis_number_of_steps,
                opts.mcmc_samples,
                opts.mcmc_burnin,
                opts.bridge_samples,
                seed_val,
            )
            model_seqs: list[tuple[str, dict[int, float]]] = []
            for md in models_parsed:
                sx = md["syntax"]
                if not sx:
                    continue
                ms = model_fn(
                    indiv_fac,
                    indiv_succ_bin,
                    lvls,
                    sx,
                    a_vec,
                    b_vec,
                    opts.sequential_analysis_number_of_steps,
                    opts.mcmc_samples,
                    opts.mcmc_burnin,
                    opts.bridge_samples,
                    seed_val,
                )
                model_seqs.append((md["modelName"], {int(r["step"]): float(r["marglik"]) for r in ms}))
            seq_rows: list[dict[str, Any]] = []
            for br in base_seq:
                st = int(br["step"])
                seq_rows.append({"model": "Null", "marglik": float(br["null"]), "step": st})
                seq_rows.append(
                    {"model": "Encompassing", "marglik": float(br["encompassing"]), "step": st}
                )
                for mname, by_step in model_seqs:
                    seq_rows.append({"model": mname, "marglik": by_step[st], "step": st})
            _emit_sequential_plots(report, seq_rows, pmp_map, opts)

    return report
