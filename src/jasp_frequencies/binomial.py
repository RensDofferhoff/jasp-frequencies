"""Classical and Bayesian Binomial Tests (`BinomialTest`, `BinomialTestBayesian`)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp
import jasp_graphs as jg

from ._common import (
    AlternativeQML,
    bf_col_label,
    clean_id,
    coerce_single_str,
    coerce_str_list,
    import_jaspbayes,
    is_numeric_dtype,
    make_footnotes,
    normalize_ci_level,
    parse_formula_num,
    raw_formula_str,
    recode_bf,
    safe_exp,
    series_factor_levels,
    series_to_factor_labels,
    series_to_numeric,
    sorted_levels,
    to_jg_hypothesis,
    to_scipy_alternative,
    vovk_sellke_mpr,
)
from .plots import plot_binom_descriptives, plot_prior_posterior_at


class BinomialTestOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    variables: list[str] = Field(default_factory=list)
    counts: str = ""
    test_value: Any = Field(default="0.5", alias="testValue")
    alternative: AlternativeQML = "twoSided"
    ci: bool = False
    ci_level: float = Field(default=0.95, alias="ciLevel", gt=0.0, lt=1.0)
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    descriptives_plot: bool = Field(default=False, alias="descriptivesPlot")
    descriptives_plot_ci_level: float = Field(
        default=0.95, alias="descriptivesPlotCiLevel", gt=0.0, lt=1.0
    )
    plot_width: int = Field(default=480, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=320, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "variables" in out:
            out["variables"] = coerce_str_list(out["variables"])
        if "counts" in out:
            out["counts"] = coerce_single_str(out["counts"])
        for k in ("ciLevel", "ci_level", "descriptivesPlotCiLevel", "descriptives_plot_ci_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


class BinomialTestBayesianOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    variables: list[str] = Field(default_factory=list)
    counts: str = ""
    test_value: Any = Field(default="0.5", alias="testValue")
    alternative: AlternativeQML = "twoSided"
    prior_a: Any = Field(default="1", alias="priorA")
    prior_b: Any = Field(default="1", alias="priorB")
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    prior_posterior_plot: bool = Field(default=False, alias="priorPosteriorPlot")
    prior_posterior_plot_additional_info: bool = Field(
        default=True, alias="priorPosteriorPlotAdditionalInfo"
    )
    bf_sequential_plot: bool = Field(default=False, alias="bfSequentialPlot")
    descriptives_plot: bool = Field(default=False, alias="descriptivesPlot")
    descriptives_plot_ci_level: float = Field(
        default=0.95, alias="descriptivesPlotCiLevel", gt=0.0, lt=1.0
    )
    plot_width: int = Field(default=480, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=320, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "variables" in out:
            out["variables"] = coerce_str_list(out["variables"])
        if "counts" in out:
            out["counts"] = coerce_single_str(out["counts"])
        for k in ("descriptivesPlotCiLevel", "descriptives_plot_ci_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


def _validate_binom_counts(cnt_arr: np.ndarray) -> np.ndarray:
    if np.any(np.isinf(cnt_arr)):
        raise ValueError("Counts must not contain infinite values.")
    if np.any(np.isnan(cnt_arr)):
        raise ValueError("Counts must not contain missing values.")
    if np.any(cnt_arr < 0.0):
        raise ValueError("Counts must not contain negative values.")
    if np.any(cnt_arr != np.round(cnt_arr)):
        raise ValueError("Counts must contain only integer values.")
    return np.rint(cnt_arr).astype(np.int64)


def _validate_binom_inputs(
    test_val: float,
    alternative: str,
    prior_a: float | None = None,
    prior_b: float | None = None,
) -> None:
    if not math.isfinite(test_val) or test_val < 0.0 or test_val > 1.0:
        raise ValueError("Test value must be between 0 and 1.")
    if test_val == 1.0 and alternative == "greater":
        raise ValueError(
            "Cannot test the hypothesis that the proportion is greater than 1."
        )
    if test_val == 0.0 and alternative == "less":
        raise ValueError("Cannot test the hypothesis that the proportion is less than 0.")
    if prior_a is not None and (not math.isfinite(prior_a) or prior_a <= 0.0):
        raise ValueError("Beta prior parameter a must be > 0.")
    if prior_b is not None and (not math.isfinite(prior_b) or prior_b <= 0.0):
        raise ValueError("Beta prior parameter b must be > 0.")


@jasp.step(cache="auto")
def _binom_test_step(
    counts: int, n_tot: int, test_val: float, alt_scipy: str
) -> dict[str, Any]:
    res = stats.binomtest(k=int(counts), n=int(n_tot), p=float(test_val), alternative=alt_scipy)
    return {
        "counts": int(counts),
        "total": int(n_tot),
        "proportion": float(counts) / float(n_tot),
        "p": float(res.pvalue),
    }


@jasp.step(cache="auto")
def _binom_ci_step(
    counts: int, n_tot: int, alt_scipy: str, ci_level: float
) -> tuple[float, float]:
    res = stats.binomtest(k=int(counts), n=int(n_tot), alternative=alt_scipy)
    ci = res.proportion_ci(confidence_level=float(ci_level), method="exact")
    return (float(ci.low), float(ci.high))


@jasp.step(cache="auto")
def _binom_bayes_step(
    counts: int,
    n_tot: int,
    theta0: float,
    alt_scipy: str,
    prior_a: float,
    prior_b: float,
) -> dict[str, Any]:
    jb = import_jaspbayes()
    res = jb.binomial_bf(
        int(counts),
        int(n_tot),
        theta0=float(theta0),
        prior_a=float(prior_a),
        prior_b=float(prior_b),
        alternative=alt_scipy,
        ci_level=0.95,
    )
    return {
        "bf10": float(res["bf10"]),
        "log_bf10": float(res["log_bf10"]),
        "post_alpha": float(res["post_alpha"]),
        "post_beta": float(res["post_beta"]),
        "post_median": float(res["post_median"]),
        "ci_lower": float(res["ci_lower"]),
        "ci_upper": float(res["ci_upper"]),
    }


@jasp.step(cache="auto")
def _binom_bayes_seq_step(
    is_level: list[bool],
    theta0: float,
    alt_scipy: str,
    prior_a: float,
    prior_b: float,
) -> dict[str, list[Any]]:
    jb = import_jaspbayes()
    n_tot = len(is_level)
    ns: list[int] = []
    bf10s: list[float] = []
    lbfs: list[float] = []
    cum_c = 0
    for idx, flag in enumerate(is_level, start=1):
        if (idx % 64) == 0:
            jasp.check_cancelled()
        if flag:
            cum_c += 1
        res = jb.binomial_bf(
            cum_c,
            idx,
            theta0=float(theta0),
            prior_a=float(prior_a),
            prior_b=float(prior_b),
            alternative=alt_scipy,
            ci_level=0.95,
        )
        ns.append(idx)
        bf10s.append(float(res["bf10"]))
        lbfs.append(float(res["log_bf10"]))
    return {"n": ns, "bf10": bf10s, "log_bf10": lbfs}


@jasp.step(cache="auto")
def _binom_bayes_pp_data(
    counts: int,
    n_tot: int,
    theta0: float,
    alt: str,
    a: float,
    b: float,
    ci_level: float = 0.95,
    bf_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if a == 1.0 and b == 1.0:
        theta = np.linspace(0.0, 1.0, 600)
    else:
        theta = np.linspace(0.001, 0.999, 600)
    post_a = a + counts
    post_b = b + (n_tot - counts)
    prior = np.zeros_like(theta)
    post = np.zeros_like(theta)

    if bf_summary is None:
        jb = import_jaspbayes()
        bf_summary = jb.binomial_bf(
            int(counts),
            int(n_tot),
            theta0=float(theta0),
            prior_a=float(a),
            prior_b=float(b),
            alternative=to_scipy_alternative(alt),
            ci_level=float(ci_level),
        )

    if alt == "twoSided":
        post = stats.beta.pdf(theta, post_a, post_b)
        prior = stats.beta.pdf(theta, a, b)
        p0 = float(stats.beta.pdf(theta0, a, b))
        q0 = float(stats.beta.pdf(theta0, post_a, post_b))
    elif alt == "greater":
        idx = theta >= theta0
        log_r_post = float(stats.beta.logsf(theta0, post_a, post_b))
        log_r_prior = float(stats.beta.logsf(theta0, a, b))
        with np.errstate(divide="ignore", invalid="ignore"):
            post[idx] = np.exp(stats.beta.logpdf(theta[idx], post_a, post_b) - log_r_post)
            prior[idx] = np.exp(stats.beta.logpdf(theta[idx], a, b) - log_r_prior)
            p0 = safe_exp(float(stats.beta.logpdf(theta0, a, b)) - log_r_prior)
            q0 = safe_exp(float(stats.beta.logpdf(theta0, post_a, post_b)) - log_r_post)
    else:
        idx = theta <= theta0
        log_l_post = float(stats.beta.logcdf(theta0, post_a, post_b))
        log_l_prior = float(stats.beta.logcdf(theta0, a, b))
        with np.errstate(divide="ignore", invalid="ignore"):
            post[idx] = np.exp(stats.beta.logpdf(theta[idx], post_a, post_b) - log_l_post)
            prior[idx] = np.exp(stats.beta.logpdf(theta[idx], a, b) - log_l_prior)
            p0 = safe_exp(float(stats.beta.logpdf(theta0, a, b)) - log_l_prior)
            q0 = safe_exp(float(stats.beta.logpdf(theta0, post_a, post_b)) - log_l_post)

    # Guard edge infinities at 0 or 1 when alpha < 1 or beta < 1
    prior = np.where(np.isfinite(prior), prior, 0.0)
    post = np.where(np.isfinite(post), post, 0.0)
    return {
        "x": theta,
        "prior": prior,
        "post": post,
        "p0": p0 if math.isfinite(p0) else None,
        "q0": q0 if math.isfinite(q0) else None,
        "ci_lo": float(bf_summary["ci_lower"]),
        "median": float(bf_summary["post_median"]),
        "ci_hi": float(bf_summary["ci_upper"]),
    }


@jasp.analysis("BinomialTest")
def binomial_test(data: jasp.Dataset, opts: BinomialTestOptions) -> jasp.Report:
    """Classical Binomial Test."""
    report = jasp.Report()
    vars_list = opts.variables
    if not vars_list:
        report.callout(
            "hint",
            "Select one or more categorical variables to run the Binomial Test.",
            level="info",
            title="Binomial Test",
        )
        return report

    test_val = parse_formula_num(opts.test_value, 0.5, "testValue")
    test_str = raw_formula_str(opts.test_value, test_val)
    _validate_binom_inputs(test_val, opts.alternative)

    alt_scipy = to_scipy_alternative(opts.alternative)
    req = list(dict.fromkeys([*vars_list, *([opts.counts] if opts.counts else [])]))
    df = data.select(req).to_polars()
    cnt_int = (
        _validate_binom_counts(series_to_numeric(df.get_column(opts.counts)))
        if opts.counts
        else None
    )

    cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="variable", label="Variable", type="string"),
        jasp.TableColumn(key="level", label="Level", type="string"),
        jasp.TableColumn(key="counts", label="Counts", type="int"),
        jasp.TableColumn(key="total", label="Total", type="int"),
        jasp.TableColumn(key="proportion", label="Proportion", type="number"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]
    if opts.vovk_sellke:
        cols.append(jasp.TableColumn(key="vovk_sellke", label="VS-MPR*", type="number"))
    if opts.ci:
        ov = f"{100.0 * opts.ci_level:g}% CI for Proportion"
        cols.append(jasp.TableColumn(key="lower_ci", label="Lower", type="number", overtitle=ov))
        cols.append(jasp.TableColumn(key="upper_ci", label="Upper", type="number", overtitle=ov))

    rows: list[dict[str, Any]] = []
    plot_payloads: list[dict[str, Any]] = []

    for idx, var in enumerate(vars_list, start=1):
        v_disp = data.display_name(var)
        col = df.get_column(var)
        labels_raw = series_to_factor_labels(col)
        labels = [v for v in labels_raw if v is not None]
        lvls = sorted_levels(
            labels,
            numeric=is_numeric_dtype(col.dtype),
            level_order=series_factor_levels(col),
        )
        if not lvls:
            raise ValueError(f"Variable '{v_disp}' has no valid factor levels.")
        if cnt_int is not None:
            counts_by_lvl = {lv: 0 for lv in lvls}
            n_tot = 0
            for lbl, c_val in zip(labels_raw, cnt_int.tolist()):
                if lbl is not None:
                    counts_by_lvl[lbl] += int(c_val)
                    n_tot += int(c_val)
            if n_tot <= 0:
                raise ValueError(f"Variable '{v_disp}' has no valid observations.")
        else:
            n_tot = len(labels)
            if n_tot == 0:
                raise ValueError(f"Variable '{v_disp}' has no valid factor levels.")
            counts_by_lvl = {lv: 0 for lv in lvls}
            for item in labels:
                counts_by_lvl[item] += 1

        p_props: list[float] = []
        p_lo: list[float] = []
        p_hi: list[float] = []
        for lv in lvls:
            cnt = counts_by_lvl[lv]
            res = _binom_test_step(cnt, n_tot, test_val, alt_scipy)
            row_obj: dict[str, Any] = {
                "variable": v_disp,
                "level": lv,
                "counts": res["counts"],
                "total": res["total"],
                "proportion": res["proportion"],
                "p": res["p"],
            }
            if opts.vovk_sellke:
                row_obj["vovk_sellke"] = vovk_sellke_mpr(res["p"])
            if opts.ci:
                lo, hi = _binom_ci_step(cnt, n_tot, alt_scipy, opts.ci_level)
                row_obj["lower_ci"] = lo
                row_obj["upper_ci"] = hi
            rows.append(row_obj)

            if opts.descriptives_plot:
                plo, phi = _binom_ci_step(
                    cnt, n_tot, "two-sided", opts.descriptives_plot_ci_level
                )
                p_props.append(res["proportion"])
                p_lo.append(plo)
                p_hi.append(phi)

        if opts.descriptives_plot:
            plot_payloads.append(
                {
                    "id": f"plots/descriptives_{idx}_{clean_id(v_disp)}",
                    "title": f"Descriptives Plot — {v_disp}",
                    "var_disp": v_disp,
                    "lvls": lvls,
                    "props": p_props,
                    "lo": p_lo,
                    "hi": p_hi,
                }
            )

    fn_texts: list[str] = []
    if opts.vovk_sellke:
        fn_texts.append(
            "* Vovk-Sellke Maximum p-Ratio: 1/(-e p log(p)) for p <= 0.37 (Sellke, Bayarri, & Berger, 2001)."
        )
    if opts.alternative == "less":
        fn_texts.append(
            f"For all tests, the alternative hypothesis specifies that the proportion is less than {test_str}."
        )
    elif opts.alternative == "greater":
        fn_texts.append(
            f"For all tests, the alternative hypothesis specifies that the proportion is greater than {test_str}."
        )
    else:
        fn_texts.append(f"Proportions tested against value: {test_str}.")

    report.table(
        "binomial",
        "Binomial Test",
        columns=cols,
        rows=rows,
        footnotes=make_footnotes(fn_texts),
    )

    for pl_info in plot_payloads:
        spec = plot_binom_descriptives(
            levels=pl_info["lvls"],
            props=pl_info["props"],
            ci_lo=pl_info["lo"],
            ci_hi=pl_info["hi"],
            test_value=test_val,
            var_label=pl_info["var_disp"],
            ci_level=opts.descriptives_plot_ci_level,
            width=opts.plot_width,
            height=opts.plot_height,
        )
        report.plot(
            pl_info["id"],
            pl_info["title"],
            spec,
            width=opts.plot_width,
            height=opts.plot_height,
        )

    return report


@jasp.analysis("BinomialTestBayesian")
def binomial_test_bayesian(
    data: jasp.Dataset, opts: BinomialTestBayesianOptions
) -> jasp.Report:
    """Bayesian Binomial Test powered by `jaspbayes_rs.binomial_bf`."""
    report = jasp.Report()
    vars_list = opts.variables
    if not vars_list:
        report.callout(
            "hint",
            "Select one or more categorical variables to run the Bayesian Binomial Test.",
            level="info",
            title="Bayesian Binomial Test",
        )
        return report

    test_val = parse_formula_num(opts.test_value, 0.5, "testValue")
    prior_a = parse_formula_num(opts.prior_a, 1.0, "priorA")
    prior_b = parse_formula_num(opts.prior_b, 1.0, "priorB")
    test_str = raw_formula_str(opts.test_value, test_val)
    pa_str = raw_formula_str(opts.prior_a, prior_a)
    pb_str = raw_formula_str(opts.prior_b, prior_b)
    _validate_binom_inputs(test_val, opts.alternative, prior_a, prior_b)

    alt_scipy = to_scipy_alternative(opts.alternative)
    hyp_jg = to_jg_hypothesis(opts.alternative)
    bf_lbl = bf_col_label(opts.bayes_factor_type, opts.alternative)

    req = list(dict.fromkeys([*vars_list, *([opts.counts] if opts.counts else [])]))
    df = data.select(req).to_polars()
    cnt_int = (
        _validate_binom_counts(series_to_numeric(df.get_column(opts.counts)))
        if opts.counts
        else None
    )

    cols = [
        jasp.TableColumn(key="case", label="Variable", type="string"),
        jasp.TableColumn(key="level", label="Level", type="string"),
        jasp.TableColumn(key="counts", label="Counts", type="int"),
        jasp.TableColumn(key="total", label="Total", type="int"),
        jasp.TableColumn(key="proportion", label="Proportion", type="number"),
        jasp.TableColumn(key="bf", label=bf_lbl, type="number"),
    ]

    rows: list[dict[str, Any]] = []
    level_infos: list[dict[str, Any]] = []
    desc_payloads: list[dict[str, Any]] = []

    for idx, var in enumerate(vars_list, start=1):
        v_disp = data.display_name(var)
        col = df.get_column(var)
        labels_raw = series_to_factor_labels(col)
        labels = [v for v in labels_raw if v is not None]
        lvls = sorted_levels(
            labels,
            numeric=is_numeric_dtype(col.dtype),
            level_order=series_factor_levels(col),
        )
        if not lvls:
            raise ValueError(f"Variable '{v_disp}' has no valid factor levels.")
        if cnt_int is not None:
            counts_by_lvl = {lv: 0 for lv in lvls}
            n_tot = 0
            for lbl, c_val in zip(labels_raw, cnt_int.tolist()):
                if lbl is not None:
                    counts_by_lvl[lbl] += int(c_val)
                    n_tot += int(c_val)
            if n_tot <= 0:
                raise ValueError(f"Variable '{v_disp}' has no valid observations.")
            seq_labels = (
                [
                    lbl
                    for lbl, c_val in zip(labels_raw, cnt_int.tolist())
                    if lbl is not None
                    for _ in range(int(c_val))
                ]
                if opts.bf_sequential_plot
                else []
            )
        else:
            n_tot = len(labels)
            if n_tot == 0:
                raise ValueError(f"Variable '{v_disp}' has no valid factor levels.")
            counts_by_lvl = {lv: 0 for lv in lvls}
            for item in labels:
                counts_by_lvl[item] += 1
            seq_labels = labels if opts.bf_sequential_plot else []

        p_props: list[float] = []
        p_lo: list[float] = []
        p_hi: list[float] = []
        for lv in lvls:
            cnt = counts_by_lvl[lv]
            bf_res = _binom_bayes_step(cnt, n_tot, test_val, alt_scipy, prior_a, prior_b)
            prop = float(cnt) / float(n_tot)
            rows.append(
                {
                    "case": v_disp,
                    "level": lv,
                    "counts": int(cnt),
                    "total": int(n_tot),
                    "proportion": prop,
                    "bf": recode_bf(
                        bf_res["bf10"],
                        opts.bayes_factor_type,
                        log_bf10=bf_res["log_bf10"],
                    ),
                }
            )
            level_infos.append(
                {
                    "v_disp": v_disp,
                    "lv": lv,
                    "cnt": cnt,
                    "n_tot": n_tot,
                    "bf10": bf_res["bf10"],
                    "log_bf10": bf_res["log_bf10"],
                    "bf_res": bf_res,
                    "is_level": [item == lv for item in seq_labels],
                }
            )
            if opts.descriptives_plot:
                plo, phi = _binom_ci_step(
                    cnt, n_tot, "two-sided", opts.descriptives_plot_ci_level
                )
                p_props.append(prop)
                p_lo.append(plo)
                p_hi.append(phi)

        if opts.descriptives_plot:
            desc_payloads.append(
                {
                    "id": f"plots/descriptives_{idx}_{clean_id(v_disp)}",
                    "title": f"Descriptives Plot — {v_disp}",
                    "var_disp": v_disp,
                    "lvls": lvls,
                    "props": p_props,
                    "lo": p_lo,
                    "hi": p_hi,
                }
            )

    if opts.alternative == "less":
        hyp_fn = f"For all tests, the alternative hypothesis specifies that the proportion is less than {test_str}."
    elif opts.alternative == "greater":
        hyp_fn = f"For all tests, the alternative hypothesis specifies that the proportion is greater than {test_str}."
    else:
        hyp_fn = f"Proportions tested against value: {test_str}."
    fn_txt = f"{hyp_fn} The shape of the prior distribution under the alternative hypothesis is specified by Beta({pa_str}, {pb_str})."

    report.table(
        "binomial",
        "Bayesian Binomial Test",
        columns=cols,
        rows=rows,
        footnotes=make_footnotes([fn_txt]),
    )

    if opts.prior_posterior_plot or opts.bf_sequential_plot:
        for idx, inf in enumerate(level_infos, start=1):
            tag = f"{idx}_{clean_id(inf['v_disp'])}_{clean_id(inf['lv'])}"
            lbl = f"{inf['v_disp']} - {inf['lv']}"

            if opts.prior_posterior_plot:
                if math.isnan(inf["log_bf10"]):
                    raise ValueError("The Bayes factor cannot be computed.")
                pp = _binom_bayes_pp_data(
                    inf["cnt"],
                    inf["n_tot"],
                    test_val,
                    opts.alternative,
                    prior_a,
                    prior_b,
                    bf_summary=inf["bf_res"],
                )
                spec_pp = plot_prior_posterior_at(
                    x=pp["x"],
                    prior_density=pp["prior"],
                    posterior_density=pp["post"],
                    bf10=inf["bf10"],
                    log_bf10=inf["log_bf10"],
                    null_x=test_val,
                    prior_at_null=pp["p0"],
                    posterior_at_null=pp["q0"],
                    median=pp["median"],
                    ci_lower=pp["ci_lo"],
                    ci_upper=pp["ci_hi"],
                    ci_level=0.95,
                    parameter_label="Population proportion θ",
                    hypothesis=hyp_jg,
                    bf_type=opts.bayes_factor_type,
                    show_pizza=opts.prior_posterior_plot_additional_info,
                    show_savage_dickey=True,
                    show_cri=opts.prior_posterior_plot_additional_info,
                    width=opts.plot_width,
                    height=opts.plot_height,
                )
                report.plot(
                    f"plots/prior_post_{tag}",
                    f"Prior and Posterior — {lbl}",
                    spec_pp,
                    width=opts.plot_width,
                    height=opts.plot_height,
                )

            if opts.bf_sequential_plot:
                seq_res = _binom_bayes_seq_step(
                    inf["is_level"], test_val, alt_scipy, prior_a, prior_b
                )
                if any(math.isnan(v) for v in seq_res["log_bf10"]):
                    raise ValueError("One or more Bayes factors cannot be computed.")
                if any(math.isinf(v) for v in seq_res["bf10"]):
                    raise ValueError("One or more Bayes factors are infinite.")
                if seq_res["n"]:
                    spec_seq = jg.bf_sequential(
                        n=seq_res["n"],
                        bf10=seq_res["bf10"],
                        log_bf10=seq_res["log_bf10"],
                        hypothesis=hyp_jg,
                        bf_type=opts.bayes_factor_type,
                        show_pizza=True,
                        width=opts.plot_width,
                        height=opts.plot_height,
                    )
                    report.plot(
                        f"plots/sequential_{tag}",
                        f"Sequential Analysis — {lbl}",
                        spec_seq,
                        width=opts.plot_width,
                        height=opts.plot_height,
                    )

    for pl_info in desc_payloads:
        spec = plot_binom_descriptives(
            levels=pl_info["lvls"],
            props=pl_info["props"],
            ci_lo=pl_info["lo"],
            ci_hi=pl_info["hi"],
            test_value=test_val,
            var_label=pl_info["var_disp"],
            ci_level=opts.descriptives_plot_ci_level,
            width=opts.plot_width,
            height=opts.plot_height,
        )
        report.plot(
            pl_info["id"],
            pl_info["title"],
            spec,
            width=opts.plot_width,
            height=opts.plot_height,
        )

    return report
