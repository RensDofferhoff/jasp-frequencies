"""Bayesian A/B Test (`ABTestBayesian`) powered by `jasp_bayes.abtest` and `jaspbayes_rs.ab_test_bf`."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import Field

import jasp
import jasp_bayes.abtest as ab
import jasp_graphs as jg

from ._common import bf_col_label, series_to_numeric
from .plots import plot_ab_prior_density, plot_ab_robustness_heatmap

AbPlotType = ab.AbPlotType
AbPriorPlotType = ab.AbPriorPlotType
AbRobBFType = ab.AbRobBFType


class ABTestBayesianOptions(jasp.OptionsModel):
    y1: jasp.QmlVar = ""
    n1: jasp.QmlVar = ""
    y2: jasp.QmlVar = ""
    n2: jasp.QmlVar = ""
    bayes_factor_type: jg.BFType = "BF10"
    normal_prior_mean: jasp.QmlFloat = 0.0
    normal_prior_sd: jasp.QmlFloat = Field(default=1.0, gt=0.0)
    descriptives_table: jasp.QmlBool = False
    prior_posterior_plot: jasp.QmlBool = False
    prior_posterior_plot_type: AbPlotType = "logOddsRatio"
    bf_sequential_plot: jasp.QmlBool = False
    prior_plot: jasp.QmlBool = False
    prior_plot_type: AbPriorPlotType = "logOddsRatio"
    bf_robustness_plot: jasp.QmlBool = False
    bf_robustness_plot_type: AbRobBFType = "BF10"
    bayes_factor_order: Literal["bestModelTop", "nullModelTop"] = "bestModelTop"
    prior_model_probability_equal: jasp.QmlFloat = Field(default=0.5, ge=0.0, le=1.0)
    prior_model_probability_greater: jasp.QmlFloat = Field(default=0.25, ge=0.0, le=1.0)
    prior_model_probability_less: jasp.QmlFloat = Field(default=0.25, ge=0.0, le=1.0)
    prior_model_probability_two_sided: jasp.QmlFloat = Field(default=0.0, ge=0.0, le=1.0)
    samples: jasp.QmlInt = Field(default=10000, ge=100, le=1000000)
    set_seed: jasp.QmlBool = False
    seed: jasp.QmlInt = 1
    bf_robustness_plot_steps_prior_mean: jasp.QmlInt = Field(default=5, ge=3, le=100)
    bf_robustness_plot_steps_prior_sd: jasp.QmlInt = Field(default=5, ge=3, le=100)
    bf_robustness_plot_lower_prior_mean: jasp.QmlFloat = -0.5
    bf_robustness_plot_upper_prior_mean: jasp.QmlFloat = 0.5
    bf_robustness_plot_lower_prior_sd: jasp.QmlFloat = Field(default=0.1, gt=0.0)
    bf_robustness_plot_upper_prior_sd: jasp.QmlFloat = Field(default=1.0, gt=0.0)
    plot_width: jasp.QmlInt = Field(default=480, ge=50, le=4000)
    plot_height: jasp.QmlInt = Field(default=320, ge=50, le=4000)


@jasp.step(cache="auto")
def _ab_or_prior_curve_step(mu_psi: float, sigma_psi: float) -> dict[str, object]:
    """Compute exact LogNormal prior density for Odds Ratio extending smoothly down to OR -> 0."""
    mu_f = float(mu_psi)
    sg_f = float(sigma_psi)
    # Match Classic abtest::plot_prior 98th-percentile upper limit snapped to pretty axis bounds
    q_hi = min(100.0, math.exp(mu_f + 2.053748910631823 * sg_f))
    brks_hi = jg.pretty_breaks(0.0, max(q_hi, 1e-3))
    x_hi = float(brks_hi[-1]) if len(brks_hi) else max(q_hi, 1.0)
    q_lo = math.exp(mu_f - 3.8 * sg_f)
    if q_lo <= 0.15 * x_hi:
        x_lo = 0.0
    else:
        brks_lo = jg.pretty_breaks(q_lo, x_hi)
        x_lo = max(0.0, float(brks_lo[0])) if len(brks_lo) else max(0.0, q_lo)

    mode_x = math.exp(mu_f - sg_f * sg_f)
    left_span = min(x_hi, max(2.0 * mode_x, 0.20 * x_hi))
    grid_main = np.linspace(x_lo, x_hi, 360)
    grid_left = np.linspace(x_lo, max(x_lo, left_span), 120)
    xx = np.unique(np.concatenate([grid_left, grid_main]))

    yy = np.zeros_like(xx, dtype=np.float64)
    pos = xx > 0.0
    if np.any(pos):
        xp = xx[pos]
        z = (np.log(xp) - mu_f) / sg_f
        yy[pos] = np.exp(-0.5 * z * z) / (xp * sg_f * math.sqrt(2.0 * math.pi))
    return {"x": xx.tolist(), "prior": yy.tolist(), "x_domain": [x_lo, x_hi]}


def _emit_ab_prior_plot(report: jasp.Report, opts: ABTestBayesianOptions) -> None:
    if not opts.prior_plot:
        return
    if opts.prior_plot_type == "oddsRatio":
        curve_data = _ab_or_prior_curve_step(
            opts.normal_prior_mean, opts.normal_prior_sd
        )
        dom = curve_data["x_domain"]
        spec_pr = plot_ab_prior_density(
            curve_data["x"],  # type: ignore[arg-type]
            curve_data["prior"],  # type: ignore[arg-type]
            x_label="Odds Ratio",
            x_domain=(float(dom[0]), float(dom[1])),  # type: ignore[index]
            width=opts.plot_width,
            height=opts.plot_height,
        )
    else:
        curve_data = ab.ab_prior_curve_step(
            opts.prior_plot_type, opts.normal_prior_mean, opts.normal_prior_sd
        )
        spec_pr = ab.plot_ab_prior(
            curve_data,
            what=opts.prior_plot_type,
            width=opts.plot_width,
            height=opts.plot_height,
        )
    report.plot(
        "plots/prior",
        "Prior",
        spec_pr,
        width=opts.plot_width,
        height=opts.plot_height,
    )


@jasp.analysis("ABTestBayesian")
def ab_test_bayesian(
    data: jasp.Dataset, opts: ABTestBayesianOptions
) -> jasp.Report:
    """Bayesian A/B Test powered by `jasp_bayes.abtest` and `jaspbayes_rs.ab_test_bf`."""
    report = jasp.Report()
    if not opts.y1 or not opts.n1 or not opts.y2 or not opts.n2:
        report.callout(
            "hint",
            "Assign Successes and Sample Size for both Group 1 and Group 2 to run the Bayesian A/B Test.",
            level="info",
            title="Bayesian A/B Test",
        )
        _emit_ab_prior_plot(report, opts)
        return report

    req = list(dict.fromkeys([opts.y1, opts.n1, opts.y2, opts.n2]))
    df = data.select(req).to_polars()
    y1_arr = series_to_numeric(df.get_column(opts.y1))
    n1_arr = series_to_numeric(df.get_column(opts.n1))
    y2_arr = series_to_numeric(df.get_column(opts.y2))
    n2_arr = series_to_numeric(df.get_column(opts.n2))

    ok = (
        np.isfinite(y1_arr)
        & np.isfinite(n1_arr)
        & np.isfinite(y2_arr)
        & np.isfinite(n2_arr)
    )
    y1_arr = y1_arr[ok]
    n1_arr = n1_arr[ok]
    y2_arr = y2_arr[ok]
    n2_arr = n2_arr[ok]
    if len(y1_arr) == 0:
        raise ValueError("No complete observations found for A/B Test.")

    if (
        np.any(n1_arr < 0)
        or np.any(n2_arr < 0)
        or np.any(y1_arr < 0)
        or np.any(y2_arr < 0)
        or np.any(y1_arr > n1_arr)
        or np.any(y2_arr > n2_arr)
    ):
        raise ValueError("Require n1 >= 0, n2 >= 0, 0 <= y1 <= n1, and 0 <= y2 <= n2.")

    y1_seq = [int(round(v)) for v in y1_arr.tolist()]
    n1_seq = [int(round(v)) for v in n1_arr.tolist()]
    y2_seq = [int(round(v)) for v in y2_arr.tolist()]
    n2_seq = [int(round(v)) for v in n2_arr.tolist()]

    p_two, p_gt, p_lt, p_eq = ab.normalize_ab_model_priors(
        opts.prior_model_probability_two_sided,
        opts.prior_model_probability_greater,
        opts.prior_model_probability_less,
        opts.prior_model_probability_equal,
    )

    y1_tot, n1_tot, y2_tot, n2_tot = y1_seq[-1], n1_seq[-1], y2_seq[-1], n2_seq[-1]
    fit = ab.ab_fit_step(
        y1_tot,
        n1_tot,
        y2_tot,
        n2_tot,
        opts.normal_prior_mean,
        opts.normal_prior_sd,
        p_two,
        p_gt,
        p_lt,
        p_eq,
    )

    bf_lbl = bf_col_label(opts.bayes_factor_type, "twoSided")
    out_rows = ab.build_ab_test_rows(
        fit,
        p_two=p_two,
        p_gt=p_gt,
        p_lt=p_lt,
        p_eq=p_eq,
        bf_type=opts.bayes_factor_type,
        bayes_factor_order=opts.bayes_factor_order,
    )
    cols = [
        jasp.TableColumn(key="models", label="Models", type="string"),
        jasp.TableColumn(key="prior_prob", label="P(M)", type="number"),
        jasp.TableColumn(key="post_prob", label="P(M|data)", type="number"),
        jasp.TableColumn(key="bf", label=bf_lbl, type="number"),
    ]
    report.table(
        "ab_test",
        "Bayesian A/B Test",
        columns=cols,
        rows=out_rows,
        footnotes=[ab.AB_TEST_FOOTNOTE],
    )

    if opts.descriptives_table:
        desc_cols = [
            jasp.TableColumn(key="group", label="", type="string"),
            jasp.TableColumn(key="counts", label="Counts", type="int"),
            jasp.TableColumn(key="total", label="Total", type="int"),
            jasp.TableColumn(key="proportion", label="Proportion", type="number"),
        ]
        report.table(
            "descriptives",
            "Descriptives",
            columns=desc_cols,
            rows=ab.build_ab_descriptives_rows(y1_tot, n1_tot, y2_tot, n2_tot),
        )

    if opts.prior_posterior_plot:
        pp = ab.ab_posterior_curves_step(
            opts.prior_posterior_plot_type,
            y1_tot,
            n1_tot,
            y2_tot,
            n2_tot,
            opts.normal_prior_mean,
            opts.normal_prior_sd,
            float(fit["psi_mean"]),
            float(fit["psi_sd"]),
            float(fit["psi_median"]),
            float(fit["psi_ci_lower"]),
            float(fit["psi_ci_upper"]),
        )
        spec_pp = ab.plot_ab_prior_posterior(
            pp,
            what=opts.prior_posterior_plot_type,
            bf10=float(fit["bf10"]),
            log_bf10=float(fit["log_bf10"]),
            bf_type=opts.bayes_factor_type,
            show_info=True,
            width=opts.plot_width,
            height=opts.plot_height,
        )
        report.plot(
            "plots/prior_posterior",
            "Prior and Posterior",
            spec_pp,
            width=opts.plot_width,
            height=opts.plot_height,
        )

    if opts.bf_sequential_plot:
        seq_res = ab.ab_seq_step(
            y1_seq,
            n1_seq,
            y2_seq,
            n2_seq,
            opts.normal_prior_mean,
            opts.normal_prior_sd,
            p_two,
            p_gt,
            p_lt,
            p_eq,
        )
        if len(seq_res["step"]) >= 2:
            spec_seq = ab.plot_ab_sequential(
                step=seq_res["step"],
                prob=seq_res["prob"],
                model=seq_res["model"],
                x_title="n",
                y_title="Posterior Probability",
                legend_title="Hypothesis",
                width=opts.plot_width,
                height=opts.plot_height,
            )
            report.plot(
                "plots/sequential",
                "Sequential Analysis",
                spec_seq,
                width=opts.plot_width,
                height=opts.plot_height,
            )

    if opts.bf_robustness_plot:
        mu_lo = opts.bf_robustness_plot_lower_prior_mean
        mu_hi = opts.bf_robustness_plot_upper_prior_mean
        sg_lo = opts.bf_robustness_plot_lower_prior_sd
        sg_hi = opts.bf_robustness_plot_upper_prior_sd
        if mu_lo >= mu_hi or sg_lo >= sg_hi:
            raise ValueError(
                "Robustness plot lower bounds must be strictly less than upper bounds."
            )
        rob = ab.ab_rob_step(
            y1_tot,
            n1_tot,
            y2_tot,
            n2_tot,
            p_two,
            p_gt,
            p_lt,
            p_eq,
            mu_lo,
            mu_hi,
            sg_lo,
            sg_hi,
            opts.bf_robustness_plot_steps_prior_mean,
            opts.bf_robustness_plot_steps_prior_sd,
        )
        bf_key_map = {
            "BF10": "log_bf10",
            "BF01": "log_bf10",
            "BF+0": "log_bf_plus_0",
            "BF0+": "log_bf_plus_0",
            "BF-0": "log_bf_minus_0",
            "BF0-": "log_bf_minus_0",
        }
        invert_bf = opts.bf_robustness_plot_type in ("BF01", "BF0+", "BF0-")
        raw_lbfs = rob[bf_key_map[opts.bf_robustness_plot_type]]
        signed_lbfs = [(-float(lv) if invert_bf else float(lv)) for lv in raw_lbfs]
        spec_rob = plot_ab_robustness_heatmap(
            rob["mu"],
            rob["sigma"],
            signed_lbfs,
            bf_label=opts.bf_robustness_plot_type,
            width=opts.plot_width,
            height=opts.plot_height,
        )
        report.plot(
            "plots/robustness",
            "Bayes Factor Robustness Check",
            spec_rob,
            width=opts.plot_width,
            height=opts.plot_height,
        )

    _emit_ab_prior_plot(report, opts)

    return report
