"""Bayesian A/B Test (`ABTestBayesian`) powered by `jaspbayes_rs.ab_test_bf`."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import optimize, special, stats

import jasp
import jasp_graphs as jg

from ._common import (
    bf_col_label,
    coerce_single_str,
    import_jaspbayes,
    make_footnotes,
    recode_bf,
    safe_exp,
    series_to_numeric,
)
from .plots import (
    plot_ab_p1p2,
    plot_ab_robustness_heatmap,
    plot_prior_posterior_at,
    plot_sequential_probs,
    plot_single_density,
)

AbPlotType = Literal[
    "logOddsRatio", "oddsRatio", "relativeRisk", "absoluteRisk", "p1P2"
]
AbPriorPlotType = Literal[
    "logOddsRatio", "oddsRatio", "relativeRisk", "absoluteRisk", "p1P2", "p1", "p2"
]
AbRobBFType = Literal["BF10", "BF+0", "BF-0", "BF01", "BF0+", "BF0-"]


class ABTestBayesianOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    y1: str = ""
    n1: str = ""
    y2: str = ""
    n2: str = ""
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    normal_prior_mean: float = Field(default=0.0, alias="normalPriorMean")
    normal_prior_sd: float = Field(default=1.0, alias="normalPriorSd", gt=0.0)
    descriptives_table: bool = Field(default=False, alias="descriptivesTable")
    prior_posterior_plot: bool = Field(default=False, alias="priorPosteriorPlot")
    prior_posterior_plot_type: AbPlotType = Field(
        default="logOddsRatio", alias="priorPosteriorPlotType"
    )
    bf_sequential_plot: bool = Field(default=False, alias="bfSequentialPlot")
    prior_plot: bool = Field(default=False, alias="priorPlot")
    prior_plot_type: AbPriorPlotType = Field(default="logOddsRatio", alias="priorPlotType")
    bf_robustness_plot: bool = Field(default=False, alias="bfRobustnessPlot")
    bf_robustness_plot_type: AbRobBFType = Field(
        default="BF10", alias="bfRobustnessPlotType"
    )
    bayes_factor_order: Literal["bestModelTop", "nullModelTop"] = Field(
        default="bestModelTop", alias="bayesFactorOrder"
    )
    prior_model_probability_equal: float = Field(
        default=0.5, alias="priorModelProbabilityEqual", ge=0.0, le=1.0
    )
    prior_model_probability_greater: float = Field(
        default=0.25, alias="priorModelProbabilityGreater", ge=0.0, le=1.0
    )
    prior_model_probability_less: float = Field(
        default=0.25, alias="priorModelProbabilityLess", ge=0.0, le=1.0
    )
    prior_model_probability_two_sided: float = Field(
        default=0.0, alias="priorModelProbabilityTwoSided", ge=0.0, le=1.0
    )
    samples: int = Field(default=10000, ge=100, le=1000000)
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = 1
    bf_robustness_plot_steps_prior_mean: int = Field(
        default=5, alias="bfRobustnessPlotStepsPriorMean", ge=3, le=100
    )
    bf_robustness_plot_steps_prior_sd: int = Field(
        default=5, alias="bfRobustnessPlotStepsPriorSd", ge=3, le=100
    )
    bf_robustness_plot_lower_prior_mean: float = Field(
        default=-0.5, alias="bfRobustnessPlotLowerPriorMean"
    )
    bf_robustness_plot_upper_prior_mean: float = Field(
        default=0.5, alias="bfRobustnessPlotUpperPriorMean"
    )
    bf_robustness_plot_lower_prior_sd: float = Field(
        default=0.1, alias="bfRobustnessPlotLowerPriorSd", gt=0.0
    )
    bf_robustness_plot_upper_prior_sd: float = Field(
        default=1.0, alias="bfRobustnessPlotUpperPriorSd", gt=0.0
    )
    plot_width: int = Field(default=480, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=320, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("y1", "n1", "y2", "n2"):
            if k in out:
                out[k] = coerce_single_str(out[k])
        return out


@jasp.step(cache="auto")
def _ab_fit_step(
    y1: int,
    n1: int,
    y2: int,
    n2: int,
    mu_psi: float,
    sigma_psi: float,
    p_two: float,
    p_gt: float,
    p_lt: float,
    p_eq: float,
) -> dict[str, Any]:
    jb = import_jaspbayes()
    res = jb.ab_test_bf(
        int(y1),
        int(n1),
        int(y2),
        int(n2),
        mu_psi=float(mu_psi),
        sigma_psi=float(sigma_psi),
        mu_beta=0.0,
        sigma_beta=1.0,
        prior_probs=[float(p_two), float(p_gt), float(p_lt), float(p_eq)],
        ci_level=0.95,
    )
    return dict(res)


@jasp.step(cache="auto")
def _ab_seq_step(
    y1_seq: list[int],
    n1_seq: list[int],
    y2_seq: list[int],
    n2_seq: list[int],
    mu_psi: float,
    sigma_psi: float,
    p_two: float,
    p_gt: float,
    p_lt: float,
    p_eq: float,
) -> dict[str, list[Any]]:
    jb = import_jaspbayes()
    hyps: list[tuple[str, int, float]] = []
    if p_two > 0.0:
        hyps.append(("H1", 0, p_two))
    if p_gt > 0.0:
        hyps.append(("H+", 1, p_gt))
    if p_lt > 0.0:
        hyps.append(("H-", 2, p_lt))
    if p_eq > 0.0:
        hyps.append(("H0", 3, p_eq))

    n_vec: list[float] = [float(a + b) for a, b in zip(n1_seq, n2_seq)]
    traj: dict[str, list[float]] = {nm: [p0] for nm, _, p0 in hyps}

    for idx, (y1v, n1v, y2v, n2v) in enumerate(zip(y1_seq, n1_seq, y2_seq, n2_seq)):
        if (idx % 16) == 0:
            jasp.check_cancelled()
        fit = jb.ab_test_bf(
            int(y1v),
            int(n1v),
            int(y2v),
            int(n2v),
            mu_psi=float(mu_psi),
            sigma_psi=float(sigma_psi),
            mu_beta=0.0,
            sigma_beta=1.0,
            prior_probs=[float(p_two), float(p_gt), float(p_lt), float(p_eq)],
            ci_level=0.95,
        )
        pprobs = fit["post_probs"]
        for nm, pos, _ in hyps:
            traj[nm].append(float(pprobs[pos]))

    steps: list[float] = []
    probs: list[float] = []
    mods: list[str] = []
    for nm, _, _ in hyps:
        vals = traj[nm]
        steps.extend([0.0] + n_vec)
        probs.extend(vals)
        mods.extend([nm] * len(vals))
    return {"step": steps, "prob": probs, "model": mods}


@jasp.step(cache="auto")
def _ab_rob_step(
    y1: int,
    n1: int,
    y2: int,
    n2: int,
    p_two: float,
    p_gt: float,
    p_lt: float,
    p_eq: float,
    mu_lo: float,
    mu_hi: float,
    sg_lo: float,
    sg_hi: float,
    mu_steps: int,
    sg_steps: int,
) -> dict[str, list[float]]:
    jb = import_jaspbayes()
    mu_seq = np.linspace(float(mu_lo), float(mu_hi), int(mu_steps))
    sg_seq = np.linspace(float(sg_lo), float(sg_hi), int(sg_steps))

    mu_out: list[float] = []
    sg_out: list[float] = []
    lbf10_out: list[float] = []
    lbfp_out: list[float] = []
    lbfm_out: list[float] = []
    for s_val in sg_seq.tolist():
        for m_val in mu_seq.tolist():
            jasp.check_cancelled()
            fit = jb.ab_test_bf(
                int(y1),
                int(n1),
                int(y2),
                int(n2),
                mu_psi=float(m_val),
                sigma_psi=float(s_val),
                mu_beta=0.0,
                sigma_beta=1.0,
                prior_probs=[float(p_two), float(p_gt), float(p_lt), float(p_eq)],
                ci_level=0.95,
            )
            mu_out.append(float(m_val))
            sg_out.append(float(s_val))
            lbf10_out.append(float(fit["log_bf10"]))
            lbfp_out.append(float(fit["log_bf_plus_0"]))
            lbfm_out.append(float(fit["log_bf_minus_0"]))
    return {
        "mu": mu_out,
        "sigma": sg_out,
        "log_bf10": lbf10_out,
        "log_bf_plus_0": lbfp_out,
        "log_bf_minus_0": lbfm_out,
    }


def _ab_what_label(what: str) -> str:
    return {
        "logOddsRatio": "Log Odds Ratio",
        "oddsRatio": "Odds Ratio",
        "relativeRisk": "Relative Risk",
        "absoluteRisk": "Absolute Risk",
        "p1P2": "p1 & p2",
        "p1": "p1",
        "p2": "p2",
    }.get(what, what)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, qs: list[float]) -> list[float]:
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s)
    cdf = cdf / cdf[-1]
    return [float(np.interp(q, cdf, v_s)) for q in qs]


def _ab_prior_quad_grid(mu_psi: float, sigma_psi: float, n_pts: int = 51) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ws = np.polynomial.hermite.hermgauss(n_pts)
    zs = math.sqrt(2.0) * xs
    ps = ws / math.sqrt(math.pi)
    b_grid, p_grid = np.meshgrid(zs, mu_psi + sigma_psi * zs, indexing="ij")
    w_grid = np.outer(ps, ps)
    p1 = special.expit(b_grid - 0.5 * p_grid).ravel()
    p2 = special.expit(b_grid + 0.5 * p_grid).ravel()
    return p1, p2, w_grid.ravel()


def _ab_posterior_quad_grid(
    y1: int, n1: int, y2: int, n2: int, mu_psi: float, sigma_psi: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic 2D Laplace-centered quadrature over `(beta, psi)` under H1."""

    def neg_log_post(theta: np.ndarray) -> float:
        b, p = float(theta[0]), float(theta[1])
        eta1 = b - 0.5 * p
        eta2 = b + 0.5 * p
        ll = (
            y1 * eta1
            - n1 * float(np.logaddexp(0.0, eta1))
            + y2 * eta2
            - n2 * float(np.logaddexp(0.0, eta2))
        )
        lp = -0.5 * (b * b) - 0.5 * ((p - mu_psi) / sigma_psi) ** 2
        return -(ll + lp)

    def grad_neg_log_post(theta: np.ndarray) -> np.ndarray:
        b, p = float(theta[0]), float(theta[1])
        eta1 = b - 0.5 * p
        eta2 = b + 0.5 * p
        p1 = float(special.expit(eta1))
        p2 = float(special.expit(eta2))
        r1 = y1 - n1 * p1
        r2 = y2 - n2 * p2
        return np.array(
            [
                -r1 - r2 + b,
                0.5 * r1 - 0.5 * r2 + (p - mu_psi) / (sigma_psi * sigma_psi),
            ],
            dtype=np.float64,
        )

    def hess_neg_log_post(theta: np.ndarray) -> np.ndarray:
        b, p = float(theta[0]), float(theta[1])
        eta1 = b - 0.5 * p
        eta2 = b + 0.5 * p
        p1 = float(special.expit(eta1))
        p2 = float(special.expit(eta2))
        w1 = n1 * p1 * (1.0 - p1)
        w2 = n2 * p2 * (1.0 - p2)
        return np.array(
            [
                [w1 + w2 + 1.0, 0.5 * (w2 - w1)],
                [0.5 * (w2 - w1), 0.25 * (w1 + w2) + 1.0 / (sigma_psi * sigma_psi)],
            ],
            dtype=np.float64,
        )

    p1_hat = (y1 + 0.5) / (n1 + 1.0)
    p2_hat = (y2 + 0.5) / (n2 + 1.0)
    b0 = 0.5 * (special.logit(p1_hat) + special.logit(p2_hat))
    p0 = special.logit(p2_hat) - special.logit(p1_hat)
    opt = optimize.minimize(
        neg_log_post,
        np.array([b0, p0]),
        jac=grad_neg_log_post,
        hess=hess_neg_log_post,
        method="trust-ncg",
    )
    if not opt.success:
        opt = optimize.minimize(
            neg_log_post, np.array([b0, p0]), jac=grad_neg_log_post, method="BFGS"
        )
    mode = opt.x
    hess = hess_neg_log_post(mode)
    try:
        cov = np.linalg.inv(hess)
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        L = np.diag([0.5, min(1.0, sigma_psi)])

    u = np.linspace(-5.5, 5.5, 71)
    u1, u2 = np.meshgrid(u, u, indexing="ij")
    pts = mode[:, None] + L @ np.vstack([u1.ravel(), u2.ravel()])
    b_pts = pts[0]
    psi_pts = pts[1]
    eta1 = b_pts - 0.5 * psi_pts
    eta2 = b_pts + 0.5 * psi_pts
    log_w = (
        y1 * eta1
        - n1 * np.logaddexp(0.0, eta1)
        + y2 * eta2
        - n2 * np.logaddexp(0.0, eta2)
        - 0.5 * (b_pts**2)
        - 0.5 * ((psi_pts - mu_psi) / sigma_psi) ** 2
    )
    log_w -= float(special.logsumexp(log_w))
    w = np.exp(log_w)
    p1 = special.expit(eta1)
    p2 = special.expit(eta2)
    return psi_pts, p1, p2, w


def _ab_prior_curve_impl(what: AbPriorPlotType, mu_psi: float, sigma_psi: float) -> tuple[np.ndarray, np.ndarray]:
    if what == "logOddsRatio":
        xx = np.linspace(mu_psi - 3.5 * sigma_psi, mu_psi + 3.5 * sigma_psi, 250)
        yy = stats.norm.pdf(xx, loc=mu_psi, scale=sigma_psi)
        return xx, yy
    if what == "oddsRatio":
        lo = max(1e-4, math.exp(mu_psi - 2.5 * sigma_psi))
        hi = min(100.0, math.exp(mu_psi + 2.5 * sigma_psi))
        xx = np.linspace(lo, hi, 250)
        yy = stats.norm.pdf(np.log(xx), loc=mu_psi, scale=sigma_psi) / xx
        return xx, yy
    if what in {"p1", "p2"}:
        sgn = -0.5 if what == "p1" else 0.5
        m = sgn * mu_psi
        s = math.sqrt(1.0 + 0.25 * sigma_psi * sigma_psi)
        xx = np.linspace(0.002, 0.998, 250)
        yy = stats.norm.pdf(special.logit(xx), loc=m, scale=s) / (xx * (1.0 - xx))
        return xx, yy

    p1, p2, w = _ab_prior_quad_grid(mu_psi, sigma_psi)
    if what == "relativeRisk":
        vals = np.clip(p2 / np.maximum(p1, 1e-9), 1e-4, 50.0)
        q_lo, q_hi = _weighted_quantile(vals, w, [0.02, 0.98])
        xx = np.linspace(max(1e-3, q_lo), max(q_hi, q_lo + 0.1), 250)
    else:  # absoluteRisk
        vals = p2 - p1
        q_lo, q_hi = _weighted_quantile(vals, w, [0.01, 0.99])
        xx = np.linspace(q_lo, q_hi, 250)
    kde = stats.gaussian_kde(vals, weights=w)
    return xx, kde(xx)


@jasp.step(cache="auto")
def _ab_prior_curve(what: AbPriorPlotType, mu_psi: float, sigma_psi: float) -> tuple[np.ndarray, np.ndarray]:
    return _ab_prior_curve_impl(what, mu_psi, sigma_psi)


def _ab_exact_logor_posterior(
    xx: np.ndarray,
    y1: int,
    n1: int,
    y2: int,
    n2: int,
    mu_psi: float,
    sigma_psi: float,
    psi_mean: float,
    psi_sd: float,
) -> np.ndarray:
    """Exact 1D numerical marginalization of `p(psi | y1, n1, y2, n2)` over `beta ~ N(0, 1)`."""
    b = np.linspace(-8.0, 8.0, 201)

    def _log_unnorm(psi_vec: np.ndarray) -> np.ndarray:
        eta1 = b[:, None] - 0.5 * psi_vec[None, :]
        eta2 = b[:, None] + 0.5 * psi_vec[None, :]
        log_int = (
            y1 * eta1
            - n1 * np.logaddexp(0.0, eta1)
            + y2 * eta2
            - n2 * np.logaddexp(0.0, eta2)
            - 0.5 * (b[:, None] ** 2)
            - 0.5 * ((psi_vec[None, :] - mu_psi) / sigma_psi) ** 2
        )
        m = np.max(log_int, axis=0)
        area_b = np.trapezoid(np.exp(log_int - m), b, axis=0)
        return m + np.log(np.maximum(area_b, 1e-300))

    span = max(float(psi_sd), 0.1)
    norm_lo = min(float(xx[0]), float(psi_mean) - 7.0 * span)
    norm_hi = max(float(xx[-1]), float(psi_mean) + 7.0 * span)
    norm_grid = np.linspace(norm_lo, norm_hi, 301)
    log_norm_vals = _log_unnorm(norm_grid)
    m_all = float(np.max(log_norm_vals))
    log_z = m_all + math.log(max(float(np.trapezoid(np.exp(log_norm_vals - m_all), norm_grid)), 1e-300))
    return np.exp(_log_unnorm(xx) - log_z)


@jasp.step(cache="auto")
def _ab_posterior_curves(
    what: AbPlotType,
    y1: int,
    n1: int,
    y2: int,
    n2: int,
    mu_psi: float,
    sigma_psi: float,
    fit: dict[str, Any],
) -> dict[str, Any]:
    if what == "logOddsRatio":
        med = float(fit["psi_median"])
        ci_lo = float(fit["psi_ci_lower"])
        ci_hi = float(fit["psi_ci_upper"])
        pr_lo, pr_hi = mu_psi - 2.0 * sigma_psi, mu_psi + 2.0 * sigma_psi
        po_lo, po_hi = float(fit["psi_mean"] - 3.6 * fit["psi_sd"]), float(
            fit["psi_mean"] + 3.6 * fit["psi_sd"]
        )
        xx = np.linspace(min(pr_lo, po_lo), max(pr_hi, po_hi), 260)
        pr_y = stats.norm.pdf(xx, loc=mu_psi, scale=sigma_psi)
        po_y = _ab_exact_logor_posterior(
            xx, y1, n1, y2, n2, mu_psi, sigma_psi, float(fit["psi_mean"]), float(fit["psi_sd"])
        )
        return {
            "xx": xx,
            "prior": pr_y,
            "post": po_y,
            "median": med,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "null_x": 0.0,
        }

    if what == "oddsRatio":
        med = math.exp(float(fit["psi_median"]))
        ci_lo = math.exp(float(fit["psi_ci_lower"]))
        ci_hi = math.exp(float(fit["psi_ci_upper"]))
        lo = max(1e-4, min(math.exp(mu_psi - 1.6 * sigma_psi), ci_lo * 0.6))
        hi = min(200.0, max(math.exp(mu_psi + 1.6 * sigma_psi), ci_hi * 1.4))
        xx = np.linspace(lo, hi, 260)
        pr_y = stats.norm.pdf(np.log(xx), loc=mu_psi, scale=sigma_psi) / xx
        po_y = (
            _ab_exact_logor_posterior(
                np.log(xx), y1, n1, y2, n2, mu_psi, sigma_psi, float(fit["psi_mean"]), float(fit["psi_sd"])
            )
            / xx
        )
        return {
            "xx": xx,
            "prior": pr_y,
            "post": po_y,
            "median": med,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "null_x": 1.0,
        }

    psi_pts, p1_pts, p2_pts, w = _ab_posterior_quad_grid(
        y1, n1, y2, n2, mu_psi, sigma_psi
    )
    if what == "p1P2":
        xx = np.linspace(0.002, 0.998, 250)
        _, pr1 = _ab_prior_curve_impl("p1", mu_psi, sigma_psi)
        _, pr2 = _ab_prior_curve_impl("p2", mu_psi, sigma_psi)
        po1 = stats.gaussian_kde(p1_pts, weights=w, bw_method=0.15)(xx)
        po2 = stats.gaussian_kde(p2_pts, weights=w, bw_method=0.15)(xx)
        return {"xx": xx, "y_list": [pr1, po1, pr2, po2]}

    if what == "relativeRisk":
        vals_raw = p2_pts / np.maximum(p1_pts, 1e-15)
        p1_pr, p2_pr, w_pr = _ab_prior_quad_grid(mu_psi, sigma_psi)
        pr_raw = p2_pr / np.maximum(p1_pr, 1e-15)
        ci_lo, med, ci_hi = _weighted_quantile(vals_raw, w, [0.025, 0.5, 0.975])
        q_lo, q_hi = _weighted_quantile(vals_raw, w, [0.002, 0.998])
        pr_lo, pr_hi = _weighted_quantile(pr_raw, w_pr, [0.05, 0.95])
        x_lo = max(1e-3, min(q_lo, pr_lo))
        x_hi = max(q_hi, pr_hi)
        xx = np.linspace(x_lo, x_hi, 260)
        log_xx = np.log(xx)
        pr_y = stats.gaussian_kde(
            np.log(np.maximum(pr_raw, 1e-12)), weights=w_pr, bw_method=0.15
        )(log_xx) / xx
        po_y = stats.gaussian_kde(
            np.log(np.maximum(vals_raw, 1e-12)), weights=w, bw_method=0.15
        )(log_xx) / xx
        return {
            "xx": xx,
            "prior": pr_y,
            "post": po_y,
            "median": med,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "null_x": 1.0,
        }

    # absoluteRisk
    vals = p2_pts - p1_pts
    p1_pr, p2_pr, w_pr = _ab_prior_quad_grid(mu_psi, sigma_psi)
    pr_vals = p2_pr - p1_pr
    ci_lo, med, ci_hi = _weighted_quantile(vals, w, [0.025, 0.5, 0.975])
    q_lo, q_hi = _weighted_quantile(vals, w, [0.002, 0.998])
    pr_lo, pr_hi = _weighted_quantile(pr_vals, w_pr, [0.05, 0.95])
    xx = np.linspace(max(-1.0, min(q_lo, pr_lo)), min(1.0, max(q_hi, pr_hi)), 260)
    pr_y = stats.gaussian_kde(pr_vals, weights=w_pr, bw_method=0.15)(xx)
    po_y = stats.gaussian_kde(vals, weights=w, bw_method=0.15)(xx)
    return {
        "xx": xx,
        "prior": pr_y,
        "post": po_y,
        "median": med,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "null_x": 0.0,
    }


def _emit_ab_prior_plot(report: jasp.Report, opts: ABTestBayesianOptions) -> None:
    if not opts.prior_plot:
        return
    if opts.prior_plot_type == "p1P2":
        xx = np.linspace(0.002, 0.998, 250)
        _, pr1 = _ab_prior_curve("p1", opts.normal_prior_mean, opts.normal_prior_sd)
        _, pr2 = _ab_prior_curve("p2", opts.normal_prior_mean, opts.normal_prior_sd)
        spec_pr: Any = plot_ab_p1p2(
            xx,
            [pr1, pr2],
            ["p1 Prior", "p2 Prior"],
            x_title="p1 & p2",
            width=opts.plot_width,
            height=opts.plot_height,
        )
    else:
        xx, pr_y = _ab_prior_curve(
            opts.prior_plot_type, opts.normal_prior_mean, opts.normal_prior_sd
        )
        spec_pr = plot_single_density(
            x=xx,
            density=pr_y,
            x_label=_ab_what_label(opts.prior_plot_type),
            curve_label="Prior",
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
    """Bayesian A/B Test powered by `jaspbayes_rs.ab_test_bf`."""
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

    sum_p = (
        opts.prior_model_probability_equal
        + opts.prior_model_probability_greater
        + opts.prior_model_probability_less
        + opts.prior_model_probability_two_sided
    )
    if not math.isfinite(sum_p) or sum_p <= 0.0:
        raise ValueError(
            "At least one hypothesis must have positive prior model probability."
        )

    p_eq = opts.prior_model_probability_equal / sum_p
    p_gt = opts.prior_model_probability_greater / sum_p
    p_lt = opts.prior_model_probability_less / sum_p
    p_two = opts.prior_model_probability_two_sided / sum_p

    y1_tot, n1_tot, y2_tot, n2_tot = y1_seq[-1], n1_seq[-1], y2_seq[-1], n2_seq[-1]
    fit = _ab_fit_step(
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

    pprobs = fit["post_probs"]  # [H1, H+, H-, H0]
    raw_rows: list[dict[str, Any]] = []
    if p_eq > 0.0:
        raw_rows.append(
            {
                "models": "Log odds ratio = 0",
                "prior_prob": p_eq,
                "post_prob": float(pprobs[3]),
                "bf10": 1.0,
                "log_bf10": 0.0,
            }
        )
    if p_gt > 0.0:
        raw_rows.append(
            {
                "models": "Log odds ratio > 0",
                "prior_prob": p_gt,
                "post_prob": float(pprobs[1]),
                "bf10": float(fit["bf_plus_0"]),
                "log_bf10": float(fit["log_bf_plus_0"]),
            }
        )
    if p_lt > 0.0:
        raw_rows.append(
            {
                "models": "Log odds ratio < 0",
                "prior_prob": p_lt,
                "post_prob": float(pprobs[2]),
                "bf10": float(fit["bf_minus_0"]),
                "log_bf10": float(fit["log_bf_minus_0"]),
            }
        )
    if p_two > 0.0:
        raw_rows.append(
            {
                "models": "Log odds ratio ≠ 0",
                "prior_prob": p_two,
                "post_prob": float(pprobs[0]),
                "bf10": float(fit["bf10"]),
                "log_bf10": float(fit["log_bf10"]),
            }
        )

    if opts.bayes_factor_order == "bestModelTop" and raw_rows:
        raw_rows.sort(key=lambda r: r["post_prob"], reverse=True)
        best_lbf = raw_rows[0]["log_bf10"]
        if math.isfinite(best_lbf):
            for r in raw_rows:
                lbf_rel = r["log_bf10"] - best_lbf
                r["log_bf10"] = lbf_rel
                r["bf10"] = safe_exp(lbf_rel)

    bf_lbl = bf_col_label(opts.bayes_factor_type, "twoSided")
    out_rows = [
        {
            "models": r["models"],
            "prior_prob": r["prior_prob"],
            "post_prob": r["post_prob"],
            "bf": recode_bf(
                r["bf10"], opts.bayes_factor_type, log_bf10=r["log_bf10"]
            ),
        }
        for r in raw_rows
    ]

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
        footnotes=make_footnotes(
            [
                "A positive log odds ratio means that the success rate in Group 2 is higher than in Group 1."
            ]
        ),
    )

    if opts.descriptives_table:
        desc_cols = [
            jasp.TableColumn(key="group", label="", type="string"),
            jasp.TableColumn(key="counts", label="Counts", type="int"),
            jasp.TableColumn(key="total", label="Total", type="int"),
            jasp.TableColumn(key="proportion", label="Proportion", type="number"),
        ]
        desc_rows = [
            {
                "group": "Group 1",
                "counts": y1_tot,
                "total": n1_tot,
                "proportion": float(y1_tot) / float(n1_tot) if n1_tot > 0 else float("nan"),
            },
            {
                "group": "Group 2",
                "counts": y2_tot,
                "total": n2_tot,
                "proportion": float(y2_tot) / float(n2_tot) if n2_tot > 0 else float("nan"),
            },
        ]
        report.table("descriptives", "Descriptives", columns=desc_cols, rows=desc_rows)

    if opts.prior_posterior_plot:
        pp = _ab_posterior_curves(
            opts.prior_posterior_plot_type,
            y1_tot,
            n1_tot,
            y2_tot,
            n2_tot,
            opts.normal_prior_mean,
            opts.normal_prior_sd,
            fit,
        )
        if opts.prior_posterior_plot_type == "p1P2":
            spec_pp: Any = plot_ab_p1p2(
                pp["xx"],
                pp["y_list"],
                ["p1 Prior", "p1 Posterior", "p2 Prior", "p2 Posterior"],
                x_title="p1 & p2",
                width=opts.plot_width,
                height=opts.plot_height,
            )
        else:
            spec_pp = plot_prior_posterior_at(
                x=pp["xx"],
                prior_density=pp["prior"],
                posterior_density=pp["post"],
                bf10=float(fit["bf10"]),
                log_bf10=float(fit["log_bf10"]),
                null_x=pp["null_x"],
                median=pp["median"],
                ci_lower=pp["ci_lo"],
                ci_upper=pp["ci_hi"],
                ci_level=0.95,
                parameter_label=_ab_what_label(opts.prior_posterior_plot_type),
                hypothesis="two-sided",
                bf_type=opts.bayes_factor_type,
                show_pizza=True,
                show_savage_dickey=(opts.prior_posterior_plot_type == "logOddsRatio"),
                show_cri=True,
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
        seq_res = _ab_seq_step(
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
            spec_seq = plot_sequential_probs(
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
        rob = _ab_rob_step(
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
        bftype = opts.bf_robustness_plot_type
        key_map = {
            "BF10": "log_bf10",
            "BF01": "log_bf10",
            "BF+0": "log_bf_plus_0",
            "BF0+": "log_bf_plus_0",
            "BF-0": "log_bf_minus_0",
            "BF0-": "log_bf_minus_0",
        }
        invert = bftype in {"BF01", "BF0+", "BF0-"}
        bf_vals = [
            safe_exp(-lbf) if invert else safe_exp(lbf)
            for lbf in rob[key_map[bftype]]
        ]
        spec_rob = plot_ab_robustness_heatmap(
            mu_vals=rob["mu"],
            sigma_vals=rob["sigma"],
            bf_vals=bf_vals,
            bf_label=bftype,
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
