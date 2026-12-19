"""Classical and Bayesian Log-Linear Regression (`RegressionLogLinear`, `RegressionLogLinearBayesian`)."""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

import jasp
import jasp_graphs as jg

from ._common import (
    bf_col_label,
    coerce_single_str,
    coerce_str_list,
    import_jaspbayes,
    is_numeric_dtype,
    make_footnotes,
    normalize_ci_level,
    parse_model_terms,
    recode_bf,
    series_factor_levels,
    series_to_factor_labels,
    series_to_numeric,
    sorted_levels,
    unwrap_qml,
    vovk_sellke_mpr,
)


class RegressionLogLinearOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    count: str = ""
    factors: list[str] = Field(default_factory=list)
    model_terms: list[dict[str, Any]] = Field(default_factory=list, alias="modelTerms")
    regression_coefficients_estimates: bool = Field(
        default=False, alias="regressionCoefficientsEstimates"
    )
    regression_coefficients_ci: bool = Field(
        default=False, alias="regressionCoefficientsCi"
    )
    regression_coefficients_ci_level: float = Field(
        default=0.95, alias="regressionCoefficientsCiLevel", gt=0.0, lt=1.0
    )
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    plot_width: int = Field(default=480, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=320, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "count" in out:
            out["count"] = coerce_single_str(out["count"])
        if "factors" in out:
            out["factors"] = coerce_str_list(out["factors"])
        for mk in ("modelTerms", "model_terms"):
            if mk in out:
                raw_mt = unwrap_qml(out[mk])
                out[mk] = raw_mt if isinstance(raw_mt, list) else []
        for k in ("regressionCoefficientsCiLevel", "regression_coefficients_ci_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


class RegressionLogLinearBayesianOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    count: str = ""
    factors: list[str] = Field(default_factory=list)
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    prior_shape: float = Field(default=-1.0, alias="priorShape", ge=-1.0)
    prior_scale: float = Field(default=0.0, alias="priorScale")
    model_cut_off_best_displayed: int = Field(
        default=2, alias="modelCutOffBestDisplayed", ge=2, le=10000
    )
    model_cut_off_posterior_probability: float = Field(
        default=0.1, alias="modelCutOffPosteriorProbability", ge=0.0, le=0.5
    )
    model_terms: list[dict[str, Any]] = Field(default_factory=list, alias="modelTerms")
    regression_coefficients_estimates: bool = Field(
        default=False, alias="regressionCoefficientsEstimates"
    )
    regression_coefficients_ci: bool = Field(
        default=False, alias="regressionCoefficientsCi"
    )
    regression_coefficients_ci_level: float = Field(
        default=0.95, alias="regressionCoefficientsCiLevel", gt=0.0, lt=1.0
    )
    regression_coefficients_submodel: bool = Field(
        default=False, alias="regressionCoefficientsSubmodel"
    )
    regression_coefficients_submodel_no: int = Field(
        default=1, alias="regressionCoefficientsSubmodelNo", ge=1, le=10000
    )
    regression_coefficients_submodel_ci: bool = Field(
        default=False, alias="regressionCoefficientsSubmodelCi"
    )
    regression_coefficients_submodel_ci_level: float = Field(
        default=0.95, alias="regressionCoefficientsSubmodelCiLevel", gt=0.0, lt=1.0
    )
    sampling_method: Literal["auto", "manual"] = Field(
        default="auto", alias="samplingMethod"
    )
    sampling_method_manual_samples: int = Field(
        default=10000, alias="samplingMethodManualSamples", ge=0, le=1000000
    )
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = 1
    plot_width: int = Field(default=480, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=320, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "count" in out:
            out["count"] = coerce_single_str(out["count"])
        if "factors" in out:
            out["factors"] = coerce_str_list(out["factors"])
        for mk in ("modelTerms", "model_terms"):
            if mk in out:
                raw_mt = unwrap_qml(out[mk])
                out[mk] = raw_mt if isinstance(raw_mt, list) else []
        for k in (
            "regressionCoefficientsCiLevel",
            "regression_coefficients_ci_level",
            "regressionCoefficientsSubmodelCiLevel",
            "regression_coefficients_submodel_ci_level",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


def _prepare_loglinear_data(
    data: jasp.Dataset,
    facs: list[str],
    cnt_var: str,
    raw_terms: Any,
    *,
    shift_ref_to_last: bool,
) -> dict[str, Any]:
    req = list(dict.fromkeys([*facs, *([cnt_var] if cnt_var else [])]))
    df = data.select(req).to_polars()

    fac_labels = {fv: series_to_factor_labels(df.get_column(fv)) for fv in facs}
    for fv in facs:
        if any(v is None for v in fac_labels[fv]):
            raise ValueError(
                f"Missing values are not allowed in factor '{data.display_name(fv)}'."
            )
    cnt_arr = series_to_numeric(df.get_column(cnt_var)) if cnt_var else None
    if cnt_arr is not None:
        if np.any(np.isnan(cnt_arr)):
            raise ValueError("Missing values are not allowed in Counts.")
        if np.any(np.isinf(cnt_arr)):
            raise ValueError("Counts must be finite.")
        if np.any(cnt_arr < 0.0):
            raise ValueError("Counts must be non-negative.")

    kept_idx = list(range(df.height))
    if not kept_idx:
        raise ValueError("No valid complete observations.")

    disp_names = [data.display_name(fv) for fv in facs]
    lvls_by_fac: list[list[str]] = []
    for fv, dnm in zip(facs, disp_names):
        col_s = df.get_column(fv)
        lvls = sorted_levels(
            [fac_labels[fv][i] for i in kept_idx],
            numeric=is_numeric_dtype(col_s.dtype),
            level_order=series_factor_levels(col_s),
        )
        if len(lvls) < 2:
            raise ValueError(f"Factor '{dnm}' must have at least 2 levels.")
        if shift_ref_to_last:
            lvls = [*lvls[1:], lvls[0]]
        lvls_by_fac.append(lvls)

    terms_parsed = parse_model_terms(
        raw_terms, default_factors=facs, include_interactions=True
    )
    fac_to_idx = {fv: i for i, fv in enumerate(facs)}
    term_indices: list[list[int]] = []
    seen_terms: set[tuple[int, ...]] = set()
    for tm in terms_parsed:
        idxs = tuple(sorted({fac_to_idx[c] for c in tm["components"] if c in fac_to_idx}))
        if idxs and idxs not in seen_terms:
            seen_terms.add(idxs)
            term_indices.append(list(idxs))
    if not term_indices:
        raise ValueError("At least one model term is required.")
    for idxs in seen_terms:
        if len(idxs) >= 2:
            for k in range(1, len(idxs)):
                for sub in itertools.combinations(idxs, k):
                    if sub not in seen_terms:
                        raise ValueError(
                            "All lower-order main effects and interactions must be included when specifying an interaction term."
                        )

    lvl_maps = [{lv: i for i, lv in enumerate(lvls)} for lvls in lvls_by_fac]

    if not cnt_var:
        # Aggregate counts per unique factor combination (sorted by factor level order)
        cell_counts: dict[tuple[int, ...], int] = {}
        for i in kept_idx:
            key = tuple(lvl_maps[fi][str(fac_labels[fv][i])] for fi, fv in enumerate(facs))
            cell_counts[key] = cell_counts.get(key, 0) + 1
        sorted_keys = sorted(cell_counts.keys())
        counts_vec = [float(cell_counts[k]) for k in sorted_keys]
        factor_indices = [[k[fi] for k in sorted_keys] for fi in range(len(facs))]
    else:
        assert cnt_arr is not None
        counts_vec = [float(cnt_arr[i]) for i in kept_idx]
        factor_indices = [
            [lvl_maps[fi][str(fac_labels[fv][i])] for i in kept_idx]
            for fi, fv in enumerate(facs)
        ]

    return {
        "counts": counts_vec,
        "lvls_by_fac": lvls_by_fac,
        "factor_levels": [len(lvls) for lvls in lvls_by_fac],
        "factor_indices": factor_indices,
        "term_indices": term_indices,
        "disp_names": disp_names,
    }


def _poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    mu_safe = np.maximum(mu, 1e-15)
    pos = y > 0.0
    term = np.zeros_like(y, dtype=np.float64)
    term[pos] = y[pos] * np.log(y[pos] / mu_safe[pos])
    dev = 2.0 * float(np.sum(term - (y - mu_safe)))
    return max(0.0, dev)


def _fit_poisson_glm(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Damped IRLS Poisson GLM matching R `stats::glm(..., family=poisson())`."""
    n, p = x.shape
    mu = np.maximum(y, 0.5)
    eta = np.log(mu)
    beta = np.zeros(p, dtype=np.float64)

    # Identify independent columns via QR with tolerance
    q_full, r_full = np.linalg.qr(x, mode="reduced")
    diag_r = np.abs(np.diag(r_full))
    tol = max(n, p) * np.finfo(np.float64).eps * (float(np.max(diag_r)) if len(diag_r) else 1.0)
    keep_cols = [i for i, d in enumerate(diag_r) if d > tol]
    x_red = x[:, keep_cols]
    rank = len(keep_cols)

    dev_prev = _poisson_deviance(y, mu)
    beta_red = np.zeros(rank, dtype=np.float64)

    for _ in range(60):
        jasp.check_cancelled()
        w = np.maximum(mu, 1e-12)
        z = eta + (y - mu) / w
        sw = np.sqrt(w)
        xw = x_red * sw[:, None]
        zw = z * sw
        beta_new, _, _, _ = np.linalg.lstsq(xw, zw, rcond=None)
        eta_new = np.clip(x_red @ beta_new, -30.0, 30.0)
        mu_new = np.exp(eta_new)
        dev_new = _poisson_deviance(y, mu_new)
        beta_red = beta_new
        eta = eta_new
        mu = mu_new
        if abs(dev_new - dev_prev) / (dev_new + 0.1) < 1e-11:
            dev_prev = dev_new
            break
        dev_prev = dev_new

    w_final = np.maximum(mu, 1e-12)
    xtwx = x_red.T @ (w_final[:, None] * x_red)
    try:
        cov_red = np.linalg.inv(xtwx)
    except np.linalg.LinAlgError:
        cov_red = np.linalg.pinv(xtwx)
    se_red = np.sqrt(np.maximum(np.diag(cov_red), 0.0))

    est = np.full(p, np.nan, dtype=np.float64)
    se = np.full(p, np.nan, dtype=np.float64)
    z_vals = np.full(p, np.nan, dtype=np.float64)
    p_vals = np.full(p, np.nan, dtype=np.float64)
    for k, col_idx in enumerate(keep_cols):
        est[col_idx] = float(beta_red[k])
        se[col_idx] = float(se_red[k])
        if se_red[k] > 0.0:
            zv = float(beta_red[k] / se_red[k])
            z_vals[col_idx] = zv
            p_vals[col_idx] = float(2.0 * stats.norm.sf(abs(zv)))

    return {
        "rank": rank,
        "res_df": max(0, n - rank),
        "res_dev": dev_prev,
        "est": est,
        "se": se,
        "z": z_vals,
        "p": p_vals,
    }


@jasp.step(cache="auto")
def _loglin_fit_step(
    counts: list[float],
    factor_indices: list[list[int]],
    factor_n_levels: list[int],
    term_indices: list[list[int]],
) -> dict[str, Any]:
    y = np.asarray(counts, dtype=np.float64)
    n = len(y)
    cols: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
    coef_specs: list[list[tuple[int, int]]] = [[]]
    term_col_ranges: list[tuple[int, int, list[int]]] = []

    for term in term_indices:
        start = len(cols)
        non_ref_lists = [list(range(1, factor_n_levels[fi])) for fi in term]
        # Match R model.matrix ordering: first factor varies fastest
        for combo_rev in itertools.product(*reversed(non_ref_lists)):
            combo = list(reversed(combo_rev))
            col_vec = np.ones(n, dtype=np.float64)
            spec_pairs: list[tuple[int, int]] = []
            for fi, li in zip(term, combo):
                f_arr = np.asarray(factor_indices[fi], dtype=np.int64)
                col_vec *= (f_arr == li).astype(np.float64)
                spec_pairs.append((fi, li))
            cols.append(col_vec)
            coef_specs.append(spec_pairs)
        end = len(cols)
        term_col_ranges.append((start, end, list(term)))

    x_full = np.column_stack(cols)

    # Sequential Type-I ANOVA
    null_fit = _fit_poisson_glm(x_full[:, :1], y)
    prev_dev = null_fit["res_dev"]
    prev_df = null_fit["res_df"]
    anova_rows: list[dict[str, Any]] = [
        {
            "term": None,
            "df": None,
            "dev": None,
            "res_df": int(prev_df),
            "res_dev": 0.0 if abs(prev_dev) < 1e-4 else float(prev_dev),
            "p": None,
        }
    ]

    full_fit = null_fit
    for idx, (_start, end, term_spec) in enumerate(term_col_ranges):
        fit_k = _fit_poisson_glm(x_full[:, :end], y)
        df_k = prev_df - fit_k["res_df"]
        dev_k = max(0.0, prev_dev - fit_k["res_dev"])
        p_k = float(stats.chi2.sf(dev_k, df_k)) if df_k > 0 else float("nan")
        r_dev = 0.0 if abs(fit_k["res_dev"]) < 1e-4 else float(fit_k["res_dev"])
        anova_rows.append(
            {
                "term": term_spec,
                "df": int(df_k),
                "dev": float(dev_k),
                "res_df": int(fit_k["res_df"]),
                "res_dev": r_dev,
                "p": p_k,
            }
        )
        prev_df = fit_k["res_df"]
        prev_dev = fit_k["res_dev"]
        if idx == len(term_col_ranges) - 1:
            full_fit = fit_k

    return {
        "anova": anova_rows,
        "coef_specs": coef_specs,
        "est": full_fit["est"].tolist(),
        "se": full_fit["se"].tolist(),
        "z": full_fit["z"].tolist(),
        "p": full_fit["p"].tolist(),
    }


def _bloglin_bf_impl(
    counts: list[float],
    factor_levels: list[int],
    factor_indices: list[list[int]],
    term_indices: list[list[int]],
    prior_shape: float,
    prior_scale: float,
    n_samples: int,
    n_burnin: int,
    ci_level: float,
    seed: int,
) -> dict[str, Any]:
    jb = import_jaspbayes()
    try:
        res = jb.loglinear_bf(
            [float(c) for c in counts],
            [int(l) for l in factor_levels],
            [[int(v) for v in col] for col in factor_indices],
            [[int(t) for t in tm] for tm in term_indices],
            prior="SBH",
            prior_shape=float(prior_shape),
            prior_scale=float(prior_scale),
            n_samples=int(n_samples),
            n_burnin=int(n_burnin),
            null_move_prob=0.5,
            ci_level=float(ci_level),
            seed=int(seed),
        )
    except Exception as exc:
        raise ValueError(
            f"Numerical error during Bayesian log-linear sampling: {exc}"
        ) from exc
    return res


@jasp.step(cache="always")
def _bloglin_bf_step(
    counts: list[float],
    factor_levels: list[int],
    factor_indices: list[list[int]],
    term_indices: list[list[int]],
    prior_shape: float,
    prior_scale: float,
    n_samples: int,
    n_burnin: int,
    ci_level: float,
    seed: int,
) -> dict[str, Any]:
    return _bloglin_bf_impl(
        counts,
        factor_levels,
        factor_indices,
        term_indices,
        prior_shape,
        prior_scale,
        n_samples,
        n_burnin,
        ci_level,
        seed,
    )


@jasp.analysis("RegressionLogLinear")
def regression_log_linear(
    data: jasp.Dataset, opts: RegressionLogLinearOptions
) -> jasp.Report:
    """Classical Log-Linear Regression (Poisson GLM)."""
    report = jasp.Report()
    if not opts.factors:
        report.callout(
            "hint",
            "Assign at least one Factor to run Log-Linear Regression.",
            level="info",
            title="Log-Linear Regression",
        )
        return report

    prep = _prepare_loglinear_data(
        data, opts.factors, opts.count, opts.model_terms, shift_ref_to_last=False
    )
    fit_res = _loglin_fit_step(
        prep["counts"],
        prep["factor_indices"],
        prep["factor_levels"],
        prep["term_indices"],
    )

    disp_names = prep["disp_names"]
    lvls_by_fac = prep["lvls_by_fac"]

    anv_cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="name", label="", type="string"),
        jasp.TableColumn(key="df", label="df", type="int"),
        jasp.TableColumn(key="dev", label="Deviance", type="number"),
        jasp.TableColumn(key="res_df", label="Residual df", type="int"),
        jasp.TableColumn(key="res_dev", label="Residual Deviance", type="number"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]
    if opts.vovk_sellke:
        anv_cols.append(
            jasp.TableColumn(key="vovk_sellke", label="VS-MPR*", type="number")
        )

    anv_rows: list[dict[str, Any]] = []
    for row in fit_res["anova"]:
        term_spec = row["term"]
        rr = {
            "name": "NULL"
            if term_spec is None
            else " ✻ ".join(disp_names[fi] for fi in term_spec),
            "df": row["df"],
            "dev": row["dev"],
            "res_df": row["res_df"],
            "res_dev": row["res_dev"],
            "p": row["p"],
        }
        if opts.vovk_sellke:
            rr["vovk_sellke"] = (
                vovk_sellke_mpr(row["p"]) if row["p"] is not None else None
            )
        anv_rows.append(rr)

    fn_vs = make_footnotes(
        [
            "* Vovk-Sellke Maximum p-Ratio: 1/(-e p log(p)) for p <= 0.37 (Sellke, Bayarri, & Berger, 2001)."
        ]
        if opts.vovk_sellke
        else []
    )
    report.table("anova", "ANOVA", columns=anv_cols, rows=anv_rows, footnotes=fn_vs)

    if opts.regression_coefficients_estimates:
        ci_lvl = opts.regression_coefficients_ci_level
        z_crit = float(stats.norm.ppf(1.0 - (1.0 - ci_lvl) / 2.0))
        c_cols: list[jasp.TableColumn] = [
            jasp.TableColumn(key="name", label="", type="string"),
            jasp.TableColumn(key="coeff", label="Estimate", type="number"),
            jasp.TableColumn(key="se", label="Standard Error", type="number"),
        ]
        if opts.regression_coefficients_ci:
            ov = f"{100.0 * ci_lvl:g}% Confidence Intervals"
            c_cols.append(
                jasp.TableColumn(key="lower", label="Lower", type="number", overtitle=ov)
            )
            c_cols.append(
                jasp.TableColumn(key="upper", label="Upper", type="number", overtitle=ov)
            )
        c_cols.append(jasp.TableColumn(key="z", label="Z", type="number"))
        c_cols.append(jasp.TableColumn(key="p", label="p", type="pvalue"))
        if opts.vovk_sellke:
            c_cols.append(
                jasp.TableColumn(key="vovk_sellke", label="VS-MPR*", type="number")
            )

        c_rows: list[dict[str, Any]] = []
        for spec_pairs, est_v, se_v, zv, pv in zip(
            fit_res["coef_specs"],
            fit_res["est"],
            fit_res["se"],
            fit_res["z"],
            fit_res["p"],
        ):
            nm = (
                "(Intercept)"
                if not spec_pairs
                else "*".join(
                    f"{disp_names[fi]} = {lvls_by_fac[fi][li]}"
                    for fi, li in spec_pairs
                )
            )
            rr: dict[str, Any] = {"name": nm, "coeff": est_v, "se": se_v}
            if opts.regression_coefficients_ci:
                rr["lower"] = (
                    est_v - z_crit * se_v
                    if math.isfinite(est_v) and math.isfinite(se_v)
                    else float("nan")
                )
                rr["upper"] = (
                    est_v + z_crit * se_v
                    if math.isfinite(est_v) and math.isfinite(se_v)
                    else float("nan")
                )
            rr["z"] = zv
            rr["p"] = pv
            if opts.vovk_sellke:
                rr["vovk_sellke"] = vovk_sellke_mpr(pv)
            c_rows.append(rr)

        report.table(
            "coefficients", "Coefficients", columns=c_cols, rows=c_rows, footnotes=fn_vs
        )

    return report


@jasp.analysis("RegressionLogLinearBayesian")
def regression_log_linear_bayesian(
    data: jasp.Dataset, opts: RegressionLogLinearBayesianOptions
) -> jasp.Report:
    """Bayesian Log-Linear Regression powered by `jaspbayes_rs.loglinear_bf`."""
    report = jasp.Report()
    if len(opts.factors) < 2:
        report.callout(
            "hint",
            "Assign at least two Factors to run Bayesian Log-Linear Regression.",
            level="info",
            title="Bayesian Log-Linear Regression",
        )
        return report

    prep = _prepare_loglinear_data(
        data, opts.factors, opts.count, opts.model_terms, shift_ref_to_last=False
    )
    if len(prep["term_indices"]) == 1 and not opts.count:
        raise ValueError(
            "At least two factors or terms are required when Counts is not specified."
        )

    n_samples = (
        2000
        if opts.sampling_method == "auto"
        else 2000 + int(opts.sampling_method_manual_samples)
    )
    n_burnin = int(0.2 * n_samples)
    seed_val = int(opts.seed) if opts.set_seed else 1
    need_main_ci = (
        opts.regression_coefficients_estimates and opts.regression_coefficients_ci
    )
    need_sub_ci = (
        opts.regression_coefficients_submodel and opts.regression_coefficients_submodel_ci
    )
    ci_lvl = opts.regression_coefficients_ci_level
    sub_ci = opts.regression_coefficients_submodel_ci_level
    if need_main_ci:
        primary_ci = ci_lvl
    elif need_sub_ci:
        primary_ci = sub_ci
    else:
        primary_ci = 0.95

    bloglin_fn = _bloglin_bf_step if opts.set_seed else _bloglin_bf_impl
    bcct_res = bloglin_fn(
        prep["counts"],
        prep["factor_levels"],
        prep["factor_indices"],
        prep["term_indices"],
        opts.prior_shape,
        opts.prior_scale,
        n_samples,
        n_burnin,
        primary_ci,
        seed_val,
    )

    term_labels = [
        " ✻ ".join(prep["disp_names"][fi] for fi in tm) for tm in prep["term_indices"]
    ]

    def _format_model_terms(t_idxs: list[int]) -> str:
        if not t_idxs:
            return "1"
        return " + ".join(term_labels[ti] for ti in t_idxs)

    def _format_param_name(factor_levels_pairs: list[tuple[int, int]]) -> str:
        if not factor_levels_pairs:
            return "(Intercept)"
        return "*".join(
            f"{prep['disp_names'][fi]} = {prep['lvls_by_fac'][fi][ci]}"
            for fi, ci in factor_levels_pairs
        )

    models_list = bcct_res["models"]
    n_visited = int(bcct_res["total_models_visited"])
    n_rep = min(n_visited, int(opts.model_cut_off_best_displayed))
    bf_type = opts.bayes_factor_type
    bf_lbl = bf_col_label(bf_type, "twoSided")

    mc_cols = [
        jasp.TableColumn(key="number", label="", type="int"),
        jasp.TableColumn(key="model", label="Models", type="string"),
        jasp.TableColumn(key="p_m_data", label="P(M|data)", type="number"),
        jasp.TableColumn(key="bf", label=bf_lbl, type="number"),
    ]
    mc_rows = [
        {
            "number": idx,
            "model": _format_model_terms(m["term_indices"]),
            "p_m_data": float(m["post_prob"]),
            "bf": recode_bf(float(m["bf10"]), bf_type),
        }
        for idx, m in enumerate(models_list[:n_rep], start=1)
    ]
    report.table(
        "model_comparison",
        "Model Comparison",
        columns=mc_cols,
        rows=mc_rows,
        footnotes=make_footnotes([f"Total number of models visited = {n_visited}"]),
    )

    if opts.regression_coefficients_estimates:
        cutoff = opts.model_cut_off_posterior_probability
        summaries = [
            s
            for s in bcct_res["summaries"]
            if s["term_index"] is None or float(s["post_prob"]) >= cutoff
        ]
        s_cols: list[jasp.TableColumn] = [
            jasp.TableColumn(key="name", label="", type="string"),
            jasp.TableColumn(key="post_prob", label="P(incl|data)", type="number"),
            jasp.TableColumn(key="post_mean", label="Mean", type="number"),
            jasp.TableColumn(key="post_var", label="Variance", type="number"),
        ]
        if opts.regression_coefficients_ci:
            ov = f"{100.0 * ci_lvl:g}% Credible intervals"
            s_cols.append(
                jasp.TableColumn(
                    key="lower_lim", label="Lower", type="number", overtitle=ov
                )
            )
            s_cols.append(
                jasp.TableColumn(
                    key="upper_lim", label="Upper", type="number", overtitle=ov
                )
            )

        s_rows: list[dict[str, Any]] = []
        for s in summaries:
            rr: dict[str, Any] = {
                "name": _format_param_name(s["factor_levels"]),
                "post_prob": float(s["post_prob"]),
                "post_mean": float(s["post_mean"]),
                "post_var": float(s["post_var"]),
            }
            if opts.regression_coefficients_ci:
                rr["lower_lim"] = float(s["ci_lower"])
                rr["upper_lim"] = float(s["ci_upper"])
            s_rows.append(rr)
        report.table(
            "posterior_summary",
            "Posterior Summary Statistics",
            columns=s_cols,
            rows=s_rows,
        )

    if opts.regression_coefficients_submodel:
        sub_no = int(opts.regression_coefficients_submodel_no)
        submodels = bcct_res["submodels"]
        if sub_no < 1 or sub_no > len(submodels):
            raise ValueError("Submodel specified is not within possible submodels.")

        if need_main_ci and need_sub_ci and abs(sub_ci - primary_ci) > 1e-9:
            # jaspbayes_rs.loglinear_bf computes CIs in Rust and does not return raw draws.
            sub_res = bloglin_fn(
                prep["counts"],
                prep["factor_levels"],
                prep["factor_indices"],
                prep["term_indices"],
                opts.prior_shape,
                opts.prior_scale,
                n_samples,
                n_burnin,
                sub_ci,
                seed_val,
            )
            submodels = sub_res["submodels"]

        sm = submodels[sub_no - 1]
        if int(sm.get("n_draws", 0)) < 2:
            raise ValueError(
                "The submodel may be visited too rarely after the burn-in. Try to increase the number of MCMC samples or change the seed."
            )
        sub_cols: list[jasp.TableColumn] = [
            jasp.TableColumn(key="name", label="", type="string"),
            jasp.TableColumn(key="post_mean", label="Mean", type="number"),
            jasp.TableColumn(key="post_var", label="Variance", type="number"),
        ]
        if opts.regression_coefficients_submodel_ci:
            ov = f"{100.0 * sub_ci:.0f}% Credible intervals"
            sub_cols.append(
                jasp.TableColumn(
                    key="lower_lim", label="Lower", type="number", overtitle=ov
                )
            )
            sub_cols.append(
                jasp.TableColumn(
                    key="upper_lim", label="Upper", type="number", overtitle=ov
                )
            )

        sub_rows: list[dict[str, Any]] = []
        for p in sm["params"]:
            rr = {
                "name": _format_param_name(p["factor_levels"]),
                "post_mean": float(p["post_mean"]),
                "post_var": float(p["post_var"]),
            }
            if opts.regression_coefficients_submodel_ci:
                rr["lower_lim"] = float(p["ci_lower"])
                rr["upper_lim"] = float(p["ci_upper"])
            sub_rows.append(rr)

        sub_fml_str = _format_model_terms(sm["term_indices"])
        sub_fns = make_footnotes(
            [
                f"Model formula: {sub_fml_str}",
                f"Posterior model probability = {float(sm['post_prob']):.3f}",
            ]
        )
        report.table(
            "submodel_summary",
            f"Posterior Summary Statistics For Submodel {sub_no}",
            columns=sub_cols,
            rows=sub_rows,
            footnotes=sub_fns,
        )

    return report
