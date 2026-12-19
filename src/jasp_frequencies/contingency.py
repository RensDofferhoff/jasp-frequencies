"""Classical and Bayesian Contingency Tables (`ContingencyTables`, `ContingencyTablesBayesian`)."""

from __future__ import annotations

import itertools
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import special, stats
from scipy.stats import contingency as scipy_contingency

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
    parse_layers,
    recode_bf,
    series_factor_levels,
    series_to_factor_labels,
    series_to_numeric,
    sorted_levels,
    to_jg_hypothesis,
    to_scipy_alternative,
    vovk_sellke_mpr,
)
from .plots import plot_prior_posterior_at, plot_single_density

SamplingModel = Literal[
    "poisson",
    "jointMultinomial",
    "independentMultinomialRowsFixed",
    "independentMultinomialColumnsFixed",
    "hypergeometric",
]


class ContingencyTablesOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    rows: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    counts: str = ""
    layers: list[dict[str, Any]] = Field(default_factory=list)
    chi_squared: bool = Field(default=True, alias="chiSquared")
    chi_squared_continuity_correction: bool = Field(
        default=False, alias="chiSquaredContinuityCorrection"
    )
    mc_nemar_chi_squared: bool = Field(default=False, alias="mcNemarChiSquared")
    mc_nemar_chi_squared_continuity_correction: bool = Field(
        default=False, alias="mcNemarChiSquaredContinuityCorrection"
    )
    likelihood_ratio: bool = Field(default=False, alias="likelihoodRatio")
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    odds_ratio: bool = Field(default=False, alias="oddsRatio")
    odds_ratio_as_log_odds: bool = Field(default=True, alias="oddsRatioAsLogOdds")
    odds_ratio_ci_level: float = Field(
        default=0.95, alias="oddsRatioCiLevel", gt=0.0, lt=1.0
    )
    odds_ratio_alternative: AlternativeQML = Field(
        default="twoSided", alias="oddsRatioAlternative"
    )
    contingency_coefficient: bool = Field(default=False, alias="contingencyCoefficient")
    phi_and_cramers_v: bool = Field(default=False, alias="phiAndCramersV")
    lambda_stat: bool = Field(default=False, alias="lambda")
    uncertainty_coefficient: bool = Field(default=False, alias="uncertaintyCoefficient")
    gamma: bool = False
    somers_d: bool = Field(default=False, alias="somersD")
    kendalls_tau_b: bool = Field(default=False, alias="kendallsTauB")
    kendalls_tau_c: bool = Field(default=False, alias="kendallsTauC")
    by_interval_eta: bool = Field(default=False, alias="byIntervalEta")
    cochran_and_mantel: bool = Field(default=False, alias="cochranAndMantel")
    test_odds_ratio_equals: float = Field(
        default=1.0, alias="testOddsRatioEquals", gt=0.0
    )
    counts_observed: bool = Field(default=True, alias="countsObserved")
    counts_expected: bool = Field(default=False, alias="countsExpected")
    counts_hidden_small_counts: bool = Field(
        default=False, alias="countsHiddenSmallCounts"
    )
    counts_hidden_small_counts_threshold: int = Field(
        default=5, alias="countsHiddenSmallCountsThreshold", ge=0
    )
    z_test_column_comparison: bool = Field(
        default=False, alias="zTestColumnComparison"
    )
    z_test_adjusted_p_values: bool = Field(default=False, alias="zTestAdjustedPValues")
    residuals_unstandardized: bool = Field(
        default=False, alias="residualsUnstandardized"
    )
    residuals_pearson: bool = Field(default=False, alias="residualsPearson")
    residuals_standardized: bool = Field(default=False, alias="residualsStandardized")
    percentages_row: bool = Field(default=False, alias="percentagesRow")
    percentages_column: bool = Field(default=False, alias="percentagesColumn")
    percentages_total: bool = Field(default=False, alias="percentagesTotal")
    margin_show_totals: bool = Field(default=True, alias="marginShowTotals")
    row_order: Literal["ascending", "descending"] = Field(
        default="ascending", alias="rowOrder"
    )
    column_order: Literal["ascending", "descending"] = Field(
        default="ascending", alias="columnOrder"
    )
    plot_width: int = Field(default=480, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=320, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("rows", "columns"):
            if k in out:
                out[k] = coerce_str_list(out[k])
        if "counts" in out:
            out["counts"] = coerce_single_str(out["counts"])
        if "layers" in out:
            out["layers"] = parse_layers(out["layers"])
        for k in ("oddsRatioCiLevel", "odds_ratio_ci_level"):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


class ContingencyTablesBayesianOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    rows: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    counts: str = ""
    layers: list[dict[str, Any]] = Field(default_factory=list)
    sampling_model: SamplingModel = Field(
        default="independentMultinomialRowsFixed", alias="samplingModel"
    )
    odds_ratio: bool = Field(default=False, alias="oddsRatio")
    odds_ratio_ci_level: float = Field(
        default=0.95, alias="oddsRatioCiLevel", gt=0.0, lt=1.0
    )
    cramers_v: bool = Field(default=False, alias="cramersV")
    cramers_v_ci_level: float = Field(
        default=0.95, alias="cramersVCiLevel", gt=0.0, lt=1.0
    )
    alternative: AlternativeQML = "twoSided"
    posterior_odds_ratio_plot: bool = Field(
        default=False, alias="posteriorOddsRatioPlot"
    )
    posterior_odds_ratio_plot_additional_info: bool = Field(
        default=True, alias="posteriorOddsRatioPlotAdditionalInfo"
    )
    cramers_v_plot: bool = Field(default=False, alias="cramersVPlot")
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    prior_concentration: float = Field(
        default=1.0, alias="priorConcentration", ge=1.0
    )
    counts_observed: bool = Field(default=True, alias="countsObserved")
    counts_expected: bool = Field(default=False, alias="countsExpected")
    residuals_unstandardized: bool = Field(
        default=False, alias="residualsUnstandardized"
    )
    residuals_pearson: bool = Field(default=False, alias="residualsPearson")
    residuals_standardized: bool = Field(default=False, alias="residualsStandardized")
    percentages_row: bool = Field(default=False, alias="percentagesRow")
    percentages_column: bool = Field(default=False, alias="percentagesColumn")
    percentages_total: bool = Field(default=False, alias="percentagesTotal")
    margin_show_totals: bool = Field(default=True, alias="marginShowTotals")
    row_order: Literal["ascending", "descending"] = Field(
        default="ascending", alias="rowOrder"
    )
    column_order: Literal["ascending", "descending"] = Field(
        default="ascending", alias="columnOrder"
    )
    set_seed: bool = Field(default=False, alias="setSeed")
    seed: int = 1
    plot_width: int = Field(default=320, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=240, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("rows", "columns"):
            if k in out:
                out[k] = coerce_str_list(out[k])
        if "counts" in out:
            out["counts"] = coerce_single_str(out["counts"])
        if "layers" in out:
            out["layers"] = parse_layers(out["layers"])
        for k in (
            "oddsRatioCiLevel",
            "odds_ratio_ci_level",
            "cramersVCiLevel",
            "cramers_v_ci_level",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        return out


def _gk_gamma(mat: np.ndarray, level: float = 0.95) -> dict[str, Any]:
    """Goodman-Kruskal gamma, concordant/discordant pairs, SE, and CI."""
    n_r, n_c = mat.shape
    pi_c = np.zeros((n_r, n_c), dtype=np.float64)
    pi_d = np.zeros((n_r, n_c), dtype=np.float64)
    for i in range(n_r):
        for j in range(n_c):
            c_val = 0.0
            d_val = 0.0
            if i > 0 and j > 0:
                c_val += float(np.sum(mat[:i, :j]))
            if i + 1 < n_r and j + 1 < n_c:
                c_val += float(np.sum(mat[i + 1 :, j + 1 :]))
            if i > 0 and j + 1 < n_c:
                d_val += float(np.sum(mat[:i, j + 1 :]))
            if i + 1 < n_r and j > 0:
                d_val += float(np.sum(mat[i + 1 :, :j]))
            pi_c[i, j] = c_val
            pi_d[i, j] = d_val

    c_tot = float(np.sum(pi_c * mat)) / 2.0
    d_tot = float(np.sum(pi_d * mat)) / 2.0
    denom = c_tot + d_tot
    if denom <= 0.0:
        return {
            "gamma": float("nan"),
            "sigma": float("nan"),
            "ci": (float("nan"), float("nan")),
            "C": c_tot,
            "D": d_tot,
        }
    gamma = (c_tot - d_tot) / denom
    psi = 2.0 * (d_tot * pi_c - c_tot * pi_d) / (denom * denom)
    s1 = float(np.sum(mat * psi))
    sigma2 = max(0.0, float(np.sum(mat * (psi * psi))) - s1 * s1)
    sigma = math.sqrt(sigma2)
    z = float(stats.norm.ppf(1.0 - (1.0 - level) / 2.0))
    return {
        "gamma": gamma,
        "sigma": sigma,
        "ci": (max(-1.0, gamma - z * sigma), min(1.0, gamma + z * sigma)),
        "C": c_tot,
        "D": d_tot,
    }


def _kendall_from_matrix(mat: np.ndarray) -> tuple[float, float, float]:
    """Exact Kendall's tau-b, tie-corrected asymptotic Z, and two-sided normal p-value."""
    n = float(np.sum(mat))
    if n < 2.0:
        return float("nan"), float("nan"), float("nan")
    gk = _gk_gamma(mat)
    s_stat = gk["C"] - gk["D"]
    r_sums = np.sum(mat, axis=1)
    c_sums = np.sum(mat, axis=0)
    n0 = n * (n - 1.0) / 2.0
    tr = float(np.sum(r_sums * (r_sums - 1.0) / 2.0))
    tc = float(np.sum(c_sums * (c_sums - 1.0) / 2.0))
    denom_tb = math.sqrt(max(0.0, (n0 - tr) * (n0 - tc)))
    if denom_tb <= 0.0:
        return float("nan"), float("nan"), float("nan")
    tau_b = s_stat / denom_tb

    v0 = n * (n - 1.0) * (2.0 * n + 5.0)
    vt = float(np.sum(r_sums * (r_sums - 1.0) * (2.0 * r_sums + 5.0)))
    vu = float(np.sum(c_sums * (c_sums - 1.0) * (2.0 * c_sums + 5.0)))
    v1 = float(np.sum(r_sums * (r_sums - 1.0)) * np.sum(c_sums * (c_sums - 1.0)))
    v2 = float(
        np.sum(r_sums * (r_sums - 1.0) * (r_sums - 2.0))
        * np.sum(c_sums * (c_sums - 1.0) * (c_sums - 2.0))
    )
    var_s = (v0 - vt - vu) / 18.0
    if n > 1.0:
        var_s += v1 / (2.0 * n * (n - 1.0))
    if n > 2.0:
        var_s += v2 / (9.0 * n * (n - 1.0) * (n - 2.0))
    if var_s <= 0.0:
        return tau_b, float("nan"), float("nan")
    z = s_stat / math.sqrt(var_s)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return tau_b, z, p


def _build_strata(
    col_data: dict[str, list[str | None]],
    cnt_arr: np.ndarray | None,
    row_var: str,
    col_var: str,
    layer_vars: list[str],
    row_desc: bool,
    col_desc: bool,
    numeric_cols: dict[str, bool] | None = None,
    level_orders: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    n_rows = len(col_data[row_var])
    num_map = numeric_cols or {}
    lvl_map = level_orders or {}
    row_lvls = sorted_levels(
        col_data[row_var], numeric=num_map.get(row_var, False), level_order=lvl_map.get(row_var)
    )
    col_lvls = sorted_levels(
        col_data[col_var], numeric=num_map.get(col_var, False), level_order=lvl_map.get(col_var)
    )
    if row_desc:
        row_lvls = list(reversed(row_lvls))
    if col_desc:
        col_lvls = list(reversed(col_lvls))

    r_map = {lv: i for i, lv in enumerate(row_lvls)}
    c_map = {lv: i for i, lv in enumerate(col_lvls)}
    nr, nc = len(row_lvls), len(col_lvls)

    def _agg(indices: list[int]) -> np.ndarray:
        mat = np.zeros((nr, nc), dtype=np.float64)
        r_vals = col_data[row_var]
        c_vals = col_data[col_var]
        for idx in indices:
            rv = r_vals[idx]
            cv = c_vals[idx]
            if rv is None or cv is None:
                continue
            w = float(cnt_arr[idx]) if cnt_arr is not None else 1.0
            mat[r_map[rv], c_map[cv]] += w
        return mat

    if not layer_vars:
        strata = [{"layer_vals": [], "mat": _agg(list(range(n_rows)))}]
    else:
        lvl_lists = [
            sorted_levels(
                col_data[lv], numeric=num_map.get(lv, False), level_order=lvl_map.get(lv)
            )
            + [""]
            for lv in layer_vars
        ]
        # Reverse order on outer product to match R expand.grid (first factor varies fastest)
        combos = list(itertools.product(*reversed(lvl_lists)))
        strata = []
        for combo_rev in combos:
            combo = list(reversed(combo_rev))
            lvals = [v if v else "Total" for v in combo]
            idxs: list[int] = []
            for row_i in range(n_rows):
                match = True
                for lv, val in zip(layer_vars, combo):
                    if val and col_data[lv][row_i] != val:
                        match = False
                        break
                if match:
                    idxs.append(row_i)
            strata.append({"layer_vals": lvals, "mat": _agg(idxs)})

    return {"strata": strata, "row_lvls": row_lvls, "col_lvls": col_lvls}


def _emit_main_table(
    report: jasp.Report,
    tbl_id: str,
    strata_info: dict[str, Any],
    row_disp: str,
    col_disp: str,
    layer_disps: list[str],
    counts_fp: bool,
    opts: ContingencyTablesOptions | ContingencyTablesBayesianOptions,
) -> None:
    show_obs = opts.counts_observed
    show_exp = opts.counts_expected
    show_rpct = opts.percentages_row
    show_cpct = opts.percentages_column
    show_tpct = opts.percentages_total
    show_ru = opts.residuals_unstandardized
    show_rp = opts.residuals_pearson
    show_rs = opts.residuals_standardized

    active_metrics: list[str] = []
    if show_obs:
        active_metrics.append("counts")
    if show_exp:
        active_metrics.append("expected")
    if show_rpct:
        active_metrics.append("row_pct")
    if show_cpct:
        active_metrics.append("col_pct")
    if show_tpct:
        active_metrics.append("tot_pct")
    if show_ru:
        active_metrics.append("res_unstd")
    if show_rp:
        active_metrics.append("res_pearson")
    if show_rs:
        active_metrics.append("res_std")
    if not active_metrics:
        return

    metric_lbl = {
        "counts": "Count",
        "expected": "Expected count",
        "row_pct": "% within row",
        "col_pct": "% within column",
        "tot_pct": "% of total",
        "res_unstd": "Unstandardized residuals",
        "res_pearson": "Pearson residuals",
        "res_std": "Standardized residuals",
    }

    col_lvls: list[str] = strata_info["col_lvls"]
    col_keys = [f"c_{i}" for i in range(1, len(col_lvls) + 1)]
    layer_keys = [f"lay_{i}" for i in range(1, len(layer_disps) + 1)]
    hide_small = bool(getattr(opts, "counts_hidden_small_counts", False))
    hide_thr = int(getattr(opts, "counts_hidden_small_counts_threshold", 5))
    obs_only_int = (
        active_metrics == ["counts"] and not counts_fp and not hide_small
    )

    cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key=lk, label=ld, type="string")
        for lk, ld in zip(layer_keys, layer_disps)
    ]
    cols.append(jasp.TableColumn(key="row_level", label=row_disp, type="string"))
    if len(active_metrics) > 1:
        cols.append(jasp.TableColumn(key="metric", label="", type="string"))
    for ck, clv in zip(col_keys, col_lvls):
        ctype: Any = (
            "string"
            if (hide_small and show_obs and len(active_metrics) == 1)
            else ("int" if obs_only_int else "number")
        )
        cols.append(jasp.TableColumn(key=ck, label=clv, type=ctype, overtitle=col_disp))
    if opts.margin_show_totals:
        cols.append(
            jasp.TableColumn(
                key="total",
                label="Total",
                type="int" if obs_only_int else "number",
            )
        )

    rows: list[dict[str, Any]] = []
    for st in strata_info["strata"]:
        mat: np.ndarray = st["mat"]
        nr, nc = mat.shape
        r_tot = np.sum(mat, axis=1)
        c_tot = np.sum(mat, axis=0)
        g_tot = float(np.sum(mat))

        with np.errstate(divide="ignore", invalid="ignore"):
            if g_tot > 0.0:
                exp_m = np.outer(r_tot, c_tot) / g_tot
            else:
                exp_m = np.full((nr, nc), np.nan)
            rpct_m = mat / np.where(r_tot[:, None] > 0.0, r_tot[:, None], np.nan)
            cpct_m = mat / np.where(c_tot[None, :] > 0.0, c_tot[None, :], np.nan)
            tpct_m = mat / g_tot if g_tot > 0.0 else np.full((nr, nc), np.nan)
            ru_m = mat - exp_m
            rp_m = ru_m / np.sqrt(np.where(exp_m > 0.0, exp_m, np.nan))
            denom_std = exp_m * (
                1.0 - r_tot[:, None] / (g_tot if g_tot > 0.0 else np.nan)
            ) * (1.0 - c_tot[None, :] / (g_tot if g_tot > 0.0 else np.nan))
            rs_m = ru_m / np.sqrt(np.where(denom_std > 0.0, denom_std, np.nan))

        def _fill_layers(r: dict[str, Any], lvals: list[str]) -> dict[str, Any]:
            for lk, lv in zip(layer_keys, lvals):
                r[lk] = lv
            return r

        metric_mats = {
            "counts": mat,
            "expected": exp_m,
            "row_pct": rpct_m,
            "col_pct": cpct_m,
            "tot_pct": tpct_m,
            "res_unstd": ru_m,
            "res_pearson": rp_m,
            "res_std": rs_m,
        }

        for ri, rlv in enumerate(strata_info["row_lvls"]):
            for mk in active_metrics:
                row_obj = _fill_layers({"row_level": rlv}, st["layer_vals"])
                if len(active_metrics) > 1:
                    row_obj["metric"] = metric_lbl[mk]
                vals_vec = metric_mats[mk][ri, :]
                for ci, ck in enumerate(col_keys):
                    v = float(vals_vec[ci])
                    if (
                        mk == "counts"
                        and hide_small
                        and math.isfinite(v)
                        and 0.0 < v < hide_thr
                    ):
                        row_obj[ck] = (
                            f"< {hide_thr}" if len(active_metrics) == 1 else float("nan")
                        )
                    elif mk == "counts" and obs_only_int:
                        row_obj[ck] = int(round(v))
                    else:
                        row_obj[ck] = v
                if opts.margin_show_totals:
                    if mk == "counts":
                        row_obj["total"] = (
                            int(round(r_tot[ri])) if obs_only_int else float(r_tot[ri])
                        )
                    elif mk == "expected":
                        row_obj["total"] = float(np.sum(exp_m[ri, :]))
                    elif mk == "row_pct":
                        row_obj["total"] = float(np.sum(rpct_m[ri, :]))
                    elif mk in {"col_pct", "tot_pct"}:
                        row_obj["total"] = (
                            float(r_tot[ri]) / g_tot if g_tot > 0.0 else float("nan")
                        )
                    else:
                        row_obj["total"] = None
                rows.append(row_obj)

        if opts.margin_show_totals:
            for mk in active_metrics:
                if mk not in {"counts", "expected", "row_pct", "col_pct", "tot_pct"}:
                    continue
                row_obj = _fill_layers({"row_level": "Total"}, st["layer_vals"])
                if len(active_metrics) > 1:
                    row_obj["metric"] = metric_lbl[mk]
                if mk == "counts":
                    vals_vec = c_tot
                    tot_v: Any = int(round(g_tot)) if obs_only_int else g_tot
                elif mk == "expected":
                    vals_vec = np.sum(exp_m, axis=0)
                    tot_v = float(np.sum(exp_m))
                elif mk == "row_pct":
                    vals_vec = (
                        c_tot / g_tot if g_tot > 0.0 else np.full(nc, float("nan"))
                    )
                    tot_v = 1.0 if g_tot > 0.0 else float("nan")
                elif mk == "col_pct":
                    vals_vec = np.sum(cpct_m, axis=0)
                    tot_v = 1.0 if g_tot > 0.0 else float("nan")
                else:
                    vals_vec = np.sum(tpct_m, axis=0)
                    tot_v = 1.0 if g_tot > 0.0 else float("nan")
                for ci, ck in enumerate(col_keys):
                    v = float(vals_vec[ci])
                    row_obj[ck] = int(round(v)) if (mk == "counts" and obs_only_int) else v
                row_obj["total"] = tot_v
                rows.append(row_obj)

    fns = (
        make_footnotes([f"Each cell displays: {metric_lbl[active_metrics[0]]}"])
        if len(active_metrics) == 1
        else []
    )
    report.table(
        tbl_id,
        f"Contingency Tables ({row_disp} × {col_disp})",
        columns=cols,
        rows=rows,
        footnotes=fns,
    )


@jasp.step(cache="auto")
def _ct_chisq_step(mat_list: list[list[float]]) -> dict[str, Any]:
    mat = np.asarray(mat_list, dtype=np.float64)
    n_tot = float(np.sum(mat))
    df = (mat.shape[0] - 1) * (mat.shape[1] - 1)

    chi_stat = float("nan")
    chi_p = float("nan")
    chi_df: int | None = None
    chi_cc_stat: float | None = None
    chi_cc_p: float | None = None
    chi_cc_df: int | None = None
    mc_stat: float = float("nan")
    mc_p: float = float("nan")
    mc_df: int | None = None
    mc_cc_stat: float = float("nan")
    mc_cc_p: float = float("nan")
    mc_cc_df: int | None = None
    lr_stat = float("nan")
    lr_p = float("nan")
    lr_df: int | None = None
    cont_coef = float("nan")
    phi_coef = float("nan")
    cramer_v = float("nan")

    if mat.shape == (2, 2) and n_tot > 0.0:
        b = float(mat[0, 1])
        c = float(mat[1, 0])
        denom_mc = b + c
        if denom_mc > 0.0:
            mc_stat = (b - c) ** 2 / denom_mc
            mc_df = 1
            mc_p = float(stats.chi2.sf(mc_stat, 1))
            adj_mc = max(0.0, abs(b - c) - 1.0)
            mc_cc_stat = (adj_mc ** 2) / denom_mc
            mc_cc_df = 1
            mc_cc_p = float(stats.chi2.sf(mc_cc_stat, 1))

    if n_tot > 0.0 and np.all(np.sum(mat, axis=1) > 0.0) and np.all(np.sum(mat, axis=0) > 0.0):
        c_res = stats.chi2_contingency(mat, correction=False)
        chi_stat = float(c_res.statistic)
        chi_p = float(c_res.pvalue)
        chi_df = int(c_res.dof)

        if mat.shape == (2, 2):
            cc_res = stats.chi2_contingency(mat, correction=True)
            chi_cc_stat = float(cc_res.statistic)
            chi_cc_p = float(cc_res.pvalue)
            chi_cc_df = int(cc_res.dof)

        lr_res = stats.chi2_contingency(mat, lambda_="log-likelihood", correction=False)
        lr_stat = float(lr_res.statistic)
        lr_p = float(lr_res.pvalue)
        lr_df = int(lr_res.dof)

        cont_coef = math.sqrt(chi_stat / (chi_stat + n_tot))
        min_dim = min(mat.shape[0], mat.shape[1]) - 1
        cramer_v = math.sqrt(chi_stat / (n_tot * min_dim)) if min_dim > 0 else float("nan")
        if mat.shape == (2, 2):
            det = mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0]
            sgn = -1.0 if det < 0.0 else 1.0
            phi_coef = sgn * math.sqrt(chi_stat / n_tot)

    return {
        "n": n_tot,
        "df": df,
        "chi_stat": chi_stat,
        "chi_df": chi_df,
        "chi_p": chi_p,
        "chi_cc_stat": chi_cc_stat,
        "chi_cc_df": chi_cc_df,
        "chi_cc_p": chi_cc_p,
        "mc_stat": mc_stat,
        "mc_df": mc_df,
        "mc_p": mc_p,
        "mc_cc_stat": mc_cc_stat,
        "mc_cc_df": mc_cc_df,
        "mc_cc_p": mc_cc_p,
        "lr_stat": lr_stat,
        "lr_df": lr_df,
        "lr_p": lr_p,
        "cont_coef": cont_coef,
        "phi_coef": phi_coef,
        "cramer_v": cramer_v,
    }


def _ct_bayes_fit_impl(
    counts_flat: list[int],
    n_rows: int,
    n_cols: int,
    sampling_model: SamplingModel,
    prior_concentration: float,
    alternative: str,
    seed: int,
) -> dict[str, Any]:
    jb = import_jaspbayes()
    samp_map = {
        "poisson": "poisson",
        "jointMultinomial": "jointMulti",
        "independentMultinomialRowsFixed": "indepMultiRows",
        "independentMultinomialColumnsFixed": "indepMultiCols",
        "hypergeometric": "hypergeom",
    }
    is_hyper = sampling_model == "hypergeometric"
    alt_scipy = to_scipy_alternative(alternative)
    res = jb.contingency_table_bf(
        [int(c) for c in counts_flat],
        int(n_rows),
        int(n_cols),
        sampling=samp_map[sampling_model],
        prior_concentration=float(prior_concentration),
        posterior_samples=0 if is_hyper else 10000,
        ci_level=0.95,
        alternative=alt_scipy,
        return_samples=not is_hyper,
        seed=int(seed),
    )
    return {
        "total_count": int(res["total_count"]),
        "bf10": float(res["bf10"]),
        "log_bf10": float(res["log_bf10"]),
        "log_or_draws": list(res.get("log_or_draws") or []),
        "cramers_v_draws": list(res.get("cramers_v_draws") or []),
    }


@jasp.step(cache="always")
def _ct_bayes_fit_step(
    counts_flat: list[int],
    n_rows: int,
    n_cols: int,
    sampling_model: SamplingModel,
    prior_concentration: float,
    alternative: str,
    seed: int,
) -> dict[str, Any]:
    return _ct_bayes_fit_impl(
        counts_flat,
        n_rows,
        n_cols,
        sampling_model,
        prior_concentration,
        alternative,
        seed,
    )


def _summarize_lor_ci(
    draws: list[float], ci_level: float, alternative: str
) -> tuple[float, float, float, float, float]:
    arr = np.asarray(draws, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    m_lor = float(np.mean(arr))
    s_lor = max(float(np.std(arr, ddof=1)), 1e-12)
    lo_p = 0.5 * (1.0 - ci_level)
    hi_p = 1.0 - lo_p
    probs = np.array([lo_p, 0.5, hi_p], dtype=np.float64)
    if alternative == "twoSided":
        qs = stats.norm.ppf(probs, loc=m_lor, scale=s_lor)
    elif alternative == "greater":
        z_bound = m_lor / s_lor
        log_tail = float(special.log_ndtr(z_bound))
        z_vals = -special.ndtri_exp(np.log(1.0 - probs) + log_tail)
        qs = m_lor + s_lor * z_vals
    else:
        z_bound = -m_lor / s_lor
        log_tail = float(special.log_ndtr(z_bound))
        z_vals = special.ndtri_exp(np.log(probs) + log_tail)
        qs = m_lor + s_lor * z_vals
    return float(qs[1]), float(qs[0]), float(qs[2]), m_lor, s_lor


@jasp.analysis("ContingencyTables")
def contingency_tables(
    data: jasp.Dataset, opts: ContingencyTablesOptions
) -> jasp.Report:
    """Classical Contingency Tables."""
    report = jasp.Report()
    if not opts.rows or not opts.columns:
        report.callout(
            "hint",
            "Assign both Rows and Columns to compute Contingency Tables.",
            level="info",
            title="Contingency Tables",
        )
        return report

    layer_vars = [
        v
        for item in opts.layers
        for v in (item.get("variables") or [])
        if isinstance(v, str) and v
    ]
    cnt_var = opts.counts

    req = list(dict.fromkeys([*opts.rows, *opts.columns, *layer_vars, *([cnt_var] if cnt_var else [])]))
    df = data.select(req).to_polars()

    cnt_all: np.ndarray | None = None
    counts_fp = False
    if cnt_var:
        cnt_all = series_to_numeric(df.get_column(cnt_var))
        if np.any(np.isnan(cnt_all)):
            raise ValueError("Missing values are not allowed in the counts variable.")
        if np.any(np.isinf(cnt_all)) or np.any(cnt_all < 0.0):
            raise ValueError("Counts must be finite and non-negative.")
        counts_fp = bool(np.any(cnt_all != np.round(cnt_all)))

    all_factor_cols = list(dict.fromkeys([*opts.rows, *opts.columns, *layer_vars]))
    factor_level_orders = {
        col: series_factor_levels(df.get_column(col)) for col in all_factor_cols
    }
    factor_labels_all = {
        col: series_to_factor_labels(df.get_column(col)) for col in all_factor_cols
    }
    factor_is_numeric = {
        col: is_numeric_dtype(df.get_column(col).dtype) for col in all_factor_cols
    }
    layer_disps = [data.display_name(lv) for lv in layer_vars]
    layer_keys = [f"lay_{i}" for i in range(1, len(layer_disps) + 1)]

    def _add_layer_cols(cols: list[jasp.TableColumn]) -> list[jasp.TableColumn]:
        return [
            *[jasp.TableColumn(key=lk, label=ld, type="string") for lk, ld in zip(layer_keys, layer_disps)],
            *cols,
        ]

    def _fill_layer(row: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
        for lk, lv in zip(layer_keys, st["layer_vals"]):
            row[lk] = lv
        return row

    pair_idx = 0
    for rv in opts.rows:
        for cv in opts.columns:
            pair_idx += 1
            r_disp = data.display_name(rv)
            c_disp = data.display_name(cv)
            tag = f"{pair_idx}_{clean_id(r_disp)}_{clean_id(c_disp)}"

            pair_facs = list(dict.fromkeys([rv, cv, *layer_vars]))
            n_tot_rows = df.height
            keep_mask = [
                all(factor_labels_all[col][i] is not None for col in pair_facs)
                and (cnt_all is None or bool(np.isfinite(cnt_all[i])))
                for i in range(n_tot_rows)
            ]
            kept_idx = [i for i, ok in enumerate(keep_mask) if ok]
            if not kept_idx:
                raise ValueError(f"No complete cases for {r_disp} × {c_disp}.")

            sub_labels = {
                col: [factor_labels_all[col][i] for i in kept_idx] for col in pair_facs
            }
            sub_cnt = (
                np.array([cnt_all[i] for i in kept_idx], dtype=np.float64)
                if cnt_all is not None
                else None
            )
            st_info = _build_strata(
                sub_labels,
                sub_cnt,
                rv,
                cv,
                layer_vars,
                opts.row_order == "descending",
                opts.column_order == "descending",
                numeric_cols=factor_is_numeric,
                level_orders=factor_level_orders,
            )
            if len(st_info["row_lvls"]) < 2 or len(st_info["col_lvls"]) < 2:
                raise ValueError(
                    f"Both '{r_disp}' and '{c_disp}' must have at least 2 levels."
                )

            _emit_main_table(
                report, f"main_{tag}", st_info, r_disp, c_disp, layer_disps, counts_fp, opts
            )

            # 2. Chi-Squared Tests
            if (
                opts.chi_squared
                or opts.chi_squared_continuity_correction
                or opts.mc_nemar_chi_squared
                or opts.mc_nemar_chi_squared_continuity_correction
                or opts.likelihood_ratio
            ):
                cs_cols = _add_layer_cols(
                    [
                        jasp.TableColumn(key="test", label="", type="string"),
                        jasp.TableColumn(key="value", label="Value", type="number"),
                        jasp.TableColumn(key="df", label="df", type="int"),
                        jasp.TableColumn(key="p", label="p", type="pvalue"),
                    ]
                )
                if opts.vovk_sellke:
                    cs_cols.append(
                        jasp.TableColumn(key="vovk_sellke", label="VS-MPR*", type="number")
                    )
                cs_rows: list[dict[str, Any]] = []
                cs_fns: list[str] = []
                if opts.vovk_sellke:
                    cs_fns.append(
                        "* Vovk-Sellke Maximum p-Ratio: 1/(-e p log(p)) for p <= 0.37."
                    )
                has_non2x2 = False
                has_mc_zero_denom = False
                for st in st_info["strata"]:
                    mat = st["mat"]
                    res = _ct_chisq_step(mat.tolist())
                    if mat.shape != (2, 2):
                        has_non2x2 = True
                    elif (opts.mc_nemar_chi_squared or opts.mc_nemar_chi_squared_continuity_correction) and math.isnan(res["mc_stat"]):
                        has_mc_zero_denom = True
                    if opts.chi_squared:
                        rr = _fill_layer(
                            {
                                "test": "Χ²",
                                "value": res["chi_stat"],
                                "df": res["chi_df"],
                                "p": res["chi_p"],
                            },
                            st,
                        )
                        if opts.vovk_sellke:
                            rr["vovk_sellke"] = (
                                vovk_sellke_mpr(res["chi_p"])
                                if res["chi_p"] is not None
                                else None
                            )
                        cs_rows.append(rr)
                    if opts.chi_squared_continuity_correction:
                        rr = _fill_layer(
                            {
                                "test": "Χ² continuity correction",
                                "value": res["chi_cc_stat"],
                                "df": res["chi_cc_df"],
                                "p": res["chi_cc_p"],
                            },
                            st,
                        )
                        if opts.vovk_sellke:
                            rr["vovk_sellke"] = (
                                vovk_sellke_mpr(res["chi_cc_p"])
                                if res["chi_cc_p"] is not None
                                else None
                            )
                        cs_rows.append(rr)
                    if opts.mc_nemar_chi_squared:
                        rr = _fill_layer(
                            {
                                "test": "McNemar's Χ²",
                                "value": res["mc_stat"],
                                "df": res["mc_df"],
                                "p": res["mc_p"],
                            },
                            st,
                        )
                        if opts.vovk_sellke:
                            rr["vovk_sellke"] = (
                                vovk_sellke_mpr(res["mc_p"])
                                if res["mc_p"] is not None
                                else None
                            )
                        cs_rows.append(rr)
                    if opts.mc_nemar_chi_squared_continuity_correction:
                        rr = _fill_layer(
                            {
                                "test": "McNemar's Χ² continuity correction",
                                "value": res["mc_cc_stat"],
                                "df": res["mc_cc_df"],
                                "p": res["mc_cc_p"],
                            },
                            st,
                        )
                        if opts.vovk_sellke:
                            rr["vovk_sellke"] = (
                                vovk_sellke_mpr(res["mc_cc_p"])
                                if res["mc_cc_p"] is not None
                                else None
                            )
                        cs_rows.append(rr)
                    if opts.likelihood_ratio:
                        rr = _fill_layer(
                            {
                                "test": "Likelihood ratio",
                                "value": res["lr_stat"],
                                "df": res["lr_df"],
                                "p": res["lr_p"],
                            },
                            st,
                        )
                        if opts.vovk_sellke:
                            rr["vovk_sellke"] = (
                                vovk_sellke_mpr(res["lr_p"])
                                if res["lr_p"] is not None
                                else None
                            )
                        cs_rows.append(rr)
                    rn = _fill_layer(
                        {
                            "test": "N",
                            "value": float(res["n"]) if counts_fp else int(round(res["n"])),
                            "df": None,
                            "p": None,
                        },
                        st,
                    )
                    if opts.vovk_sellke:
                        rn["vovk_sellke"] = None
                    cs_rows.append(rn)

                if opts.chi_squared_continuity_correction and has_non2x2:
                    cs_fns.append("Continuity correction is available only for 2x2 tables.")
                if (opts.mc_nemar_chi_squared or opts.mc_nemar_chi_squared_continuity_correction) and has_non2x2:
                    cs_fns.append("McNemar's test is available only for 2x2 tables.")
                if has_mc_zero_denom:
                    cs_fns.append("McNemar's Χ² could not be calculated.")
                report.table(
                    f"chisq_{tag}",
                    f"Chi-Squared Tests ({r_disp} × {c_disp})",
                    columns=cs_cols,
                    rows=cs_rows,
                    footnotes=make_footnotes(cs_fns),
                )

            # 3. Odds Ratio / Log Odds Ratio (2x2)
            if opts.odds_ratio:
                or_ci = opts.odds_ratio_ci_level
                as_log = opts.odds_ratio_as_log_odds
                or_title = "Log Odds Ratio" if as_log else "Odds Ratio"
                ov = f"{100.0 * or_ci:g}% Confidence Intervals"
                or_cols = _add_layer_cols(
                    [
                        jasp.TableColumn(key="test", label="", type="string"),
                        jasp.TableColumn(key="value", label="Estimate", type="number"),
                        jasp.TableColumn(
                            key="low", label="Lower", type="number", overtitle=ov
                        ),
                        jasp.TableColumn(
                            key="up", label="Upper", type="number", overtitle=ov
                        ),
                        jasp.TableColumn(key="p", label="p", type="pvalue"),
                    ]
                )
                or_rows: list[dict[str, Any]] = []
                alt_scipy = to_scipy_alternative(opts.odds_ratio_alternative)
                z_crit = float(stats.norm.ppf(1.0 - (1.0 - or_ci) / 2.0))
                non2x2 = False
                any_2x2 = False
                for st in st_info["strata"]:
                    m = st["mat"]
                    if m.shape != (2, 2):
                        non2x2 = True
                        or_rows.append(
                            _fill_layer(
                                {
                                    "test": or_title,
                                    "value": float("nan"),
                                    "low": float("nan"),
                                    "up": float("nan"),
                                    "p": None,
                                },
                                st,
                            )
                        )
                        or_rows.append(
                            _fill_layer(
                                {
                                    "test": "Fisher's exact test",
                                    "value": float("nan"),
                                    "low": float("nan"),
                                    "up": float("nan"),
                                    "p": float("nan"),
                                },
                                st,
                            )
                        )
                        continue
                    any_2x2 = True
                    m_adj = m + 0.5 if np.any(m == 0.0) else m
                    a, b, c, d = (
                        float(m_adj[0, 0]),
                        float(m_adj[0, 1]),
                        float(m_adj[1, 0]),
                        float(m_adj[1, 1]),
                    )
                    lor = math.log((a * d) / (b * c))
                    se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
                    lo_w, hi_w = lor - z_crit * se, lor + z_crit * se
                    if not as_log:
                        lor, lo_w, hi_w = math.exp(lor), math.exp(lo_w), math.exp(hi_w)
                    or_rows.append(
                        _fill_layer(
                            {"test": or_title, "value": lor, "low": lo_w, "up": hi_w, "p": None},
                            st,
                        )
                    )

                    m_int = np.rint(m).astype(np.int64)
                    try:
                        fe = stats.fisher_exact(m_int, alternative=alt_scipy)
                        cond_or = scipy_contingency.odds_ratio(m_int, kind="conditional")
                        ci_f = cond_or.confidence_interval(
                            confidence_level=or_ci, alternative=alt_scipy
                        )
                        est_f = float(cond_or.statistic)
                        lo_f = float(ci_f.low)
                        hi_f = float(ci_f.high)
                        p_f = float(fe.pvalue)
                        if as_log:
                            est_f = math.log(est_f) if est_f > 0.0 else float("-inf")
                            lo_f = math.log(lo_f) if lo_f > 0.0 else float("-inf")
                            hi_f = math.log(hi_f) if hi_f > 0.0 else float("-inf")
                    except Exception:
                        est_f, lo_f, hi_f, p_f = (
                            float("nan"),
                            float("nan"),
                            float("nan"),
                            float("nan"),
                        )
                    or_rows.append(
                        _fill_layer(
                            {
                                "test": "Fisher's exact test",
                                "value": est_f,
                                "low": lo_f,
                                "up": hi_f,
                                "p": p_f,
                            },
                            st,
                        )
                    )

                if non2x2 and not any_2x2:
                    report.callout(
                        f"or_warn_{tag}",
                        "Odds ratio is restricted to 2 × 2 tables.",
                        level="warning",
                        title=or_title,
                    )
                elif any_2x2:
                    rl1 = st_info["row_lvls"][0]
                    rl2 = st_info["row_lvls"][1]
                    cl1 = st_info["col_lvls"][0]
                    or_fns = [
                        (
                            f"Log odds ratio > 0 indicates '{cl1}' is more likely in '{rl1}'."
                            if as_log
                            else f"Odds ratio > 1 indicates '{cl1}' is more likely in '{rl1}'."
                        )
                    ]
                    if opts.odds_ratio_alternative != "twoSided":
                        eq_txt = (
                            "is less than"
                            if opts.odds_ratio_alternative == "less"
                            else "is greater than"
                        )
                        or_fns.append(
                            f"For all tests, the alternative hypothesis specifies that group '{rl1}' {eq_txt} '{rl2}'."
                        )
                    if non2x2:
                        or_fns.append("Odds ratio is restricted to 2 × 2 tables.")
                    report.table(
                        f"odds_{tag}",
                        f"{or_title} ({r_disp} × {c_disp})",
                        columns=or_cols,
                        rows=or_rows,
                        footnotes=make_footnotes(or_fns),
                    )

            # 4. Nominal measures
            if (
                opts.contingency_coefficient
                or opts.phi_and_cramers_v
                or opts.lambda_stat
                or opts.uncertainty_coefficient
            ):
                nom_cols = _add_layer_cols(
                    [
                        jasp.TableColumn(key="measure", label="", type="string"),
                        jasp.TableColumn(key="value", label="Value", type="number"),
                    ]
                )
                nom_rows: list[dict[str, Any]] = []
                for st in st_info["strata"]:
                    m = st["mat"]
                    res = _ct_chisq_step(m.tolist())
                    if opts.contingency_coefficient:
                        nom_rows.append(
                            _fill_layer(
                                {
                                    "measure": "Contingency coefficient",
                                    "value": res["cont_coef"],
                                },
                                st,
                            )
                        )
                    if opts.phi_and_cramers_v:
                        nom_rows.append(
                            _fill_layer(
                                {"measure": "Phi-coefficient", "value": res["phi_coef"]},
                                st,
                            )
                        )
                        nom_rows.append(
                            _fill_layer(
                                {"measure": "Cramer's V", "value": res["cramer_v"]},
                                st,
                            )
                        )
                    if opts.lambda_stat:
                        n = float(np.sum(m))
                        cs = np.sum(m, axis=0)
                        rs = np.sum(m, axis=1)
                        rmax = np.max(m, axis=1)
                        cmax = np.max(m, axis=0)
                        dr = n - float(np.max(cs))
                        dc = n - float(np.max(rs))
                        lr = (float(np.sum(rmax)) - float(np.max(cs))) / dr if dr > 0.0 else float("nan")
                        lc = (float(np.sum(cmax)) - float(np.max(rs))) / dc if dc > 0.0 else float("nan")
                        ls = 0.5 * (lr + lc)
                        nom_rows.append(_fill_layer({"measure": "Lambda (rows)", "value": lr}, st))
                        nom_rows.append(_fill_layer({"measure": "Lambda (columns)", "value": lc}, st))
                        nom_rows.append(_fill_layer({"measure": "Lambda (symmetric)", "value": ls}, st))
                    if opts.uncertainty_coefficient:
                        n = float(np.sum(m))
                        if n > 0.0:
                            p_rc = m / n
                            p_r = np.sum(m, axis=1) / n
                            p_c = np.sum(m, axis=0) / n

                            def _ent(p: np.ndarray) -> float:
                                pos = p[p > 0.0]
                                return float(-np.sum(pos * np.log(pos)))

                            hr, hc, hrc = _ent(p_r), _ent(p_c), _ent(p_rc.ravel())
                            mi = hr + hc - hrc
                            ur = mi / hr if hr > 0.0 else float("nan")
                            uc = mi / hc if hc > 0.0 else float("nan")
                            us = 2.0 * mi / (hr + hc) if (hr + hc) > 0.0 else float("nan")
                        else:
                            ur = uc = us = float("nan")
                        nom_rows.append(
                            _fill_layer({"measure": "Uncertainty coefficient (rows)", "value": ur}, st)
                        )
                        nom_rows.append(
                            _fill_layer({"measure": "Uncertainty coefficient (columns)", "value": uc}, st)
                        )
                        nom_rows.append(
                            _fill_layer({"measure": "Uncertainty coefficient (symmetric)", "value": us}, st)
                        )
                report.table(
                    f"nominal_{tag}",
                    f"Nominal ({r_disp} × {c_disp})",
                    columns=nom_cols,
                    rows=nom_rows,
                )

            # 5. Ordinal Gamma
            if opts.gamma:
                g_cols = _add_layer_cols(
                    [
                        jasp.TableColumn(key="gamma", label="Gamma", type="number"),
                        jasp.TableColumn(key="se", label="Standard Error", type="number"),
                        jasp.TableColumn(
                            key="low",
                            label="Lower",
                            type="number",
                            overtitle="95% Confidence Intervals",
                        ),
                        jasp.TableColumn(
                            key="up",
                            label="Upper",
                            type="number",
                            overtitle="95% Confidence Intervals",
                        ),
                    ]
                )
                g_rows = []
                for st in st_info["strata"]:
                    gk = _gk_gamma(st["mat"], 0.95)
                    g_rows.append(
                        _fill_layer(
                            {
                                "gamma": gk["gamma"],
                                "se": gk["sigma"],
                                "low": gk["ci"][0],
                                "up": gk["ci"][1],
                            },
                            st,
                        )
                    )
                report.table(
                    f"gamma_{tag}",
                    f"Ordinal Gamma ({r_disp} × {c_disp})",
                    columns=g_cols,
                    rows=g_rows,
                )

            # 6. Kendall's Tau-b & Tau-c
            if opts.kendalls_tau_b or opts.kendalls_tau_c:
                kt_cols = _add_layer_cols(
                    [
                        jasp.TableColumn(key="measure", label="", type="string"),
                        jasp.TableColumn(key="value", label="Value", type="number"),
                        jasp.TableColumn(key="z", label="Z", type="number"),
                        jasp.TableColumn(key="p", label="p", type="pvalue"),
                    ]
                )
                if opts.vovk_sellke:
                    kt_cols.append(
                        jasp.TableColumn(key="vovk_sellke", label="VS-MPR*", type="number")
                    )
                kt_rows: list[dict[str, Any]] = []
                for st in st_info["strata"]:
                    m = st["mat"]
                    if opts.kendalls_tau_b:
                        tb, zv, pv = _kendall_from_matrix(m)
                        rr = _fill_layer(
                            {"measure": "Kendall's Tau-b", "value": tb, "z": zv, "p": pv},
                            st,
                        )
                        if opts.vovk_sellke:
                            rr["vovk_sellke"] = vovk_sellke_mpr(pv)
                        kt_rows.append(rr)
                    if opts.kendalls_tau_c:
                        gk = _gk_gamma(m)
                        n = float(np.sum(m))
                        mk = min(m.shape[0], m.shape[1])
                        tc = (
                            2.0 * mk * (gk["C"] - gk["D"]) / (n * n * (mk - 1))
                            if n > 0.0 and mk > 1
                            else float("nan")
                        )
                        rr = _fill_layer(
                            {"measure": "Kendall's Tau-c", "value": tc, "z": None, "p": None},
                            st,
                        )
                        if opts.vovk_sellke:
                            rr["vovk_sellke"] = None
                        kt_rows.append(rr)
                report.table(
                    f"kendall_{tag}",
                    f"Kendall's Tau ({r_disp} × {c_disp})",
                    columns=kt_cols,
                    rows=kt_rows,
                )

            # 7. Somers' d
            if opts.somers_d:
                sd_cols = _add_layer_cols(
                    [
                        jasp.TableColumn(key="direction", label="", type="string"),
                        jasp.TableColumn(key="value", label="Value", type="number"),
                    ]
                )
                sd_rows: list[dict[str, Any]] = []
                for st in st_info["strata"]:
                    m = st["mat"]
                    gk = _gk_gamma(m)
                    n = float(np.sum(m))
                    rs = np.sum(m, axis=1)
                    cs = np.sum(m, axis=0)
                    dr = n * n - float(np.sum(rs * rs))
                    dc = n * n - float(np.sum(cs * cs))
                    d_col_dep = 2.0 * (gk["C"] - gk["D"]) / dr if dr > 0.0 else float("nan")
                    d_row_dep = 2.0 * (gk["C"] - gk["D"]) / dc if dc > 0.0 else float("nan")
                    d_sym = 4.0 * (gk["C"] - gk["D"]) / (dr + dc) if (dr + dc) > 0.0 else float("nan")
                    sd_rows.append(_fill_layer({"direction": "Symmetric", "value": d_sym}, st))
                    sd_rows.append(
                        _fill_layer({"direction": f"{r_disp} dependent", "value": d_row_dep}, st)
                    )
                    sd_rows.append(
                        _fill_layer({"direction": f"{c_disp} dependent", "value": d_col_dep}, st)
                    )
                report.table(
                    f"somersd_{tag}",
                    f"Somers' d ({r_disp} × {c_disp})",
                    columns=sd_cols,
                    rows=sd_rows,
                )

            # 8. Nominal by interval Eta
            if opts.by_interval_eta:
                eta_cols = _add_layer_cols(
                    [
                        jasp.TableColumn(key="direction", label="", type="string"),
                        jasp.TableColumn(key="value", label="Eta", type="number"),
                    ]
                )
                eta_rows: list[dict[str, Any]] = []
                for st in st_info["strata"]:
                    m = st["mat"]
                    nr, nc = m.shape
                    n_tot = float(np.sum(m))

                    def _eta(weights_mat: np.ndarray, dep_axis: int) -> float:
                        if n_tot < 2.0:
                            return float("nan")
                        idx_vals = np.arange(1, weights_mat.shape[dep_axis] + 1, dtype=np.float64)
                        if dep_axis == 1:
                            weights_mat = weights_mat.T
                        grp_counts = np.sum(weights_mat, axis=0)
                        grand_mean = float(np.sum(idx_vals[:, None] * weights_mat)) / n_tot
                        ss_tot = float(np.sum(((idx_vals[:, None] - grand_mean) ** 2) * weights_mat))
                        if ss_tot <= 0.0:
                            return float("nan")
                        ss_bet = 0.0
                        for g in range(weights_mat.shape[1]):
                            if grp_counts[g] > 0.0:
                                g_mean = float(np.sum(idx_vals * weights_mat[:, g])) / grp_counts[g]
                                ss_bet += grp_counts[g] * (g_mean - grand_mean) ** 2
                        return math.sqrt(max(0.0, min(1.0, ss_bet / ss_tot)))

                    eta_rows.append(
                        _fill_layer({"direction": f"{r_disp} dependent", "value": _eta(m, 0)}, st)
                    )
                    eta_rows.append(
                        _fill_layer({"direction": f"{c_disp} dependent", "value": _eta(m, 1)}, st)
                    )
                report.table(
                    f"eta_{tag}",
                    f"Directional Measures ({r_disp} × {c_disp})",
                    columns=eta_cols,
                    rows=eta_rows,
                )

            # 9. Cochran's and Mantel-Haenszel (when layers exist and 2x2)
            if opts.cochran_and_mantel and layer_vars:
                layer_only = [
                    st for st in st_info["strata"] if "Total" not in st["layer_vals"]
                ]
                if len(layer_only) >= 2 and all(st["mat"].shape == (2, 2) for st in layer_only):
                    theta0 = float(opts.test_odds_ratio_equals)
                    is_unit_or = math.isclose(theta0, 1.0, rel_tol=1e-12, abs_tol=1e-12)
                    num_sum = 0.0
                    den_sum = 0.0
                    for st in layer_only:
                        m = st["mat"]
                        a, b, c, d = float(m[0, 0]), float(m[0, 1]), float(m[1, 0]), float(m[1, 1])
                        r1, r2 = a + b, c + d
                        c1, c2 = a + c, b + d
                        nk = r1 + r2
                        if nk <= 1.0 or r1 <= 0.0 or r2 <= 0.0 or c1 <= 0.0 or c2 <= 0.0:
                            continue
                        if is_unit_or:
                            exp_a = (r1 * c1) / nk
                            var_a = (r1 * r2 * c1 * c2) / (nk * nk * (nk - 1.0))
                        else:
                            # Exact Fisher's noncentral hypergeometric moments under H0: OR = theta0
                            exp_a = float("nan")
                            var_a = float("nan")
                            if (
                                r1 == round(r1)
                                and r2 == round(r2)
                                and c1 == round(c1)
                                and c2 == round(c2)
                            ):
                                try:
                                    m_val, v_val = stats.nchypergeom_fisher.stats(
                                        int(round(nk)),
                                        int(round(c1)),
                                        int(round(r1)),
                                        theta0,
                                        moments="mv",
                                    )
                                    exp_a = float(m_val)
                                    var_a = float(v_val)
                                except Exception:
                                    exp_a = float("nan")
                                    var_a = float("nan")
                            if not (math.isfinite(exp_a) and math.isfinite(var_a) and var_a > 0.0):
                                # Asymptotic Cornfield quadratic root & variance fallback
                                qa = theta0 - 1.0
                                qb = -(r1 + c1) * theta0 - (nk - r1 - c1)
                                qc = theta0 * r1 * c1
                                disc = max(0.0, qb * qb - 4.0 * qa * qc)
                                exp_a = (-qb - math.sqrt(disc)) / (2.0 * qa)
                                lo_a = max(0.0, r1 + c1 - nk)
                                hi_a = min(r1, c1)
                                exp_a = min(max(exp_a, lo_a + 1e-12), hi_a - 1e-12)
                                inv_v = (
                                    1.0 / exp_a
                                    + 1.0 / (r1 - exp_a)
                                    + 1.0 / (c1 - exp_a)
                                    + 1.0 / (nk - r1 - c1 + exp_a)
                                )
                                var_a = 1.0 / inv_v if inv_v > 0.0 else 0.0
                        if math.isfinite(exp_a) and math.isfinite(var_a) and var_a > 0.0:
                            num_sum += a - exp_a
                            den_sum += var_a
                    if den_sum > 0.0:
                        y_corr = max(0.0, abs(num_sum) - 0.5)
                        mh_stat = (y_corr * y_corr) / den_sum
                        mh_p = float(stats.chi2.sf(mh_stat, df=1))
                        mh_cols = [
                            jasp.TableColumn(key="test", label="", type="string"),
                            jasp.TableColumn(key="value", label="Value", type="number"),
                            jasp.TableColumn(key="df", label="df", type="int"),
                            jasp.TableColumn(key="p", label="p", type="pvalue"),
                        ]
                        mh_rows = [
                            {
                                "test": "Mantel-Haenszel",
                                "value": mh_stat,
                                "df": 1,
                                "p": mh_p,
                            }
                        ]
                        mh_fns = (
                            []
                            if is_unit_or
                            else [f"Null hypothesis common odds ratio = {theta0:g}."]
                        )
                        report.table(
                            f"mantel_{tag}",
                            f"Mantel-Haenszel ({r_disp} × {c_disp})",
                            columns=mh_cols,
                            rows=mh_rows,
                            footnotes=make_footnotes(mh_fns),
                        )

    return report


@jasp.analysis("ContingencyTablesBayesian")
def contingency_tables_bayesian(
    data: jasp.Dataset, opts: ContingencyTablesBayesianOptions
) -> jasp.Report:
    """Bayesian Contingency Tables powered by `jaspbayes_rs.contingency_table_bf`."""
    report = jasp.Report()
    if not opts.rows or not opts.columns:
        report.callout(
            "hint",
            "Assign both Rows and Columns to compute Bayesian Contingency Tables.",
            level="info",
            title="Bayesian Contingency Tables",
        )
        return report

    layer_vars = [
        v
        for item in opts.layers
        for v in (item.get("variables") or [])
        if isinstance(v, str) and v
    ]
    cnt_var = opts.counts
    req = list(dict.fromkeys([*opts.rows, *opts.columns, *layer_vars, *([cnt_var] if cnt_var else [])]))
    df = data.select(req).to_polars()

    cnt_all: np.ndarray | None = None
    counts_fp = False
    if cnt_var:
        cnt_all = series_to_numeric(df.get_column(cnt_var))
        if np.any(np.isnan(cnt_all)):
            raise ValueError("Missing values are not allowed in the counts variable.")
        if np.any(np.isinf(cnt_all)) or np.any(cnt_all < 0.0):
            raise ValueError("Counts must be finite and non-negative.")
        counts_fp = bool(np.any(cnt_all != np.round(cnt_all)))

    all_factor_cols = list(dict.fromkeys([*opts.rows, *opts.columns, *layer_vars]))
    factor_level_orders = {
        col: series_factor_levels(df.get_column(col)) for col in all_factor_cols
    }
    factor_labels_all = {
        col: series_to_factor_labels(df.get_column(col)) for col in all_factor_cols
    }
    factor_is_numeric = {
        col: is_numeric_dtype(df.get_column(col).dtype) for col in all_factor_cols
    }
    layer_disps = [data.display_name(lv) for lv in layer_vars]
    layer_keys = [f"lay_{i}" for i in range(1, len(layer_disps) + 1)]

    def _add_layer_cols(cols: list[jasp.TableColumn]) -> list[jasp.TableColumn]:
        return [
            *[jasp.TableColumn(key=lk, label=ld, type="string") for lk, ld in zip(layer_keys, layer_disps)],
            *cols,
        ]

    def _fill_layer(row: dict[str, Any], st: dict[str, Any]) -> dict[str, Any]:
        for lk, lv in zip(layer_keys, st["layer_vals"]):
            row[lk] = lv
        return row

    bf_type = opts.bayes_factor_type
    bf_sym = bf_col_label(bf_type, opts.alternative)
    hyp_jg = to_jg_hypothesis(opts.alternative)
    samp_lbl = {
        "poisson": "Poisson",
        "jointMultinomial": "Joint multinomial",
        "independentMultinomialRowsFixed": "Independent multinomial",
        "independentMultinomialColumnsFixed": "Independent multinomial",
        "hypergeometric": "Hypergeometric",
    }[opts.sampling_model]
    seed_val = int(opts.seed) if opts.set_seed else 42

    pair_idx = 0
    for rv in opts.rows:
        for cv in opts.columns:
            pair_idx += 1
            r_disp = data.display_name(rv)
            c_disp = data.display_name(cv)
            tag = f"{pair_idx}_{clean_id(r_disp)}_{clean_id(c_disp)}"

            pair_facs = list(dict.fromkeys([rv, cv, *layer_vars]))
            n_tot_rows = df.height
            keep_mask = [
                all(factor_labels_all[col][i] is not None for col in pair_facs)
                and (cnt_all is None or bool(np.isfinite(cnt_all[i])))
                for i in range(n_tot_rows)
            ]
            kept_idx = [i for i, ok in enumerate(keep_mask) if ok]
            if not kept_idx:
                raise ValueError(f"No complete cases for {r_disp} × {c_disp}.")

            sub_labels = {
                col: [factor_labels_all[col][i] for i in kept_idx] for col in pair_facs
            }
            sub_cnt = (
                np.array([cnt_all[i] for i in kept_idx], dtype=np.float64)
                if cnt_all is not None
                else None
            )
            st_info = _build_strata(
                sub_labels,
                sub_cnt,
                rv,
                cv,
                layer_vars,
                opts.row_order == "descending",
                opts.column_order == "descending",
                numeric_cols=factor_is_numeric,
                level_orders=factor_level_orders,
            )
            if len(st_info["row_lvls"]) < 2 or len(st_info["col_lvls"]) < 2:
                raise ValueError(
                    f"Both '{r_disp}' and '{c_disp}' must have at least 2 levels."
                )

            # 1. Main table
            _emit_main_table(
                report, f"main_{tag}", st_info, r_disp, c_disp, layer_disps, counts_fp, opts
            )

            # 2. BF fit per stratum via jaspbayes_rs
            fits: list[dict[str, Any]] = []
            has_non2x2_bf = False
            for st in st_info["strata"]:
                mat = np.rint(st["mat"]).astype(np.int64)
                if mat.shape != (2, 2):
                    has_non2x2_bf = True
                if opts.sampling_model == "hypergeometric" and mat.shape != (2, 2):
                    fits.append(
                        {
                            "total_count": int(np.sum(mat)),
                            "bf10": float("nan"),
                            "log_bf10": float("nan"),
                            "log_or_draws": [],
                            "cramers_v_draws": [],
                        }
                    )
                    continue
                flat = [int(x) for x in mat.ravel(order="C").tolist()]
                ct_fit_fn = _ct_bayes_fit_step if opts.set_seed else _ct_bayes_fit_impl
                fits.append(
                    ct_fit_fn(
                        flat,
                        int(mat.shape[0]),
                        int(mat.shape[1]),
                        opts.sampling_model,
                        opts.prior_concentration,
                        opts.alternative,
                        seed_val,
                    )
                )

            bf_cols = _add_layer_cols(
                [
                    jasp.TableColumn(key="test", label="", type="string"),
                    jasp.TableColumn(key="value", label="Value", type="number"),
                ]
            )
            bf_rows: list[dict[str, Any]] = []
            for st, ft in zip(st_info["strata"], fits):
                bf_val = (
                    float("nan")
                    if math.isnan(ft["log_bf10"])
                    else recode_bf(ft["bf10"], bf_type, log_bf10=ft["log_bf10"])
                )
                bf_rows.append(
                    _fill_layer(
                        {
                            "test": f"{bf_sym} {samp_lbl}",
                            "value": bf_val,
                        },
                        st,
                    )
                )
                bf_rows.append(
                    _fill_layer({"test": "N", "value": int(ft["total_count"])}, st)
                )
            bf_fns: list[str] = []
            if has_non2x2_bf:
                if opts.sampling_model == "hypergeometric":
                    bf_fns.append("Hypergeometric contingency tables test restricted to 2 × 2 tables.")
                else:
                    bf_fns.append("Proportion test restricted to 2 × 2 tables.")
            elif opts.sampling_model != "hypergeometric":
                if opts.sampling_model == "independentMultinomialColumnsFixed":
                    gp1, gp2 = st_info["col_lvls"][0], st_info["col_lvls"][1]
                else:
                    gp1, gp2 = st_info["row_lvls"][0], st_info["row_lvls"][1]
                eq_txt = {
                    "greater": "is greater than",
                    "less": "is less than",
                    "twoSided": "is not equal to",
                }[opts.alternative]
                bf_fns.append(
                    f"For all tests, the alternative hypothesis specifies that group {gp1} {eq_txt} {gp2}."
                )
            report.table(
                f"bf_{tag}",
                f"Bayesian Contingency Tables Tests ({r_disp} × {c_disp})",
                columns=bf_cols,
                rows=bf_rows,
                footnotes=make_footnotes(bf_fns),
            )

            # 3. Log Odds Ratio table + plot (2x2 non-hypergeometric)
            if opts.odds_ratio or opts.posterior_odds_ratio_plot:
                or_ci = opts.odds_ratio_ci_level
                ov = f"{100.0 * or_ci:g}% Credible Interval"
                or_cols = _add_layer_cols(
                    [
                        jasp.TableColumn(key="value", label="Log Odds Ratio", type="number"),
                        jasp.TableColumn(key="low", label="Lower", type="number", overtitle=ov),
                        jasp.TableColumn(key="up", label="Upper", type="number", overtitle=ov),
                    ]
                )
                or_rows: list[dict[str, Any]] = []
                or_fns: list[str] = []
                has_non2x2_or = False
                for si, (st, ft) in enumerate(zip(st_info["strata"], fits), start=1):
                    if st["mat"].shape != (2, 2):
                        has_non2x2_or = True
                        continue
                    if opts.sampling_model == "hypergeometric":
                        if opts.odds_ratio:
                            or_rows.append(
                                _fill_layer(
                                    {"value": float("nan"), "low": None, "up": None}, st
                                )
                            )
                            if "Odds ratio for this model not yet implemented." not in or_fns:
                                or_fns.append("Odds ratio for this model not yet implemented.")
                        if opts.posterior_odds_ratio_plot:
                            report.callout(
                                f"log_or_warn_{tag}_{si}",
                                "Odds ratio plot for hypergeometric model is not yet implemented.",
                                level="warning",
                                title=f"Log Odds Ratio — {r_disp} × {c_disp}",
                            )
                        continue
                    lor_draws = ft["log_or_draws"]
                    if not lor_draws:
                        continue
                    med_lor, lo_lor, hi_lor, m_lor, s_lor = _summarize_lor_ci(
                        lor_draws, or_ci, opts.alternative
                    )
                    if opts.odds_ratio:
                        or_rows.append(
                            _fill_layer(
                                {"value": med_lor, "low": lo_lor, "up": hi_lor}, st
                            )
                        )
                    if opts.posterior_odds_ratio_plot and not math.isnan(ft["log_bf10"]):
                        arr = np.asarray(lor_draws, dtype=np.float64)
                        if opts.alternative == "twoSided":
                            q0, q1 = float(np.quantile(arr, 0.002)), float(np.quantile(arr, 0.998))
                        elif opts.alternative == "greater":
                            q0, q1 = 0.0, max(2.0, hi_lor * 1.2, float(np.quantile(arr, 0.998)))
                        else:
                            q0, q1 = min(-2.0, lo_lor * 1.2, float(np.quantile(arr, 0.002))), 0.0
                        xx = np.linspace(q0, q1, 300)
                        if opts.alternative == "twoSided":
                            dens = stats.norm.pdf(xx, loc=m_lor, scale=s_lor)
                        elif opts.alternative == "greater":
                            log_tail = float(special.log_ndtr(m_lor / s_lor))
                            log_d = stats.norm.logpdf(xx, loc=m_lor, scale=s_lor) - log_tail
                            dens = np.where(
                                xx >= 0.0,
                                np.exp(np.minimum(log_d, 700.0)),
                                0.0,
                            )
                        else:
                            log_tail = float(special.log_ndtr(-m_lor / s_lor))
                            log_d = stats.norm.logpdf(xx, loc=m_lor, scale=s_lor) - log_tail
                            dens = np.where(
                                xx <= 0.0,
                                np.exp(np.minimum(log_d, 700.0)),
                                0.0,
                            )
                        spec_or = plot_prior_posterior_at(
                            x=xx,
                            prior_density=None,
                            posterior_density=dens,
                            bf10=ft["bf10"],
                            log_bf10=ft["log_bf10"],
                            null_x=0.0,
                            median=med_lor,
                            ci_lower=lo_lor,
                            ci_upper=hi_lor,
                            ci_level=or_ci,
                            parameter_label="Log Odds Ratio",
                            hypothesis=hyp_jg,
                            bf_type=bf_type,
                            show_pizza=opts.posterior_odds_ratio_plot_additional_info,
                            show_savage_dickey=False,
                            show_cri=True,
                            median_prefix="median Log OR",
                            width=opts.plot_width,
                            height=opts.plot_height,
                        )
                        report.plot(
                            f"plots/log_or_{tag}_{si}",
                            f"Log Odds Ratio — {r_disp} × {c_disp}",
                            spec_or,
                            width=opts.plot_width,
                            height=opts.plot_height,
                        )
                if has_non2x2_or and not or_rows:
                    report.callout(
                        f"log_or_warn_{tag}",
                        "Odds ratio restricted to 2 × 2 tables.",
                        level="warning",
                        title=f"Log Odds Ratio ({r_disp} × {c_disp})",
                    )
                elif opts.odds_ratio and or_rows:
                    report.table(
                        f"log_odds_{tag}",
                        f"Log Odds Ratio ({r_disp} × {c_disp})",
                        columns=or_cols,
                        rows=or_rows,
                        footnotes=make_footnotes(or_fns),
                    )

            # 4. Cramer's V table + plot
            if opts.cramers_v or opts.cramers_v_plot:
                cv_ci = opts.cramers_v_ci_level
                ov = f"{100.0 * cv_ci:g}% Credible Interval"
                cv_cols = _add_layer_cols(
                    [
                        jasp.TableColumn(key="value", label="Cramer's V", type="number"),
                        jasp.TableColumn(key="low", label="Lower", type="number", overtitle=ov),
                        jasp.TableColumn(key="up", label="Upper", type="number", overtitle=ov),
                    ]
                )
                cv_rows: list[dict[str, Any]] = []
                cv_fns: list[str] = []
                lo_p = 0.5 * (1.0 - cv_ci)
                for si, (st, ft) in enumerate(zip(st_info["strata"], fits), start=1):
                    if opts.sampling_model == "hypergeometric":
                        if opts.cramers_v:
                            cv_rows.append(
                                _fill_layer({"value": float("nan"), "low": None, "up": None}, st)
                            )
                            if "Cramer's V for this model not yet implemented." not in cv_fns:
                                cv_fns.append("Cramer's V for this model not yet implemented.")
                        if opts.cramers_v_plot:
                            report.callout(
                                f"cramers_v_warn_{tag}_{si}",
                                "Cramer's V plot for hypergeometric model is not yet implemented.",
                                level="warning",
                                title=f"Cramer's V — {r_disp} × {c_disp}",
                            )
                        continue
                    cv_draws = ft["cramers_v_draws"]
                    if not cv_draws:
                        continue
                    arr = np.asarray(cv_draws, dtype=np.float64)
                    arr = arr[np.isfinite(arr)]
                    if len(arr) == 0:
                        continue
                    med_v = float(np.median(arr))
                    lo_v = float(np.quantile(arr, lo_p))
                    hi_v = float(np.quantile(arr, 1.0 - lo_p))
                    if opts.cramers_v:
                        cv_rows.append(
                            _fill_layer({"value": med_v, "low": lo_v, "up": hi_v}, st)
                        )
                    if opts.cramers_v_plot:
                        xx = np.linspace(0.0, 1.0, 200)
                        kde_y = stats.gaussian_kde(arr)(xx)
                        spec_cv = plot_single_density(
                            x=xx,
                            density=kde_y,
                            x_label="Cramer's V",
                            curve_label="Posterior",
                            median=med_v,
                            ci_lower=lo_v,
                            ci_upper=hi_v,
                            ci_level=cv_ci,
                            width=opts.plot_width,
                            height=opts.plot_height,
                        )
                        report.plot(
                            f"plots/cramers_v_{tag}_{si}",
                            f"Cramer's V — {r_disp} × {c_disp}",
                            spec_cv,
                            width=opts.plot_width,
                            height=opts.plot_height,
                        )
                if opts.cramers_v and cv_rows:
                    report.table(
                        f"cramers_v_{tag}",
                        f"Cramer's V ({r_disp} × {c_disp})",
                        columns=cv_cols,
                        rows=cv_rows,
                        footnotes=make_footnotes(cv_fns),
                    )

    return report
