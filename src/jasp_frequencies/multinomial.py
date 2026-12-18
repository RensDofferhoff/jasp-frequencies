"""Classical and Bayesian Multinomial Tests (`MultinomialTest`, `MultinomialTestBayesian`)."""

from __future__ import annotations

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
    import_jaspbayes,
    is_numeric_dtype,
    make_footnotes,
    normalize_ci_level,
    parse_table_widget,
    recode_bf,
    series_factor_levels,
    series_to_factor_labels,
    series_to_numeric,
    sorted_levels,
    vovk_sellke_mpr,
)
from .plots import plot_category_bars


class MultinomialTestOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    factor: str = ""
    count: str = ""
    expected_count: str = Field(default="", alias="expectedCount")
    test_values: Literal["equal", "custom"] = Field(default="equal", alias="testValues")
    test_values_custom: list[dict[str, Any]] = Field(
        default_factory=list, alias="testValuesCustom"
    )
    descriptives_table: bool = Field(default=False, alias="descriptivesTable")
    descriptives_table_ci: bool = Field(default=False, alias="descriptivesTableCi")
    descriptives_table_ci_level: float = Field(
        default=0.95, alias="descriptivesTableCiLevel", gt=0.0, lt=1.0
    )
    vovk_sellke: bool = Field(default=False, alias="vovkSellke")
    descriptives_type: Literal["counts", "proportions"] = Field(
        default="counts", alias="descriptivesType"
    )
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
        for k in ("factor", "count", "expectedCount", "expected_count"):
            if k in out:
                out[k] = coerce_single_str(out[k])
        for k in (
            "descriptivesTableCiLevel",
            "descriptives_table_ci_level",
            "descriptivesPlotCiLevel",
            "descriptives_plot_ci_level",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        if "testValuesCustom" in out:
            out["testValuesCustom"] = parse_table_widget(out["testValuesCustom"])
        elif "test_values_custom" in out:
            out["test_values_custom"] = parse_table_widget(out["test_values_custom"])
        return out


class MultinomialTestBayesianOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    factor: str = ""
    count: str = ""
    expected_count: str = Field(default="", alias="expectedCount")
    test_values: Literal["equal", "custom"] = Field(default="equal", alias="testValues")
    test_values_custom: list[dict[str, Any]] = Field(
        default_factory=list, alias="testValuesCustom"
    )
    bayes_factor_type: jg.BFType = Field(default="BF10", alias="bayesFactorType")
    descriptives_table: bool = Field(default=False, alias="descriptivesTable")
    descriptives_table_ci: bool = Field(default=False, alias="descriptivesTableCi")
    descriptives_table_ci_level: float = Field(
        default=0.95, alias="descriptivesTableCiLevel", gt=0.0, lt=1.0
    )
    descriptives_type: Literal["counts", "proportions"] = Field(
        default="counts", alias="descriptivesType"
    )
    descriptives_plot: bool = Field(default=False, alias="descriptivesPlot")
    descriptives_plot_ci_level: float = Field(
        default=0.95, alias="descriptivesPlotCiLevel", gt=0.0, lt=1.0
    )
    prior_counts: list[dict[str, Any]] = Field(default_factory=list, alias="priorCounts")
    plot_width: int = Field(default=480, alias="plotWidth", ge=50, le=4000)
    plot_height: int = Field(default=320, alias="plotHeight", ge=50, le=4000)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for k in ("factor", "count", "expectedCount", "expected_count"):
            if k in out:
                out[k] = coerce_single_str(out[k])
        for k in (
            "descriptivesTableCiLevel",
            "descriptives_table_ci_level",
            "descriptivesPlotCiLevel",
            "descriptives_plot_ci_level",
        ):
            if k in out:
                out[k] = normalize_ci_level(out[k])
        if "testValuesCustom" in out:
            out["testValuesCustom"] = parse_table_widget(out["testValuesCustom"])
        elif "test_values_custom" in out:
            out["test_values_custom"] = parse_table_widget(out["test_values_custom"])
        if "priorCounts" in out:
            out["priorCounts"] = parse_table_widget(out["priorCounts"])
        elif "prior_counts" in out:
            out["prior_counts"] = parse_table_widget(out["prior_counts"])
        return out


def _prepare_multinomial_counts(
    data: jasp.Dataset,
    opts: MultinomialTestOptions | MultinomialTestBayesianOptions,
) -> dict[str, Any]:
    fac_col = opts.factor
    cnt_col = opts.count
    exp_col = opts.expected_count

    if exp_col and not cnt_col:
        raise ValueError("Expected counts not supported without observed counts.")

    req = [c for c in dict.fromkeys([fac_col, cnt_col, exp_col]) if c]
    df = data.select(req).to_polars()

    fac_series = df.get_column(fac_col)
    fac_is_num = is_numeric_dtype(fac_series.dtype)
    fac_level_order = series_factor_levels(fac_series)
    fac_labels = series_to_factor_labels(fac_series)
    keep = [v is not None for v in fac_labels]

    cnt_arr: np.ndarray | None = None
    exp_arr: np.ndarray | None = None
    if cnt_col:
        cnt_arr = series_to_numeric(df.get_column(cnt_col))
        if np.any(np.isinf(cnt_arr)):
            raise ValueError("Counts must not contain infinite values.")
        finite_c = cnt_arr[np.isfinite(cnt_arr)]
        if np.any(finite_c < 0.0):
            raise ValueError("Counts must be finite and non-negative.")
        keep = [k and bool(np.isfinite(c)) for k, c in zip(keep, cnt_arr)]
        if exp_col:
            exp_arr = series_to_numeric(df.get_column(exp_col))
            if np.any(np.isinf(exp_arr)):
                raise ValueError("Expected counts must not contain infinite values.")
            finite_e = exp_arr[np.isfinite(exp_arr)]
            if np.any(finite_e < 0.0):
                raise ValueError("Expected counts must be finite and non-negative.")
            keep = [k and bool(np.isfinite(e)) for k, e in zip(keep, exp_arr)]

    kept_idx = [i for i, k in enumerate(keep) if k]
    if not kept_idx:
        raise ValueError("No valid observations found.")

    custom_parsed = opts.test_values_custom

    if cnt_col:
        assert cnt_arr is not None
        fact_chr = [str(fac_labels[i]) for i in kept_idx]
        if len(set(fact_chr)) != len(fact_chr):
            raise ValueError(
                "Invalid counts: each row of the data set must represent a unique level of the factor."
            )
        cnts = np.array([cnt_arr[i] for i in kept_idx], dtype=np.float64)
        if np.any(cnts < 0.0) or not np.all(np.isfinite(cnts)):
            raise ValueError("Counts must be finite and non-negative.")
        if np.any(cnts != np.round(cnts)):
            raise ValueError("Invalid counts: variable must contain only integer values.")
        if float(np.sum(cnts)) <= 0.0:
            raise ValueError("Invalid counts: less than 1 observation.")
        if float(np.max(cnts)) > 1e8:
            raise ValueError("Invalid counts: maximum value exceeded.")

        exp_vals: np.ndarray | None = None
        if exp_col:
            assert exp_arr is not None
            exp_vals = np.array([exp_arr[i] for i in kept_idx], dtype=np.float64)
            if np.any(exp_vals < 0.0) or not np.all(np.isfinite(exp_vals)) or float(np.sum(exp_vals)) <= 0.0:
                raise ValueError(
                    "Expected counts must be finite, non-negative, and sum to > 0."
                )

        # Always preserve canonical factor level ordering regardless of widget ordering
        lvls = sorted_levels(fact_chr, numeric=fac_is_num, level_order=fac_level_order)
        if lvls != fact_chr:
            pos = {lv: i for i, lv in enumerate(fact_chr)}
            perm = [pos[lv] for lv in lvls]
            cnts = cnts[perm]
            if exp_vals is not None:
                exp_vals = exp_vals[perm]

        counts_vec = [int(round(x)) for x in cnts.tolist()]
        exp_vec = exp_vals.tolist() if exp_vals is not None else None
    else:
        kept_labels = [str(fac_labels[i]) for i in kept_idx]
        lvls = sorted_levels(kept_labels, numeric=fac_is_num, level_order=fac_level_order)
        counts_map = {lv: 0 for lv in lvls}
        for item in kept_labels:
            counts_map[item] += 1
        counts_vec = [counts_map[lv] for lv in lvls]
        exp_vec = None

    nlev = len(lvls)
    if nlev < 1:
        raise ValueError("Factor must have at least 1 level.")

    hyps: dict[str, list[float]] = {}
    if not exp_col and opts.test_values == "equal":
        hyps["Multinomial"] = [1.0 / nlev] * nlev
    elif exp_col:
        assert exp_vec is not None
        hyps[data.display_name(exp_col)] = [float(v) for v in exp_vec]
    else:
        if not custom_parsed:
            raise ValueError("No expected proportions entered.")
        for idx, item in enumerate(custom_parsed):
            vals_raw = item.get("values") or []
            try:
                vals = [float(v) for v in vals_raw]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Expected proportions must match factor levels and be non-negative."
                ) from exc
            if len(vals) != nlev or any(not math.isfinite(v) or v < 0.0 for v in vals):
                raise ValueError(
                    "Expected proportions must match factor levels and be non-negative."
                )
            item_lvls = item.get("levels") or []
            if len(item_lvls) == nlev and item_lvls != lvls and set(item_lvls) == set(lvls):
                pos = {lv: i for i, lv in enumerate(item_lvls)}
                vals = [vals[pos[lv]] for lv in lvls]
            if sum(vals) <= 0.0:
                vals = [1.0] * nlev
            hname = f"H\u2080 ({chr(ord('a') + (idx % 26))})"
            hyps[hname] = vals

    return {
        "counts": counts_vec,
        "lvls": lvls,
        "nlev": nlev,
        "total": sum(counts_vec),
        "hyps": hyps,
        "fac_disp": data.display_name(fac_col),
    }


@jasp.step(cache="auto")
def _multinom_chisq_step(
    counts_vec: list[int], hyps: dict[str, list[float]]
) -> dict[str, dict[str, Any]]:
    obs = np.asarray(counts_vec, dtype=np.float64)
    n_tot = float(np.sum(obs))
    out: dict[str, dict[str, Any]] = {}
    for nm, h in hyps.items():
        h_arr = np.asarray(h, dtype=np.float64)
        exp_arr = h_arr * (n_tot / float(np.sum(h_arr)))
        df = max(len(counts_vec) - 1, 0)
        warn: str | None = None
        if np.any(exp_arr < 5.0):
            warn = "Chi-squared approximation may be incorrect."
        if df == 0:
            chisq, pval = float("nan"), float("nan")
        elif np.any((exp_arr == 0.0) & (obs > 0.0)):
            chisq, pval = float("inf"), 0.0
        else:
            res = stats.chisquare(f_obs=obs, f_exp=exp_arr)
            chisq, pval = float(res.statistic), float(res.pvalue)
        out[nm] = {
            "chisq": chisq,
            "df": int(df),
            "p": pval,
            "expected": exp_arr.tolist(),
            "warn": warn,
        }
    return out


@jasp.step(cache="auto")
def _multinom_ci_step(
    counts_vec: list[int], ci_level: float, scale: str
) -> dict[str, list[float]]:
    n_tot = int(sum(counts_vec))
    mult = float(n_tot) if scale == "counts" else 1.0
    lo_list: list[float] = []
    hi_list: list[float] = []
    for c in counts_vec:
        if n_tot <= 0:
            lo_list.append(float("nan"))
            hi_list.append(float("nan"))
        else:
            ci = stats.binomtest(int(c), n_tot).proportion_ci(
                confidence_level=float(ci_level), method="exact"
            )
            lo_list.append(float(ci.low) * mult)
            hi_list.append(float(ci.high) * mult)
    return {"lower": lo_list, "upper": hi_list}


@jasp.step(cache="auto")
def _multinom_bayes_step(
    counts_vec: list[int], hyps: dict[str, list[float]], alphas: list[float]
) -> dict[str, dict[str, Any]]:
    jb = import_jaspbayes()
    n_tot = float(sum(counts_vec))
    out: dict[str, dict[str, Any]] = {}
    for nm, h in hyps.items():
        res = jb.multinomial_bf(
            [int(c) for c in counts_vec],
            alphas=[float(a) for a in alphas],
            thetas=[float(t) for t in h],
            ci_level=0.95,
        )
        expected = [float(cat["expected_prop"]) * n_tot for cat in res["categories"]]
        out[nm] = {
            "bf10": float(res["bf10"]),
            "log_bf10": float(res["log_bf10"]),
            "expected": expected,
        }
    return out


def _build_multinom_desc_table(
    report: jasp.Report,
    prep: dict[str, Any],
    exp_list: dict[str, list[float]],
    opts: MultinomialTestOptions | MultinomialTestBayesianOptions,
    *,
    is_bayes: bool = False,
) -> None:
    if not opts.descriptives_table:
        return
    is_cnt = opts.descriptives_type == "counts"
    obs_type: Any = "int" if is_cnt else "number"
    obs_vals = (
        [int(c) for c in prep["counts"]]
        if is_cnt
        else [float(c) / float(prep["total"]) for c in prep["counts"]]
    )

    cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="factor", label=prep["fac_disp"], type="string"),
        jasp.TableColumn(key="observed", label="Observed", type=obs_type),
    ]
    hnms = list(exp_list.keys())
    exp_keys = [f"exp_{i}" for i in range(1, len(hnms) + 1)]
    if len(hnms) == 1:
        cols.append(
            jasp.TableColumn(key=exp_keys[0], label=f"Expected: {hnms[0]}", type="number")
        )
    else:
        for k, nm in zip(exp_keys, hnms):
            cols.append(
                jasp.TableColumn(key=k, label=nm, type="number", overtitle="Expected")
            )

    ci_res: dict[str, list[float]] | None = None
    fn_texts: list[str] = []
    if opts.descriptives_table_ci:
        ci_lvl = opts.descriptives_table_ci_level
        ci_res = _multinom_ci_step(prep["counts"], ci_lvl, opts.descriptives_type)
        ci_kind = "Credible" if is_bayes else "Confidence"
        ov = f"{100.0 * ci_lvl:g}% {ci_kind} Interval"
        cols.append(jasp.TableColumn(key="lower_ci", label="Lower", type="number", overtitle=ov))
        cols.append(jasp.TableColumn(key="upper_ci", label="Upper", type="number", overtitle=ov))
        fn_texts.append(
            "Credible intervals are based on independent binomial distributions with flat priors."
            if is_bayes
            else "Confidence intervals are based on independent binomial distributions."
        )

    rows: list[dict[str, Any]] = []
    for r in range(prep["nlev"]):
        row_obj: dict[str, Any] = {"factor": prep["lvls"][r], "observed": obs_vals[r]}
        for key, nm in zip(exp_keys, hnms):
            ev = exp_list[nm][r]
            row_obj[key] = float(ev) if is_cnt else float(ev) / float(prep["total"])
        if ci_res is not None:
            row_obj["lower_ci"] = ci_res["lower"][r]
            row_obj["upper_ci"] = ci_res["upper"][r]
        rows.append(row_obj)

    report.table(
        "descriptives",
        "Descriptives",
        columns=cols,
        rows=rows,
        footnotes=make_footnotes(fn_texts),
    )


def _build_multinom_desc_plot(
    report: jasp.Report,
    prep: dict[str, Any],
    opts: MultinomialTestOptions | MultinomialTestBayesianOptions,
) -> None:
    if not opts.descriptives_plot:
        return
    is_cnt = opts.descriptives_type == "counts"
    obs_vals = (
        [float(c) for c in prep["counts"]]
        if is_cnt
        else [float(c) / float(prep["total"]) for c in prep["counts"]]
    )
    y_lbl = "Observed Counts" if is_cnt else "Observed Proportions"
    ci_lvl = opts.descriptives_plot_ci_level
    ci_res = _multinom_ci_step(prep["counts"], ci_lvl, opts.descriptives_type)

    spec = plot_category_bars(
        categories=prep["lvls"],
        values=obs_vals,
        ci_lower=ci_res["lower"],
        ci_upper=ci_res["upper"],
        x_label=prep["fac_disp"],
        y_label=y_lbl,
        ci_level=ci_lvl,
        width=opts.plot_width,
        height=opts.plot_height,
    )
    report.plot(
        "plots/descriptives",
        "Descriptives Plot",
        spec,
        width=opts.plot_width,
        height=opts.plot_height,
    )


@jasp.analysis("MultinomialTest")
def multinomial_test(data: jasp.Dataset, opts: MultinomialTestOptions) -> jasp.Report:
    """Classical Multinomial Test."""
    report = jasp.Report()
    if not opts.factor:
        report.callout(
            "hint",
            "Select a Factor to run the Multinomial Test.",
            level="info",
            title="Multinomial Test",
        )
        return report

    prep = _prepare_multinomial_counts(data, opts)
    res = _multinom_chisq_step(prep["counts"], prep["hyps"])

    cols: list[jasp.TableColumn] = [
        jasp.TableColumn(key="case", label="", type="string"),
        jasp.TableColumn(key="chisquare", label="χ²", type="number"),
        jasp.TableColumn(key="df", label="df", type="int"),
        jasp.TableColumn(key="p", label="p", type="pvalue"),
    ]
    if opts.vovk_sellke:
        cols.append(jasp.TableColumn(key="vovk_sellke", label="VS-MPR*", type="number"))

    rows: list[dict[str, Any]] = []
    fn_texts: list[str] = []
    if opts.vovk_sellke:
        fn_texts.append(
            "* Vovk-Sellke Maximum p-Ratio: 1/(-e p log(p)) for p <= 0.37 (Sellke, Bayarri, & Berger, 2001)."
        )
    for nm, r in res.items():
        row_obj: dict[str, Any] = {
            "case": nm,
            "chisquare": r["chisq"],
            "df": r["df"],
            "p": r["p"],
        }
        if opts.vovk_sellke:
            row_obj["vovk_sellke"] = vovk_sellke_mpr(r["p"])
        rows.append(row_obj)
        if r.get("warn"):
            fn_texts.append(str(r["warn"]))

    report.table(
        "multinomial",
        "Multinomial Test",
        columns=cols,
        rows=rows,
        footnotes=make_footnotes(list(dict.fromkeys(fn_texts))),
    )

    exp_list = {nm: r["expected"] for nm, r in res.items()}
    _build_multinom_desc_table(report, prep, exp_list, opts, is_bayes=False)
    _build_multinom_desc_plot(report, prep, opts)
    return report


@jasp.analysis("MultinomialTestBayesian")
def multinomial_test_bayesian(
    data: jasp.Dataset, opts: MultinomialTestBayesianOptions
) -> jasp.Report:
    """Bayesian Multinomial Test powered by `jaspbayes_rs.multinomial_bf`."""
    report = jasp.Report()
    if not opts.factor:
        report.callout(
            "hint",
            "Select a Factor to run the Bayesian Multinomial Test.",
            level="info",
            title="Bayesian Multinomial Test",
        )
        return report

    prep = _prepare_multinomial_counts(data, opts)
    if prep["nlev"] < 2:
        raise ValueError("Bayesian Multinomial test requires at least 2 categories.")

    alphas = [1.0] * prep["nlev"]
    if opts.prior_counts:
        p0 = opts.prior_counts[0]
        raw_vals = p0.get("values") or []
        if len(raw_vals) == prep["nlev"]:
            try:
                vals = [float(v) for v in raw_vals]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Dirichlet prior counts must all be positive finite numbers."
                ) from exc
            p_lvls = p0.get("levels") or []
            if (
                len(p_lvls) == prep["nlev"]
                and p_lvls != prep["lvls"]
                and set(p_lvls) == set(prep["lvls"])
            ):
                pos = {lv: i for i, lv in enumerate(p_lvls)}
                vals = [vals[pos[lv]] for lv in prep["lvls"]]
            if not all(math.isfinite(v) and v > 0.0 for v in vals):
                raise ValueError(
                    "Dirichlet prior counts must all be positive finite numbers."
                )
            alphas = vals

    res = _multinom_bayes_step(prep["counts"], prep["hyps"], alphas)

    bf_lbl = bf_col_label(opts.bayes_factor_type, "twoSided")
    cols = [
        jasp.TableColumn(key="case", label="", type="string"),
        jasp.TableColumn(key="level", label="Levels", type="int"),
        jasp.TableColumn(key="bf", label=bf_lbl, type="number"),
    ]
    rows = [
        {
            "case": nm,
            "level": int(prep["nlev"]),
            "bf": recode_bf(
                r["bf10"], opts.bayes_factor_type, log_bf10=r["log_bf10"]
            ),
        }
        for nm, r in res.items()
    ]
    report.table("multinomial", "Bayesian Multinomial Test", columns=cols, rows=rows)

    exp_list = {nm: r["expected"] for nm, r in res.items()}
    _build_multinom_desc_table(report, prep, exp_list, opts, is_bayes=True)
    _build_multinom_desc_plot(report, prep, opts)
    return report
