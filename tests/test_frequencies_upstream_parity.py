"""Permanent upstream parity and bug-regression tests for `jasp_frequencies`.

Covers the upstream `jaspFrequencies` (`master`) snapshots and R edge cases fixed
across all 11 analyses without requiring R at pytest runtime.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import jasp.testing as jt

from jasp_frequencies import (
    ab_test_bayesian,
    binomial_test,
    binomial_test_bayesian,
    contingency_tables,
    contingency_tables_bayesian,
    informed_binomial_test_bayesian,
    informed_multinomial_test_bayesian,
    multinomial_test,
    multinomial_test_bayesian,
    regression_log_linear,
    regression_log_linear_bayesian,
)
from jasp_frequencies.contingency import _summarize_lor_ci
from jasp_frequencies.informed import _compute_steps

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _num_or_nan(val: object) -> float:
    if val in (None, "", "NaN"):
        return float("nan")
    if val == "Inf":
        return float("inf")
    if val == "-Inf":
        return float("-inf")
    try:
        return float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------------------
# 1. BinomialTest & BinomialTestBayesian
# ---------------------------------------------------------------------------


def test_binomial_aggregated_counts_and_numeric_level_order(tmp_path: Path) -> None:
    """Classical & Bayesian BinomialTest accept optional `counts` and sort numeric levels."""
    df = pl.DataFrame({"grp": [10, 2, 1], "cnt": [3.0, 5.0, 2.0]})
    ds = jt.make_dataset(df, tmp_path / "binom_cnt.arrow")

    r_cl = jt.run(
        binomial_test,
        ds,
        {"variables": ["grp"], "counts": "cnt", "testValue": 0.5, "confidenceInterval": True},
    )
    rows_cl = r_cl.table("binomial").rows
    assert rows_cl is not None
    # Numeric ordering: 1, 2, 10 (not lexical 1, 10, 2)
    assert [r["level"] for r in rows_cl] == ["1", "2", "10"]
    assert [r["counts"] for r in rows_cl] == [2, 5, 3]
    assert all(r["total"] == 10 for r in rows_cl)

    r_by = jt.run(
        binomial_test_bayesian,
        ds,
        {"variables": ["grp"], "counts": "cnt", "testValue": 0.5},
    )
    rows_by = r_by.table("binomial").rows
    assert rows_by is not None
    assert [r["level"] for r in rows_by] == ["1", "2", "10"]
    assert [r["counts"] for r in rows_by] == [2, 5, 3]

    # Validation errors on invalid counts
    bad_neg = jt.make_dataset(pl.DataFrame({"g": ["a", "b"], "c": [-1.0, 2.0]}), tmp_path / "bn.arrow")
    with pytest.raises(ValueError, match="negative"):
        jt.run(binomial_test, bad_neg, {"variables": ["g"], "counts": "c"})

    bad_miss = jt.make_dataset(pl.DataFrame({"g": ["a", "b"], "c": [1.0, None]}), tmp_path / "bm.arrow")
    with pytest.raises(ValueError, match="missing"):
        jt.run(binomial_test, bad_miss, {"variables": ["g"], "counts": "c"})

    bad_inf = jt.make_dataset(
        pl.DataFrame({"g": ["a", "b"], "c": [1.0, float("inf")]}), tmp_path / "bi.arrow"
    )
    with pytest.raises(ValueError, match="finite"):
        jt.run(binomial_test_bayesian, bad_inf, {"variables": ["g"], "counts": "c"})


def test_binomial_bayesian_opposing_onesided_and_large_n(tmp_path: Path) -> None:
    """Log-space one-sided tails, truncated CIs, and large-N plots match jaspbayes_rs / R."""
    # n=100, k=100, testValue=0.5, alternative="less" (extreme opposing one-sided)
    df100 = pl.DataFrame({"grp": [1] * 100})
    ds100 = jt.make_dataset(df100, tmp_path / "b100.arrow")
    r_opp = jt.run(
        binomial_test_bayesian,
        ds100,
        {
            "variables": ["grp"],
            "testValue": 0.5,
            "alternative": "less",
            "priorPosteriorPlot": True,
            "bfSequentialPlot": True,
        },
    )
    row = r_opp.table("binomial").rows[0]
    assert math.isfinite(_num_or_nan(row["bf"])) and _num_or_nan(row["bf"]) > 0.0
    # Prior/posterior and sequential plots should both render cleanly
    assert "plots/prior_post_1_grp_1" in r_opp.node_ids
    assert "plots/sequential_1_grp_1" in r_opp.node_ids

    # Direct check against exact Rust/R log-space truncated quantile
    import jaspbayes_rs as jb

    jb_res = jb.binomial_bf(100, 100, 0.5, 1.0, 1.0, "less", 0.95)
    assert math.isclose(jb_res["ci_lower"], 0.48206768980499737, rel_tol=1e-6)
    assert math.isclose(jb_res["ci_upper"], 0.4998746800246293, rel_tol=1e-6)
    assert math.isclose(jb_res["post_median"], 0.49658032607912006, rel_tol=1e-6)

    # Large n=1000 & n=1500 two-sided BF: log_bf10 = n*log(2) - log(n+1)
    r1000 = jb.binomial_bf(1000, 1000, 0.5, 1.0, 1.0, "twoSided", 0.95)
    assert math.isfinite(r1000["log_bf10"])
    assert math.isclose(r1000["log_bf10"], 1000.0 * math.log(2.0) - math.log(1001.0), rel_tol=1e-12)
    r1500 = jb.binomial_bf(1500, 1500, 0.5, 1.0, 1.0, "twoSided", 0.95)
    assert math.isfinite(r1500["log_bf10"])
    assert math.isclose(r1500["log_bf10"], 1500.0 * math.log(2.0) - math.log(1501.0), rel_tol=1e-12)

    # Sequential plot with extreme k=1500 where bf10 overflows float64 must raise explicit error
    ds1500 = jt.make_dataset(pl.DataFrame({"grp": [1] * 1500}), tmp_path / "b1500.arrow")
    with pytest.raises(ValueError, match="infinite"):
        jt.run(
            binomial_test_bayesian,
            ds1500,
            {"variables": ["grp"], "testValue": 0.5, "bfSequentialPlot": True},
        )


# ---------------------------------------------------------------------------
# 2. ABTestBayesian
# ---------------------------------------------------------------------------


def test_abtest_full_ab_data_with_zero_n2_and_snaps(tmp_path: Path) -> None:
    """ABTestBayesian matches upstream `ab_data.csv` (including row 1 with n2 == 0)."""
    ab_df = pl.DataFrame(
        {
            "y1": [1, 1, 1, 1, 1, 1, 2, 2],
            "n1": [1, 1, 2, 2, 3, 3, 4, 4],
            "y2": [0, 1, 1, 2, 2, 3, 3, 3],
            "n2": [0, 1, 1, 2, 2, 3, 3, 4],
        }
    )
    ds = jt.make_dataset(ab_df, tmp_path / "ab_data_full.arrow")

    # 3-hypothesis snapshot (`_snaps/abtestbayesian/ab-test-bayesian.table.json`)
    r_3h = jt.run(
        ab_test_bayesian,
        ds,
        {"y1": "y1", "n1": "n1", "y2": "y2", "n2": "n2", "descriptivesTable": True},
    )
    mc = {r["models"]: r for r in r_3h.table("ab_test").rows}
    assert math.isclose(mc["Log odds ratio = 0"]["post_prob"], 0.5177528727010239, abs_tol=0.01)
    assert math.isclose(mc["Log odds ratio > 0"]["post_prob"], 0.31894089338200704, abs_tol=0.01)
    assert math.isclose(mc["Log odds ratio < 0"]["post_prob"], 0.16330623391696902, abs_tol=0.01)
    assert math.isclose(mc["Log odds ratio > 0"]["bf"], 1.232019792447117, abs_tol=0.05)
    assert math.isclose(mc["Log odds ratio < 0"]["bf"], 0.6308269544310964, abs_tol=0.05)

    # Descriptives table handles n2=0 safely
    desc = r_3h.table("descriptives").rows
    assert desc is not None and len(desc) == 2

    # 2-hypothesis snapshot (`_snaps/abtestbayesian/main-table-results-only-2-hypotheses.table.json`)
    r_2h = jt.run(
        ab_test_bayesian,
        ds,
        {
            "y1": "y1",
            "n1": "n1",
            "y2": "y2",
            "n2": "n2",
            "priorModelProbabilityEqual": 0.5,
            "priorModelProbabilityGreater": 0.5,
            "priorModelProbabilityLess": 0.0,
            "priorModelProbabilityTwoSided": 0.0,
        },
    )
    mc2 = {r["models"]: r for r in r_2h.table("ab_test").rows}
    assert math.isclose(mc2["Log odds ratio > 0"]["post_prob"], 0.5519752990614698, abs_tol=0.01)
    assert math.isclose(mc2["Log odds ratio = 0"]["post_prob"], 0.44802470093853025, abs_tol=0.01)
    assert math.isclose(mc2["Log odds ratio = 0"]["bf"], 0.8116752718832022, abs_tol=0.05)


def test_abtest_opposing_tail_hessian_rr_and_prior_only(tmp_path: Path) -> None:
    """ABTestBayesian handles opposing tails in log space, exact 2x2 RR Hessian, and prior-only plot."""
    import jaspbayes_rs as jb

    # Extreme opposing hypothesis H-: (y1=10,n1=1000) vs (y2=990,n2=1000)
    res_opp = jb.ab_test_bf(
        10,
        1000,
        990,
        1000,
        mu_psi=0.0,
        sigma_psi=1.0,
        mu_beta=0.0,
        sigma_beta=1.0,
        prior_probs=[0.25, 0.25, 0.25, 0.25],
    )
    assert math.isfinite(res_opp["log_bf_minus_0"])
    assert math.isclose(res_opp["log_bf_minus_0"], -6.420720579128501, abs_tol=0.1)

    # Rare-event Relative Risk posterior density / plot using exact analytic 2x2 Hessian
    rr_df = pl.DataFrame({"y1": [50], "n1": [10000], "y2": [500], "n2": [10000]})
    ds_rr = jt.make_dataset(rr_df, tmp_path / "ab_rr.arrow")
    r_rr = jt.run(
        ab_test_bayesian,
        ds_rr,
        {
            "y1": "y1",
            "n1": "n1",
            "y2": "y2",
            "n2": "n2",
            "priorPosteriorPlot": True,
            "priorPosteriorPlotType": "relativeRisk",
        },
    )
    assert "plots/prior_posterior" in r_rr.node_ids

    # Prior plot works even with no data variables assigned
    empty_ds = jt.make_dataset(pl.DataFrame({"x": [1, 2]}), tmp_path / "ab_empty.arrow")
    r_prior = jt.run(
        ab_test_bayesian,
        empty_ds,
        {"priorPlot": True, "priorPlotType": "logOddsRatio"},
    )
    assert "plots/prior" in r_prior.node_ids


# ---------------------------------------------------------------------------
# 3. ContingencyTables & ContingencyTablesBayesian
# ---------------------------------------------------------------------------


def test_contingency_mcnemar_numeric_levels_and_validation(tmp_path: Path) -> None:
    """Classical ContingencyTables matches upstream McNemar snapshot, numeric levels, and checks."""
    # Exact 2x2 table from test-contingencytables.R (`matrix(c(2,7,219,183),2,2)` by column)
    # Row 0: [2, 219], Row 1: [7, 183]
    df_mc = pl.DataFrame(
        {
            "r": ["a", "a", "b", "b"],
            "c": ["x", "y", "x", "y"],
            "w": [2.0, 219.0, 7.0, 183.0],
        }
    )
    ds_mc = jt.make_dataset(df_mc, tmp_path / "mcnemar.arrow")
    r_mc = jt.run(
        contingency_tables,
        ds_mc,
        {
            "rows": ["r"],
            "columns": ["c"],
            "counts": "w",
            "chiSquared": False,
            "mcNemarChiSquared": True,
            "mcNemarChiSquaredContinuityCorrection": True,
        },
    )
    rows_mc = r_mc.table("chisq_1_r_c").rows
    assert rows_mc is not None and len(rows_mc) == 3
    assert rows_mc[0]["test"] == "McNemar's Χ²"
    assert math.isclose(rows_mc[0]["value"], 198.86725663716814, rel_tol=1e-9)
    assert rows_mc[0]["df"] == 1
    assert math.isclose(rows_mc[0]["p"], 3.689990776236664e-45, rel_tol=1e-6)
    assert rows_mc[1]["test"] == "McNemar's Χ² continuity correction"
    assert math.isclose(rows_mc[1]["value"], 196.99557522123894, rel_tol=1e-9)
    assert rows_mc[1]["df"] == 1
    assert math.isclose(rows_mc[1]["p"], 9.451242318409255e-45, rel_tol=1e-6)
    assert rows_mc[2]["value"] == 411

    # Non-2x2 McNemar outputs NaN + restriction footnote
    df_3x2 = pl.DataFrame(
        {"r": ["1", "1", "2", "2", "3", "3"], "c": ["a", "b", "a", "b", "a", "b"]}
    )
    ds_3x2 = jt.make_dataset(df_3x2, tmp_path / "mc3x2.arrow")
    r_3x2 = jt.run(
        contingency_tables,
        ds_3x2,
        {"rows": ["r"], "columns": ["c"], "mcNemarChiSquared": True},
    )
    cs_tbl = r_3x2.table("chisq_1_r_c")
    assert math.isnan(_num_or_nan(cs_tbl.rows[1]["value"]))
    assert any("2x2" in fn.text.lower() for fn in cs_tbl.footnotes)

    # Numeric levels [1, 2, 10] sort numerically for ordinal Kendall's tau-b
    df_ord = pl.DataFrame(
        {
            "r": [1, 1, 2, 2, 10, 10, 10],
            "c": [1, 2, 2, 10, 2, 10, 10],
        }
    )
    ds_ord = jt.make_dataset(df_ord, tmp_path / "ord_num.arrow")
    r_ord = jt.run(
        contingency_tables,
        ds_ord,
        {"rows": ["r"], "columns": ["c"], "kendallsTauB": True},
    )
    main_cols = [c.label for c in r_ord.table("main_1_r_c").columns]
    # Header has numeric order "1", "2", "10" (not "1", "10", "2")
    assert [c for c in main_cols if c in {"1", "2", "10"}] == ["1", "2", "10"]
    assert r_ord.table("kendall_1_r_c").rows[0]["value"] > 0.5

    # Missing counts raise ValueError; fractional counts preserve float N
    bad_cnt = jt.make_dataset(
        pl.DataFrame({"r": ["a", "a", "b", "b"], "c": ["x", "y", "x", "y"], "w": [1.0, None, 2.0, 3.0]}),
        tmp_path / "bad_cnt.arrow",
    )
    with pytest.raises(ValueError, match="Missing"):
        jt.run(contingency_tables, bad_cnt, {"rows": ["r"], "columns": ["c"], "counts": "w"})

    fp_ds = jt.make_dataset(
        pl.DataFrame({"r": ["a", "a", "b", "b"], "c": ["x", "y", "x", "y"], "w": [1.5, 2.0, 2.0, 3.0]}),
        tmp_path / "fp_cnt.arrow",
    )
    r_fp = jt.run(
        contingency_tables,
        fp_ds,
        {"rows": ["r"], "columns": ["c"], "counts": "w", "oddsRatio": True, "oddsRatioAlternative": "greater"},
    )
    assert math.isclose(r_fp.table("chisq_1_r_c").rows[-1]["value"], 8.5)
    assert any("greater than" in fn.text for fn in r_fp.table("odds_1_r_c").footnotes)


def test_contingency_bayesian_yates_cramersv_hypergeom_and_extreme_lor(tmp_path: Path) -> None:
    """Bayesian ContingencyTables matches 2x2 Yates Cramer's V, safe hypergeometric, and log-space LOR."""
    ds_dbg = jt.make_dataset(FIXTURES_DIR / "debug.csv", tmp_path / "debug.arrow")

    # Matches `_snaps/contingencytablesbayesian/cramer-s-v.table.json` (`facExperim x contBinom`)
    r_cv = jt.run(
        contingency_tables_bayesian,
        ds_dbg,
        {
            "rows": ["facExperim"],
            "columns": ["contBinom"],
            "cramersV": True,
            "cramersVCiLevel": 0.90,
            "setSeed": True,
            "seed": 1,
        },
    )
    cv_row = r_cv.table("cramers_v_1_facExperim_contBinom").rows[0]
    assert math.isclose(cv_row["value"], 0.06988377827775694, abs_tol=0.015)
    assert cv_row["low"] >= 0.0 and cv_row["low"] < 0.05
    assert math.isclose(cv_row["up"], 0.21665703942216422, abs_tol=0.02)

    # Non-2x2 hypergeometric does NOT crash — emits NaN + footnote
    r_hg_2x5 = jt.run(
        contingency_tables_bayesian,
        ds_dbg,
        {
            "rows": ["facGender"],
            "columns": ["facFive"],
            "samplingModel": "hypergeometric",
            "oddsRatio": True,
            "cramersV": True,
        },
    )
    bf_tbl = r_hg_2x5.table("bf_1_facGender_facFive")
    assert math.isnan(_num_or_nan(bf_tbl.rows[0]["value"]))
    assert any("2 × 2" in fn.text for fn in bf_tbl.footnotes)
    assert "log_odds_1_facGender_facFive" not in r_hg_2x5.node_ids

    # 2x2 hypergeometric placeholder tables for oddsRatio / cramersV
    r_hg_2x2 = jt.run(
        contingency_tables_bayesian,
        ds_dbg,
        {
            "rows": ["facGender"],
            "columns": ["facExperim"],
            "samplingModel": "hypergeometric",
            "oddsRatio": True,
            "cramersV": True,
        },
    )
    assert math.isnan(_num_or_nan(r_hg_2x2.table("log_odds_1_facGender_facExperim").rows[0]["value"]))
    assert math.isnan(_num_or_nan(r_hg_2x2.table("cramers_v_1_facGender_facExperim").rows[0]["value"]))

    # Extreme opposing log-odds normal truncation must not underflow to NaN or +/-inf
    med, lo, hi, _, _ = _summarize_lor_ci([10.0, 10.5, 11.0, 9.5, 10.2], 0.95, "less")
    assert all(math.isfinite(x) for x in (med, lo, hi))
    assert lo < med < hi <= 0.0

    med_g, lo_g, hi_g, _, _ = _summarize_lor_ci([-10.0, -10.5, -11.0, -9.5, -10.2], 0.95, "greater")
    assert all(math.isfinite(x) for x in (med_g, lo_g, hi_g))
    assert 0.0 <= lo_g < med_g < hi_g


# ---------------------------------------------------------------------------
# 4. MultinomialTest, InformedBinomial, InformedMultinomial
# ---------------------------------------------------------------------------


def test_multinomial_memory_of_life_stresses_and_inf_validation(tmp_path: Path) -> None:
    """MultinomialTest matches Memory of Life Stresses with numeric levels and reordered hypotheses."""
    # Exact counts from Memory of Life Stresses across Months 1..18
    months = list(range(1, 19))
    obs_counts = [15, 11, 14, 17, 5, 11, 10, 4, 8, 10, 7, 9, 11, 3, 6, 1, 1, 4]
    hb_vals = [17, 5, 7, 15, 4, 10, 9, 2, 10, 15, 6, 5, 2, 15, 4, 2, 7, 12]
    df_mls = pl.DataFrame({"Month": months, "Stress": obs_counts})
    ds_mls = jt.make_dataset(df_mls, tmp_path / "mls.arrow")

    # Scramble custom hypothesis level list order ("10", "2", ..., "1") to ensure canonical sort matches
    perm = list(reversed(range(18)))
    r_mls = jt.run(
        multinomial_test,
        ds_mls,
        {
            "factor": "Month",
            "count": "Stress",
            "descriptivesTable": True,
            "descriptivesTableCi": True,
            "testValues": "custom",
            "testValuesCustom": [
                {"name": "H0 (a)", "levels": [str(months[i]) for i in perm], "values": [1.0] * 18},
                {
                    "name": "H0 (b)",
                    "levels": [str(months[i]) for i in perm],
                    "values": [float(hb_vals[i]) for i in perm],
                },
            ],
        },
    )
    cs = r_mls.table("multinomial").rows
    assert math.isclose(cs[0]["chisquare"], 45.36734693877551, rel_tol=1e-9)
    assert cs[0]["df"] == 17
    assert math.isclose(cs[0]["p"], 0.00021465184864373962, rel_tol=1e-6)
    assert math.isclose(cs[1]["chisquare"], 84.67259570494865, rel_tol=1e-9)
    assert math.isclose(cs[1]["p"], 5.6092457303628367e-11, rel_tol=1e-6)

    desc = r_mls.table("descriptives").rows
    assert [r["factor"] for r in desc[:3]] == ["1", "2", "3"]
    assert desc[9]["factor"] == "10" and desc[9]["observed"] == 10
    assert math.isclose(desc[0]["lower_ci"], 8.56208708277594, rel_tol=1e-6)
    assert math.isclose(desc[0]["upper_ci"], 23.918705746765784, rel_tol=1e-6)

    # Inf counts must raise ValueError
    ds_inf = jt.make_dataset(
        pl.DataFrame({"f": ["a", "b"], "c": [1.0, float("inf")]}), tmp_path / "m_inf.arrow"
    )
    with pytest.raises(ValueError, match="finite"):
        jt.run(multinomial_test_bayesian, ds_inf, {"factor": "f", "count": "c"})


def test_informed_validation_and_step_grid(tmp_path: Path) -> None:
    """Informed tests validate overlapping hypotheses, prior counts, zero trials, and sequential steps."""
    # Step helper matches upstream R round(seq(1, n_tot, length.out=n_steps))
    assert _compute_steps(100, 3) == [50, 100]
    assert _compute_steps(80, 4) == [27, 53, 80]
    assert _compute_steps(100, 1) == [100]
    assert _compute_steps(5, 0) == [1, 2, 3, 4, 5]

    ds_im = jt.make_dataset(
        pl.DataFrame({"f": ["1", "2", "3"], "c": [5.0, 10.0, 20.0]}), tmp_path / "im.arrow"
    )
    # Non-disjoint inequalities ('3' appears twice across '&') must raise ValueError
    with pytest.raises(ValueError):
        jt.run(
            informed_multinomial_test_bayesian,
            ds_im,
            {
                "factor": "f",
                "count": "c",
                "models": [{"modelName": "Model 1", "syntax": "1 < 3 & 2 < 3"}],
            },
        )

    # Non-positive or non-finite priorCounts must raise ValueError
    for bad_vals in ([0, 1, 1], [-1, 2, 3], [float("inf"), 1, 1], ["foo", 1, 1]):
        with pytest.raises(ValueError):
            jt.run(
                informed_multinomial_test_bayesian,
                ds_im,
                {
                    "factor": "f",
                    "count": "c",
                    "priorCounts": [{"levels": ["1", "2", "3"], "values": bad_vals}],
                },
            )

    # Zero-trial group in InformedBinomial raises ValueError
    ds_ib = jt.make_dataset(
        pl.DataFrame({"f": ["a", "b"], "s": [1.0, 0.0], "n": [1.0, 0.0]}), tmp_path / "ib.arrow"
    )
    with pytest.raises(ValueError):
        jt.run(
            informed_binomial_test_bayesian,
            ds_ib,
            {"factor": "f", "successes": "s", "sampleSize": "n"},
        )


# ---------------------------------------------------------------------------
# 5. RegressionLogLinear & RegressionLogLinearBayesian
# ---------------------------------------------------------------------------


def test_loglinear_death_penalty_and_general_submodel_snapshots(tmp_path: Path) -> None:
    """RegressionLogLinearBayesian matches Death Penalty and upstream general/submodel snapshots."""
    # 1. Death Penalty dataset (`test-library-Death Penalty.R`)
    dp_df = pl.DataFrame(
        {
            "RaceVictim": ["White", "White", "Black", "Black", "White", "White", "Black", "Black"],
            "RaceDefendant": ["White", "Black", "White", "Black", "White", "Black", "White", "Black"],
            "Death": ["Yes", "Yes", "Yes", "Yes", "No", "No", "No", "No"],
            "Count": [53, 11, 0, 4, 414, 37, 16, 139],
        }
    )
    ds_dp = jt.make_dataset(dp_df, tmp_path / "death_penalty.arrow")
    r_dp = jt.run(
        regression_log_linear_bayesian,
        ds_dp,
        {
            "count": "Count",
            "factors": ["RaceVictim", "RaceDefendant", "Death"],
            "bayesFactorType": "BF01",
            "modelCutOffBestDisplayed": 10,
            "modelCutOffPosteriorProbability": 0.0,
            "setSeed": True,
            "seed": 1,
        },
    )
    mc_dp = r_dp.table("model_comparison").rows
    assert len(mc_dp) >= 4
    # Upstream: top 3 probabilities ~ [0.5006, 0.3719, 0.1256]
    assert math.isclose(mc_dp[0]["p_m_data"], 0.500625, abs_tol=0.05)
    assert math.isclose(mc_dp[1]["p_m_data"], 0.371875, abs_tol=0.05)
    assert math.isclose(mc_dp[2]["p_m_data"], 0.125625, abs_tol=0.06)

    # 2. General summary & submodel 2 summary (`test-regressionloglinearbayesian.R`, `debug.csv`)
    ds_dbg = jt.make_dataset(FIXTURES_DIR / "debug.csv", tmp_path / "debug.arrow")
    r_gs = jt.run(
        regression_log_linear_bayesian,
        ds_dbg,
        {
            "factors": ["contBinom", "facFive"],
            "modelTerms": [
                {"components": ["contBinom"]},
                {"components": ["facFive"]},
                {"components": ["contBinom", "facFive"]},
            ],
            "samplingMethod": "manual",
            "samplingMethodManualSamples": 100,
            "regressionCoefficientsEstimates": True,
            "regressionCoefficientsCi": True,
            "regressionCoefficientsCiLevel": 0.90,
            "regressionCoefficientsSubmodel": True,
            "regressionCoefficientsSubmodelCi": True,
            "regressionCoefficientsSubmodelNo": 2,
            "setSeed": True,
            "seed": 0,
        },
    )
    ps_rows = r_gs.table("posterior_summary").rows
    # Upstream `contr.sum` parameterization: drops last level -> `contBinom = 0`, `facFive = 1..4`
    assert ps_rows[0]["name"] == "(Intercept)"
    assert ps_rows[1]["name"] == "contBinom = 0"
    assert [r["name"] for r in ps_rows[2:6]] == [
        "facFive = 1",
        "facFive = 2",
        "facFive = 3",
        "facFive = 4",
    ]
    assert math.isclose(ps_rows[0]["post_mean"], 2.289413555971283, abs_tol=0.05)
    assert ps_rows[1]["post_mean"] > 0.0  # upstream +0.03036

    ss_rows = r_gs.table("submodel_summary").rows
    assert [r["name"] for r in ss_rows[:2]] == ["(Intercept)", "contBinom = 0"]
    assert ss_rows[1]["post_mean"] > 0.0  # upstream +0.04576


def test_loglinear_validation_manual_1_and_submodel_single_draw(tmp_path: Path) -> None:
    """LogLinear enforces missing/Inf/negative/hierarchy validation, manual=1, and n_draws<2 error."""
    ds_dbg = jt.make_dataset(FIXTURES_DIR / "debug.csv", tmp_path / "debug.arrow")

    # samplingMethodManualSamples=1 is accepted
    r_m1 = jt.run(
        regression_log_linear_bayesian,
        ds_dbg,
        {
            "factors": ["contBinom", "facGender"],
            "count": "facFifty",
            "samplingMethod": "manual",
            "samplingMethodManualSamples": 1,
            "setSeed": True,
            "seed": 1,
        },
    )
    assert r_m1.table("model_comparison").rows is not None

    # Submodel visited only once (n_draws == 1) after burn-in must raise ValueError
    with pytest.raises(ValueError, match="visited too rarely"):
        jt.run(
            regression_log_linear_bayesian,
            ds_dbg,
            {
                "factors": ["facGender", "facExperim"],
                "count": "facFifty",
                "regressionCoefficientsSubmodel": True,
                "regressionCoefficientsSubmodelNo": 2,
                "setSeed": True,
                "seed": 12,
            },
        )

    # Validation errors on missing factors, missing counts, Inf counts, negatives, non-hierarchical interaction
    for fn in (regression_log_linear, regression_log_linear_bayesian):
        with pytest.raises(ValueError, match="Missing"):
            jt.run(
                fn,
                ds_dbg,
                {
                    "factors": ["debBinMiss20", "contBinom"],
                    "modelTerms": [{"components": ["debBinMiss20"]}],
                },
            )
        with pytest.raises(ValueError, match="Missing"):
            jt.run(
                fn,
                ds_dbg,
                {"factors": ["contBinom", "facGender"], "count": "debMiss30"},
            )
        with pytest.raises(ValueError, match="finite"):
            jt.run(
                fn,
                ds_dbg,
                {"factors": ["contBinom", "facGender"], "count": "debInf"},
            )
        with pytest.raises(ValueError, match="non-negative"):
            jt.run(
                fn,
                ds_dbg,
                {"factors": ["contBinom", "facGender"], "count": "contNormal"},
            )
        with pytest.raises(ValueError, match="lower-order"):
            jt.run(
                fn,
                ds_dbg,
                {
                    "factors": ["facGender", "facExperim"],
                    "count": "facFifty",
                    "modelTerms": [{"components": ["facGender", "facExperim"]}],
                },
            )
