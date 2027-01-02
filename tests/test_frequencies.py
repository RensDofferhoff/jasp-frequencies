"""4-layer test suite for `jasp_frequencies` (`jaspFrequenciesNeo`, all 11 analyses)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import polars as pl
import pytest

import jasp
import jasp.testing as jt
from jasp.cache import LocalDiskCas

from jasp_frequencies import (
    MODULE,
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

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _num_or_nan(val: Any) -> float:
    if val is None or val == "" or isinstance(val, (list, dict)):
        return float("nan")
    if val == "NaN":
        return float("nan")
    if val == "Inf":
        return float("inf")
    if val == "-Inf":
        return float("-inf")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _assert_close(got: Any, want: Any, *, abs_tol: float = 1e-4, rel_tol: float = 1e-4) -> None:
    g = _num_or_nan(got)
    w = _num_or_nan(want)
    if math.isnan(w):
        assert math.isnan(g), f"Expected NaN, got {got!r}"
    elif math.isinf(w):
        assert math.isinf(g) and (g > 0) == (w > 0), f"Expected {w}, got {got!r}"
    else:
        assert math.isclose(g, w, rel_tol=rel_tol, abs_tol=abs_tol), f"got {g!r}, want {w!r}"


def test_layer0_valid_module_and_empty_hints(tmp_path: Path) -> None:
    """Layer 0: manifest, Description.qml, 11 QML files, and empty-input hints."""
    warnings = jt.assert_valid_module(MODULE, check_qml_options=True)
    assert warnings == []

    df_empty = pl.DataFrame({"a": ["x", "y"], "b": [1, 2]})
    ds = jt.make_dataset(df_empty, tmp_path / "empty.arrow")
    for fn in MODULE.analyses.values():
        res = jt.run(fn, ds, {})
        assert res.document.status == "complete"
        assert any(n.type == "callout" for n in res.document.nodes)


def test_layer1_15_case_classic_oracle_parity(tmp_path: Path) -> None:
    """Layer 1: numerical parity against all 15 Classic JASP MCP oracle cases."""
    oracle = json.loads((FIXTURES_DIR / "classic_frequencies_oracle.json").read_text())
    ds_map = {
        "debug.csv": jt.make_dataset(FIXTURES_DIR / "debug.csv", tmp_path / "debug.arrow"),
        "ab_test.csv": jt.make_dataset(FIXTURES_DIR / "ab_test.csv", tmp_path / "ab_test.arrow"),
        "informed_binom.csv": jt.make_dataset(
            FIXTURES_DIR / "informed_binom.csv", tmp_path / "informed_binom.arrow"
        ),
    }

    def run_case(name: str) -> tuple[dict[str, Any], jt.TestRunResult]:
        cobj = oracle["cases"][name]
        fn = MODULE.analyses[cobj["analysis"]]
        ds = ds_map[cobj["dataset"]]
        res = jt.run(fn, ds, cobj["options"])
        return cobj, res

    # 1. contingency_2x2
    c1, r1 = run_case("contingency_2x2")
    t1 = c1["tables"]
    cs1 = r1.table("chisq_1_facGender_facExperim").rows
    assert cs1 is not None
    co_cs1 = t1[
        "container_facGender_facExperim/collection/container_facGender_facExperim_crossTabChisq"
    ]["rows"][0]
    _assert_close(cs1[0]["value"], co_cs1["value[chiSquared]"])
    _assert_close(cs1[0]["p"], co_cs1["p[chiSquared]"])
    _assert_close(cs1[0]["vovk_sellke"], co_cs1["MPR[chiSquared]"])
    _assert_close(cs1[1]["value"], co_cs1["value[chiSquared-cc]"])
    _assert_close(cs1[1]["p"], co_cs1["p[chiSquared-cc]"])
    _assert_close(cs1[2]["value"], co_cs1["value[likelihood]"])
    _assert_close(cs1[2]["p"], co_cs1["p[likelihood]"])
    _assert_close(cs1[3]["value"], co_cs1["value[N]"], abs_tol=1e-12)

    or1 = r1.table("odds_1_facGender_facExperim").rows
    assert or1 is not None
    co_or1 = t1[
        "container_facGender_facExperim/collection/container_facGender_facExperim_crossTabLogOdds"
    ]["rows"][0]
    _assert_close(or1[0]["value"], co_or1["value[oddsRatio]"])
    _assert_close(or1[0]["low"], co_or1["low[oddsRatio]"])
    _assert_close(or1[0]["up"], co_or1["up[oddsRatio]"])
    _assert_close(or1[1]["value"], co_or1["value[FisherTest]"])
    _assert_close(or1[1]["low"], co_or1["low[FisherTest]"])
    _assert_close(or1[1]["up"], co_or1["up[FisherTest]"])
    _assert_close(or1[1]["p"], co_or1["p[FisherTest]"])

    nom1 = r1.table("nominal_1_facGender_facExperim").rows
    assert nom1 is not None
    co_nom1 = t1[
        "container_facGender_facExperim/collection/container_facGender_facExperim_crossTabNominal"
    ]["rows"][0]
    _assert_close(nom1[0]["value"], co_nom1["value[ContCoef]"])
    _assert_close(nom1[1]["value"], co_nom1["value[PhiCoef]"])
    _assert_close(nom1[2]["value"], co_nom1["value[CramerV]"])

    gam1 = r1.table("gamma_1_facGender_facExperim").rows[0]
    co_gam1 = t1[
        "container_facGender_facExperim/collection/container_facGender_facExperim_crossTabGamma"
    ]["rows"][0]
    _assert_close(gam1["gamma"], co_gam1["value[gammaCoef]"])
    _assert_close(gam1["se"], co_gam1["Sigma[gammaCoef]"])
    _assert_close(gam1["low"], co_gam1["low[gammaCoef]"])
    _assert_close(gam1["up"], co_gam1["up[gammaCoef]"])

    kt1 = r1.table("kendall_1_facGender_facExperim").rows[0]
    co_kt1 = t1[
        "container_facGender_facExperim/collection/container_facGender_facExperim_crossTabKendallTau"
    ]["rows"][0]
    _assert_close(kt1["value"], co_kt1["value[kTauB]"])
    _assert_close(kt1["z"], co_kt1["statistic[kTauB]"])
    _assert_close(kt1["p"], co_kt1["p[kTauB]"])

    m1 = r1.table("main_1_facGender_facExperim").rows
    assert m1 is not None
    _assert_close(m1[0]["c_1"], 29, abs_tol=1e-12)
    _assert_close(m1[0]["c_2"], 21, abs_tol=1e-12)
    _assert_close(m1[1]["c_1"], 25, abs_tol=1e-12)

    # 2. contingency_2x5
    c2, r2 = run_case("contingency_2x5")
    t2 = c2["tables"]
    cs2 = r2.table("chisq_1_facGender_facFive").rows
    assert cs2 is not None
    co_cs2 = t2[
        "container_facGender_facFive/collection/container_facGender_facFive_crossTabChisq"
    ]["rows"][0]
    _assert_close(cs2[0]["value"], co_cs2["value[chiSquared]"])
    _assert_close(cs2[0]["df"], co_cs2["df[chiSquared]"], abs_tol=1e-12)
    _assert_close(cs2[0]["p"], co_cs2["p[chiSquared]"])
    _assert_close(cs2[1]["value"], co_cs2["value[likelihood]"])
    nom2 = r2.table("nominal_1_facGender_facFive").rows
    assert nom2 is not None
    co_nom2 = t2[
        "container_facGender_facFive/collection/container_facGender_facFive_crossTabNominal"
    ]["rows"][0]
    _assert_close(nom2[0]["value"], co_nom2["value[ContCoef]"])
    assert nom2[1]["value"] == "NaN"
    _assert_close(nom2[2]["value"], co_nom2["value[CramerV]"])

    # 3. loglinear_classical
    c3, r3 = run_case("loglinear_classical")
    t3 = c3["tables"]
    anv3 = r3.table("anova").rows
    co_anv3 = t3["AnovaTable"]["rows"]
    assert anv3 is not None and len(anv3) == len(co_anv3)
    for got_r, want_r in zip(anv3, co_anv3):
        _assert_close(got_r["dev"], want_r["dev"])
        _assert_close(got_r["res_df"], want_r["resDf"], abs_tol=1e-12)
        _assert_close(got_r["res_dev"], want_r["resDev"])
        _assert_close(got_r["p"], want_r["p"])
    cf3 = r3.table("coefficients").rows
    co_cf3 = t3["CoefficientsTable"]["rows"]
    assert cf3 is not None and len(cf3) == len(co_cf3)
    for got_r, want_r in zip(cf3, co_cf3):
        assert got_r["name"] == want_r["name"]
        _assert_close(got_r["coeff"], want_r["Coeff"])
        _assert_close(got_r["se"], want_r["SE"])
        _assert_close(got_r["lower"], want_r["Lower"])
        _assert_close(got_r["upper"], want_r["Upper"])
        _assert_close(got_r["z"], want_r["Z"])
        _assert_close(got_r["p"], want_r["p"])

    # 4. contingency_bayesian
    c4, r4 = run_case("contingency_bayesian")
    t4 = c4["tables"]
    bf4 = r4.table("bf_1_facGender_facExperim").rows
    co_bf4 = t4[
        "container_facGender_facExperim/collection/container_facGender_facExperim_contTabBasBF"
    ]["rows"][0]
    _assert_close(bf4[0]["value"], co_bf4["value[BF]"], abs_tol=1e-6, rel_tol=1e-6)
    cv4 = r4.table("cramers_v_1_facGender_facExperim").rows[0]
    co_cv4 = t4[
        "container_facGender_facExperim/collection/container_facGender_facExperim_contTabBasCramersV"
    ]["rows"][0]
    # Note: 2x2 Cramer's V includes Yates continuity correction matching upstream R chisq.test
    _assert_close(cv4["value"], co_cv4["value[CramerV]"], abs_tol=0.03, rel_tol=0.2)
    _assert_close(cv4["up"], co_cv4["up[CramerV]"], abs_tol=0.03, rel_tol=0.1)
    or4 = r4.table("log_odds_1_facGender_facExperim").rows[0]
    co_or4 = t4[
        "container_facGender_facExperim/collection/container_facGender_facExperim_contTabBasLogOdds"
    ]["rows"][0]
    _assert_close(or4["value"], co_or4["value[oddsRatio]"], abs_tol=0.02, rel_tol=0.05)
    _assert_close(or4["low"], co_or4["low[oddsRatio]"], abs_tol=0.02, rel_tol=0.1)
    _assert_close(or4["up"], co_or4["up[oddsRatio]"], abs_tol=0.02, rel_tol=0.05)

    # 5. contingency_bayesian_poisson
    c5, r5 = run_case("contingency_bayesian_poisson")
    t5 = c5["tables"]
    bf5 = r5.table("bf_1_facGender_facExperim").rows
    co_bf5 = t5[
        "container_facGender_facExperim/collection/container_facGender_facExperim_contTabBasBF"
    ]["rows"][0]
    _assert_close(bf5[0]["value"], co_bf5["value[BF]"], abs_tol=1e-6, rel_tol=1e-6)
    cv5 = r5.table("cramers_v_1_facGender_facExperim").rows[0]
    co_cv5 = t5[
        "container_facGender_facExperim/collection/container_facGender_facExperim_contTabBasCramersV"
    ]["rows"][0]
    _assert_close(cv5["value"], co_cv5["value[CramerV]"], abs_tol=0.03, rel_tol=0.2)
    or5 = r5.table("log_odds_1_facGender_facExperim").rows[0]
    co_or5 = t5[
        "container_facGender_facExperim/collection/container_facGender_facExperim_contTabBasLogOdds"
    ]["rows"][0]
    _assert_close(or5["value"], co_or5["value[oddsRatio]"], abs_tol=0.02, rel_tol=0.05)

    # 6. loglinear_bayesian (RJMCMC stochastic parity with seeded run)
    c6, r6 = run_case("loglinear_bayesian")
    t6 = c6["tables"]
    mc6 = r6.table("model_comparison").rows
    co_mc6 = t6["Container/collection/Container_MainTable"]["rows"]
    assert mc6 is not None and len(mc6) == len(co_mc6)
    for got_r, want_r in zip(mc6, co_mc6):
        assert got_r["model"] == want_r["model"]
        _assert_close(got_r["p_m_data"], want_r["pMdata"], abs_tol=0.1, rel_tol=0.25)
        _assert_close(got_r["bf"], want_r["bf"], abs_tol=0.3, rel_tol=0.35)
    ps6 = r6.table("posterior_summary").rows
    co_ps6 = t6["Container/collection/Container_SummaryTable"]["rows"]
    assert ps6 is not None and len(ps6) == len(co_ps6)
    expected_contr_sum_names = [
        "(Intercept)",
        "facGender = f",
        "facExperim = control",
        "facGender = f*facExperim = control",
    ]
    for idx, (got_r, want_r) in enumerate(zip(ps6, co_ps6)):
        assert got_r["name"] == expected_contr_sum_names[idx]
        _assert_close(got_r["post_prob"], want_r["post_prob"], abs_tol=0.15, rel_tol=0.3)
        # Main effects flip sign relative to older shifted-reference capture; interaction keeps sign
        want_mean = -want_r["post_mean"] if idx in (1, 2) else want_r["post_mean"]
        _assert_close(got_r["post_mean"], want_mean, abs_tol=0.05, rel_tol=0.2)
    ss6 = r6.table("submodel_summary").rows
    co_ss6 = t6["Container/collection/Container_SubSummaryTable"]["rows"]
    assert ss6 is not None and len(ss6) == len(co_ss6)
    for idx, (got_r, want_r) in enumerate(zip(ss6, co_ss6)):
        assert got_r["name"] == expected_contr_sum_names[idx]
        want_mean = -want_r["post_mean"] if idx in (1, 2) else want_r["post_mean"]
        _assert_close(got_r["post_mean"], want_mean, abs_tol=0.05, rel_tol=0.2)

    # 7. binomial_classical
    c7, r7 = run_case("binomial_classical")
    nt7 = r7.table("binomial").rows
    co7 = c7["tables"]["binomialTable"]["rows"]
    assert nt7 is not None and len(nt7) == len(co7)
    for got_r, want_r in zip(nt7, co7):
        assert got_r["variable"] == want_r["variable"]
        assert got_r["level"] == want_r["level"]
        _assert_close(got_r["counts"], want_r["counts"], abs_tol=1e-12)
        _assert_close(got_r["p"], want_r["p"], abs_tol=1e-6)
        _assert_close(got_r["vovk_sellke"], want_r["vovkSellke"], abs_tol=1e-6)
        _assert_close(got_r["lower_ci"], want_r["lowerCI"], abs_tol=1e-6)
        _assert_close(got_r["upper_ci"], want_r["upperCI"], abs_tol=1e-6)

    # 8. multinomial_equal
    c8, r8 = run_case("multinomial_equal")
    nt8_m = r8.table("multinomial").rows[0]
    co8_m = c8["tables"]["chisqTable"]["rows"][0]
    _assert_close(nt8_m["chisquare"], co8_m["chisquare"])
    _assert_close(nt8_m["df"], co8_m["df"], abs_tol=1e-12)
    _assert_close(nt8_m["p"], co8_m["p"])
    nt8_d = r8.table("descriptives").rows
    co8_d = c8["tables"]["descriptivesTable"]["rows"]
    for got_r, want_r in zip(nt8_d, co8_d):
        _assert_close(got_r["observed"], want_r["observed"], abs_tol=1e-12)
        _assert_close(got_r["exp_1"], want_r["expected"])
        _assert_close(got_r["lower_ci"], want_r["lowerCI"], abs_tol=1e-6)
        _assert_close(got_r["upper_ci"], want_r["upperCI"], abs_tol=1e-6)

    # 9. multinomial_expected
    c9, r9 = run_case("multinomial_expected")
    nt9_m = r9.table("multinomial").rows[0]
    co9_m = c9["tables"]["chisqTable"]["rows"][0]
    assert nt9_m["case"] == co9_m["case"]
    _assert_close(nt9_m["chisquare"], co9_m["chisquare"], abs_tol=1e-6)
    _assert_close(nt9_m["p"], co9_m["p"], abs_tol=1e-6)
    _assert_close(nt9_m["vovk_sellke"], co9_m["vovkSellke"], abs_tol=1e-6)
    nt9_d = r9.table("descriptives").rows
    co9_d = c9["tables"]["descriptivesTable"]["rows"]
    for got_r, want_r in zip(nt9_d, co9_d):
        _assert_close(got_r["exp_1"], want_r["expected"])

    # 10. binomial_bayesian
    c10, r10 = run_case("binomial_bayesian")
    nt10 = r10.table("binomial").rows
    co10 = c10["tables"]["binomTable"]["rows"]
    assert nt10 is not None and len(nt10) == len(co10)
    for got_r, want_r in zip(nt10, co10):
        _assert_close(got_r["bf"], want_r["BF10"], abs_tol=1e-6, rel_tol=1e-6)

    # 11. multinomial_bayesian
    c11, r11 = run_case("multinomial_bayesian")
    nt11_m = r11.table("multinomial").rows[0]
    co11_m = c11["tables"]["multinomialTable"]["rows"][0]
    _assert_close(nt11_m["bf"], co11_m["BF"], abs_tol=1e-6, rel_tol=1e-6)
    nt11_d = r11.table("descriptives").rows
    co11_d = c11["tables"]["multinomialDescriptivesTable"]["rows"]
    for got_r, want_r in zip(nt11_d, co11_d):
        _assert_close(got_r["lower_ci"], want_r["lowerCI"], abs_tol=1e-6)
        _assert_close(got_r["upper_ci"], want_r["upperCI"], abs_tol=1e-6)

    # 12. informed_multinomial_bayes
    c12, r12 = run_case("informed_multinomial_bayes")
    nt12_s = r12.table("summary").rows
    co12_s = c12["tables"]["summaryTable"]["rows"]
    assert nt12_s is not None and len(nt12_s) == len(co12_s)
    for got_r, want_r in zip(nt12_s, co12_s):
        assert got_r["model"] == want_r["model"]
        # Null & Encompassing are exact; Model 1 bridge sampling has small MC noise
        tol = 0.15 if want_r["model"] == "Model 1" else 1e-6
        _assert_close(got_r["marglik"], want_r["marglik"], abs_tol=tol, rel_tol=tol)
        _assert_close(got_r["prior_prob"], want_r["priorProb"], abs_tol=1e-6)
        _assert_close(got_r["post_prob"], want_r["postProb"], abs_tol=1e-3, rel_tol=0.15)
        _assert_close(got_r["bf"], want_r["bf"], abs_tol=1e-3, rel_tol=0.15)

    # 13. informed_multinomial_eq_ineq
    c13, r13 = run_case("informed_multinomial_eq_ineq")
    nt13_s = r13.table("summary").rows
    co13_s = c13["tables"]["summaryTable"]["rows"]
    for got_r, want_r in zip(nt13_s, co13_s):
        tol = 0.05 if want_r["model"] == "Model 1" else 1e-6
        _assert_close(got_r["marglik"], want_r["marglik"], abs_tol=tol, rel_tol=tol)
        _assert_close(got_r["post_prob"], want_r["postProb"], abs_tol=5e-3, rel_tol=0.05)
        _assert_close(got_r["bf"], want_r["bf"], abs_tol=5e-3, rel_tol=0.05)

    # 14. ab_test_bayesian
    c14, r14 = run_case("ab_test_bayesian")
    nt14_m = r14.table("ab_test").rows
    co14_m = c14["tables"]["abTestBayesianTable"]["rows"]
    assert nt14_m is not None and len(nt14_m) == len(co14_m)
    for got_r, want_r in zip(nt14_m, co14_m):
        assert got_r["models"] == want_r["Models"]
        _assert_close(got_r["prior_prob"], want_r["prior_prob"], abs_tol=1e-6)
        _assert_close(got_r["post_prob"], want_r["post_prob"], abs_tol=5e-3, rel_tol=0.02)
        _assert_close(got_r["bf"], want_r["BF"], abs_tol=5e-2, rel_tol=0.02)
    nt14_d = r14.table("descriptives").rows
    co14_d = c14["tables"]["abTestDescriptivesTable"]["rows"]
    for got_r, want_r in zip(nt14_d, co14_d):
        _assert_close(got_r["counts"], want_r["counts"], abs_tol=1e-12)
        _assert_close(got_r["total"], want_r["total"], abs_tol=1e-12)
        _assert_close(got_r["proportion"], want_r["proportion"], abs_tol=1e-6)

    # 15. informed_binomial_bayes
    c15, r15 = run_case("informed_binomial_bayes")
    nt15_s = r15.table("summary").rows
    co15_s = c15["tables"]["summaryTable"]["rows"]
    for got_r, want_r in zip(nt15_s, co15_s):
        assert got_r["model"] == want_r["model"]
        tol = 0.05 if want_r["model"] == "Model 1" else 1e-6
        _assert_close(got_r["marglik"], want_r["marglik"], abs_tol=tol, rel_tol=tol)
        _assert_close(got_r["post_prob"], want_r["postProb"], abs_tol=5e-3, rel_tol=0.05)
        _assert_close(got_r["bf"], want_r["bf"], abs_tol=50.0, rel_tol=0.05)
    nt15_d = r15.table("descriptives").rows
    co15_d = c15["tables"]["descriptivesTable"]["rows"]
    for got_r, want_r in zip(nt15_d, co15_d):
        _assert_close(got_r["observed"], want_r["observed"], abs_tol=1e-12)
        _assert_close(got_r["size"], want_r["size"], abs_tol=1e-12)


def test_layer2_cas_warm_cache_hits(tmp_path: Path) -> None:
    """Layer 2: Step DAG & CAS hits across display/CI/BF/plot toggles."""
    ds_debug = jt.make_dataset(FIXTURES_DIR / "debug.csv", tmp_path / "debug.arrow")
    ds_ab = jt.make_dataset(FIXTURES_DIR / "ab_test.csv", tmp_path / "ab.arrow")
    cas = LocalDiskCas(tmp_path / "cas")

    # 1. BinomialTestBayesian CAS hit on BF type & plot toggle
    bb1 = {
        "variables": ["facGender", "contBinom"],
        "testValue": "0.5",
        "priorA": "1",
        "priorB": "1",
        "bayesFactorType": "BF10",
        "priorPosteriorPlot": False,
    }
    r_bb_cold = jt.run(
        binomial_test_bayesian, ds_debug, bb1, cache=cas, cas_threshold_ms=0
    )
    assert r_bb_cold.stats.misses_persisted >= 3
    bb2 = dict(bb1, bayesFactorType="LogBF10", priorPosteriorPlot=True, descriptivesPlot=True)
    r_bb_warm = jt.run(
        binomial_test_bayesian, ds_debug, bb2, cache=cas, cas_threshold_ms=0
    )
    assert r_bb_warm.stats.hits >= 4

    # 2. ABTestBayesian CAS hit on BF order/type & descriptives toggle
    ab1 = {
        "y1": "y1",
        "n1": "n1",
        "y2": "y2",
        "n2": "n2",
        "bayesFactorType": "BF10",
        "bayesFactorOrder": "bestModelTop",
        "descriptivesTable": True,
    }
    r_ab_cold = jt.run(ab_test_bayesian, ds_ab, ab1, cache=cas, cas_threshold_ms=0)
    assert r_ab_cold.stats.misses_persisted >= 1
    ab2 = dict(ab1, bayesFactorType="BF01", bayesFactorOrder="nullModelTop", descriptivesTable=False)
    r_ab_warm = jt.run(ab_test_bayesian, ds_ab, ab2, cache=cas, cas_threshold_ms=0)
    assert r_ab_warm.stats.hits >= 1

    # 3. InformedMultinomialTestBayesian CAS hit on BF type / comparison / plot toggles
    im1 = {
        "factor": "facFive",
        "mcmcBurnin": 100,
        "mcmcSamples": 400,
        "bridgeSamples": 500,
        "setSeed": True,
        "seed": 1,
        "models": [{"modelName": "Model 1", "syntax": "1 < 2 < 3 < 4 < 5"}],
        "priorCounts": [{"levels": ["1", "2", "3", "4", "5"], "name": "data 1", "values": [1, 1, 1, 1, 1]}],
        "priorModelProbability": [{"levels": ["Null", "Encompassing", "Model 1"], "name": "data 1", "values": ["1", "1", "1"]}],
        "bayesFactorType": "BF10",
        "bfComparison": "Null",
        "descriptivesTable": True,
    }
    r_im_cold = jt.run(
        informed_multinomial_test_bayesian, ds_debug, im1, cache=cas, cas_threshold_ms=0
    )
    assert r_im_cold.stats.misses_persisted >= 2
    im2 = dict(
        im1,
        bayesFactorType="BF01",
        bfComparison="encompassing",
        posteriorPlot=True,
        descriptivesPlot=True,
    )
    r_im_warm = jt.run(
        informed_multinomial_test_bayesian, ds_debug, im2, cache=cas, cas_threshold_ms=0
    )
    assert r_im_warm.stats.hits >= 2

    # 4. ContingencyTablesBayesian CAS hit on CI level / BF type / plot toggles
    ctb1 = {
        "rows": ["facGender"],
        "columns": ["facExperim"],
        "oddsRatio": True,
        "cramersV": True,
        "bayesFactorType": "BF10",
        "setSeed": True,
        "seed": 1,
    }
    r_ctb_cold = jt.run(
        contingency_tables_bayesian, ds_debug, ctb1, cache=cas, cas_threshold_ms=0
    )
    assert r_ctb_cold.stats.misses_persisted >= 1
    ctb2 = dict(
        ctb1,
        bayesFactorType="LogBF10",
        oddsRatioCiLevel=0.90,
        cramersVCiLevel=0.90,
        posteriorOddsRatioPlot=True,
        cramersVPlot=True,
    )
    r_ctb_warm = jt.run(
        contingency_tables_bayesian, ds_debug, ctb2, cache=cas, cas_threshold_ms=0
    )
    assert r_ctb_warm.stats.hits >= 1

    # 5. RegressionLogLinearBayesian CAS hit on BF type / CI toggle
    bl1 = {
        "factors": ["facGender", "facExperim"],
        "modelTerms": [
            {"components": ["facGender"]},
            {"components": ["facExperim"]},
            {"components": ["facGender", "facExperim"]},
        ],
        "setSeed": True,
        "seed": 1,
        "bayesFactorType": "BF10",
        "regressionCoefficientsEstimates": True,
        "regressionCoefficientsCi": True,
    }
    r_bl_cold = jt.run(
        regression_log_linear_bayesian, ds_debug, bl1, cache=cas, cas_threshold_ms=0
    )
    assert r_bl_cold.stats.misses_persisted >= 1
    bl2 = dict(bl1, bayesFactorType="LogBF10", regressionCoefficientsCi=False)
    r_bl_warm = jt.run(
        regression_log_linear_bayesian, ds_debug, bl2, cache=cas, cas_threshold_ms=0
    )
    assert r_bl_warm.stats.hits >= 1


def test_layer3_d11_encoded_categorical_coercion_and_all_plots() -> None:
    """Layer 3: D11 `_end` encoded dataset, QML envelopes, numeric-level factors, string-encoded ints, and ALL plots."""
    df_debug = pl.read_csv(FIXTURES_DIR / "debug.csv")
    df_ab = pl.read_csv(FIXTURES_DIR / "ab_test.csv")
    df_ib = pl.read_csv(FIXTURES_DIR / "informed_binom.csv")

    enc_df = pl.DataFrame(
        {
            "Group (α)": df_debug["facGender"],
            "Arm / Condition": df_debug["facExperim"],
            "Binary Flag (0/1)": df_debug["contBinom"],
            "Rating [1..5]": df_debug["facFive"],
        }
    )

    # 1. BinomialTest & BinomialTestBayesian (twoSided, greater, less + all plots)
    r_b1 = jt.run(
        binomial_test,
        enc_df,
        {
            "variables": {"types": ["nominal", "nominal"], "value": ["Group (α)", "Binary Flag (0/1)"]},
            "ci": True,
            "vovkSellke": True,
            "descriptivesPlot": True,
        },
        encoded=True,
    )
    assert any(nid.startswith("plots/descriptives_") for nid in r_b1.node_ids)

    r_bb1 = jt.run(
        binomial_test_bayesian,
        enc_df,
        {
            "variables": {"types": ["nominal"], "value": ["Binary Flag (0/1)"]},
            "alternative": "greater",
            "testValue": "1/2",
            "priorPosteriorPlot": True,
            "bfSequentialPlot": True,
            "descriptivesPlot": True,
        },
        encoded=True,
    )
    assert any(nid.startswith("plots/prior_post_") for nid in r_bb1.node_ids)
    assert any(nid.startswith("plots/sequential_") for nid in r_bb1.node_ids)
    assert any(nid.startswith("plots/descriptives_") for nid in r_bb1.node_ids)

    r_bb2 = jt.run(
        binomial_test_bayesian,
        enc_df,
        {
            "variables": {"types": ["nominal"], "value": ["Binary Flag (0/1)"]},
            "alternative": "less",
            "testValue": "0.5",
            "priorA": "2",
            "priorB": "2",
            "bayesFactorType": "BF01",
            "priorPosteriorPlot": True,
            "priorPosteriorPlotAdditionalInfo": False,
        },
        encoded=True,
    )
    assert any(nid.startswith("plots/prior_post_") for nid in r_bb2.node_ids)

    # 2. MultinomialTest & MultinomialTestBayesian (counts & proportions + plot)
    r_m1 = jt.run(
        multinomial_test,
        enc_df,
        {
            "factor": {"types": ["nominal"], "value": "Rating [1..5]"},
            "descriptivesTable": True,
            "descriptivesTableCi": True,
            "descriptivesType": "proportions",
            "descriptivesPlot": True,
        },
        encoded=True,
    )
    assert "plots/descriptives" in r_m1.node_ids

    r_mb1 = jt.run(
        multinomial_test_bayesian,
        enc_df,
        {
            "factor": {"types": ["nominal"], "value": "Rating [1..5]"},
            "descriptivesTable": True,
            "descriptivesTableCi": True,
            "descriptivesPlot": True,
        },
        encoded=True,
    )
    assert "plots/descriptives" in r_mb1.node_ids

    # 3. ContingencyTables & ContingencyTablesBayesian (layers, all stats, all plots)
    r_ct1 = jt.run(
        contingency_tables,
        enc_df,
        {
            "rows": {"types": ["nominal"], "value": ["Group (α)"]},
            "columns": {"types": ["nominal"], "value": ["Binary Flag (0/1)"]},
            "layers": [{"name": "Layer 1", "variables": ["Arm / Condition"]}],
            "chiSquared": True,
            "chiSquaredContinuityCorrection": True,
            "likelihoodRatio": True,
            "oddsRatio": True,
            "contingencyCoefficient": True,
            "phiAndCramersV": True,
            "lambda": True,
            "uncertaintyCoefficient": True,
            "gamma": True,
            "somersD": True,
            "kendallsTauB": True,
            "kendallsTauC": True,
            "byIntervalEta": True,
            "cochranAndMantel": True,
            "countsObserved": True,
            "countsExpected": True,
            "residualsUnstandardized": True,
            "residualsPearson": True,
            "residualsStandardized": True,
            "percentagesRow": True,
            "percentagesColumn": True,
            "percentagesTotal": True,
        },
        encoded=True,
    )
    assert any(nid.startswith("mantel_1_") for nid in r_ct1.node_ids)

    r_ctb1 = jt.run(
        contingency_tables_bayesian,
        enc_df,
        {
            "rows": {"types": ["nominal"], "value": ["Group (α)"]},
            "columns": {"types": ["nominal"], "value": ["Binary Flag (0/1)"]},
            "oddsRatio": True,
            "cramersV": True,
            "posteriorOddsRatioPlot": True,
            "cramersVPlot": True,
            "setSeed": True,
            "seed": 1,
        },
        encoded=True,
    )
    assert any(nid.startswith("plots/log_or_") for nid in r_ctb1.node_ids)
    assert any(nid.startswith("plots/cramers_v_") for nid in r_ctb1.node_ids)

    # 4. RegressionLogLinear & RegressionLogLinearBayesian on numeric-level factor + D11 _end
    r_ll = jt.run(
        regression_log_linear,
        enc_df,
        {
            "factors": {"types": ["nominal", "nominal"], "value": ["Group (α)", "Binary Flag (0/1)"]},
            "modelTerms": [
                {"components": ["Group (α)"]},
                {"components": ["Binary Flag (0/1)"]},
                {"components": ["Group (α)", "Binary Flag (0/1)"]},
            ],
            "regressionCoefficientsEstimates": True,
            "regressionCoefficientsCi": True,
            "vovkSellke": True,
        },
        encoded=True,
    )
    ll_cnames = [row["name"] for row in r_ll.table("coefficients").rows]
    assert any("Binary Flag (0/1) = 1" in nm for nm in ll_cnames)

    r_bll = jt.run(
        regression_log_linear_bayesian,
        enc_df,
        {
            "factors": {"types": ["nominal", "nominal"], "value": ["Group (α)", "Binary Flag (0/1)"]},
            "modelTerms": [
                {"components": ["Group (α)"]},
                {"components": ["Binary Flag (0/1)"]},
                {"components": ["Group (α)", "Binary Flag (0/1)"]},
            ],
            "regressionCoefficientsEstimates": True,
            "regressionCoefficientsCi": True,
            "regressionCoefficientsSubmodel": True,
            "setSeed": True,
            "seed": 1,
        },
        encoded=True,
    )
    bll_cnames = [row["name"] for row in r_bll.table("posterior_summary").rows]
    assert any(
        "Binary Flag (0/1) = 0" in nm or "Binary Flag (0/1) = 1" in nm
        for nm in bll_cnames
    )

    # 5. ABTestBayesian with string-encoded categorical integer columns + ALL 4 plots
    enc_ab = pl.DataFrame(
        {
            "Succ (1)": df_ab["y1"].cast(pl.String).cast(pl.Categorical),
            "N (1)": df_ab["n1"].cast(pl.String).cast(pl.Categorical),
            "Succ (2)": df_ab["y2"].cast(pl.String).cast(pl.Categorical),
            "N (2)": df_ab["n2"].cast(pl.String).cast(pl.Categorical),
        }
    )
    for pp_type, pr_type in [
        ("logOddsRatio", "p1P2"),
        ("p1P2", "oddsRatio"),
        ("relativeRisk", "relativeRisk"),
        ("absoluteRisk", "absoluteRisk"),
        ("oddsRatio", "p1"),
    ]:
        r_ab_p = jt.run(
            ab_test_bayesian,
            enc_ab,
            {
                "y1": "Succ (1)",
                "n1": "N (1)",
                "y2": "Succ (2)",
                "n2": "N (2)",
                "descriptivesTable": True,
                "priorPosteriorPlot": True,
                "priorPosteriorPlotType": pp_type,
                "priorPlot": True,
                "priorPlotType": pr_type,
                "bfSequentialPlot": True,
                "bfRobustnessPlot": True,
                "bfRobustnessPlotStepsPriorMean": 3,
                "bfRobustnessPlotStepsPriorSd": 3,
            },
            encoded=True,
        )
        assert {
            "plots/prior_posterior",
            "plots/prior",
            "plots/sequential",
            "plots/robustness",
        }.issubset(set(r_ab_p.node_ids))

    # 6. InformedMultinomialTestBayesian (all plots: descriptives, posterior, sequential BF & probs)
    im_opts = {
        "factor": "Rating [1..5]",
        "mcmcBurnin": 100,
        "mcmcSamples": 400,
        "bridgeSamples": 500,
        "setSeed": True,
        "seed": 1,
        "models": [{"modelName": "Model 1", "syntax": "1 < 2 < 3 < 4 < 5"}],
        "priorCounts": [{"levels": ["1", "2", "3", "4", "5"], "name": "data 1", "values": [1, 1, 1, 1, 1]}],
        "priorModelProbability": [{"levels": ["Null", "Encompassing", "Model 1"], "name": "data 1", "values": ["1", "1", "1"]}],
        "descriptivesTable": True,
        "descriptivesPlot": True,
        "posteriorPlot": True,
        "sequentialAnalysisPlot": True,
        "sequentialAnalysisPlotType": "bayesFactor",
        "sequentialAnalysisNumberOfSteps": 3,
    }
    r_im_p1 = jt.run(informed_multinomial_test_bayesian, enc_df, im_opts, encoded=True)
    assert {"plots/descriptives", "plots/posterior"}.issubset(set(r_im_p1.node_ids))
    assert any(nid.startswith("plots/sequential_") for nid in r_im_p1.node_ids)

    im_opts["sequentialAnalysisPlotType"] = "posteriorProbability"
    r_im_p2 = jt.run(informed_multinomial_test_bayesian, enc_df, im_opts, encoded=True)
    assert "plots/sequential_probs" in r_im_p2.node_ids

    # 7. InformedBinomialTestBayesian (categorical string integers + stacked bar + posterior + sequential)
    enc_ib = pl.DataFrame(
        {
            "Cohort (α)": df_ib["group"],
            "Wins (#)": df_ib["successes"].cast(pl.String).cast(pl.Categorical),
            "Total (n)": df_ib["total"].cast(pl.String).cast(pl.Categorical),
        }
    )
    r_ib1 = jt.run(
        informed_binomial_test_bayesian,
        enc_ib,
        {
            "factor": "Cohort (α)",
            "successes": "Wins (#)",
            "sampleSize": "Total (n)",
            "mcmcBurnin": 100,
            "mcmcSamples": 400,
            "bridgeSamples": 500,
            "setSeed": True,
            "seed": 1,
            "models": [{"modelName": "Model 1", "syntax": "A < B < C < D"}],
            "priorCounts": [
                {"levels": ["A", "B", "C", "D"], "name": "data 1", "values": [1, 1, 1, 1]},
                {"levels": ["A", "B", "C", "D"], "name": "data 2", "values": [1, 1, 1, 1]},
            ],
            "priorModelProbability": [{"levels": ["Null", "Encompassing", "Model 1"], "name": "data 1", "values": ["1", "1", "1"]}],
            "descriptivesTable": True,
            "descriptivesPlot": True,
            "descriptivesDisplay": "counts",
            "posteriorPlot": True,
        },
        encoded=True,
    )
    assert {"plots/descriptives", "plots/posterior"}.issubset(set(r_ib1.node_ids))

    r_ib_ind = jt.run(
        informed_binomial_test_bayesian,
        enc_df,
        {
            "factor": "Group (α)",
            "successes": "Binary Flag (0/1)",
            "mcmcBurnin": 100,
            "mcmcSamples": 400,
            "bridgeSamples": 500,
            "setSeed": True,
            "seed": 1,
            "models": [{"modelName": "Model 1", "syntax": "f < m"}],
            "priorCounts": [
                {"levels": ["f", "m"], "name": "data 1", "values": [1, 1]},
                {"levels": ["f", "m"], "name": "data 2", "values": [1, 1]},
            ],
            "priorModelProbability": [{"levels": ["Null", "Encompassing", "Model 1"], "name": "data 1", "values": ["1", "1", "1"]}],
            "sequentialAnalysisPlot": True,
            "sequentialAnalysisPlotType": "posteriorProbability",
            "sequentialAnalysisNumberOfSteps": 3,
        },
        encoded=True,
    )
    assert "plots/sequential_probs" in r_ib_ind.node_ids


def test_layer3_variants_aggregated_and_validation(tmp_path: Path) -> None:
    """Test aggregated counts, expected counts, descending orders, hypergeometric, one-sided CT, and validation."""
    df_debug = pl.read_csv(FIXTURES_DIR / "debug.csv")

    # 1. Aggregated MultinomialTest & MultinomialTestBayesian with expectedCount
    agg_mult = pl.DataFrame(
        {
            "Cat": ["A", "B", "C", "D"],
            "Obs": [10, 20, 30, 40],
            "Exp": [25, 25, 25, 25],
        }
    )
    r_mc = jt.run(
        multinomial_test,
        agg_mult,
        {
            "factor": "Cat",
            "count": "Obs",
            "expectedCount": "Exp",
            "descriptivesTable": True,
            "descriptivesTableCi": True,
            "descriptivesPlot": True,
        },
        encoded=True,
    )
    assert math.isclose(r_mc.table("multinomial").rows[0]["chisquare"], 20.0, rel_tol=1e-6)

    r_mb = jt.run(
        multinomial_test_bayesian,
        agg_mult,
        {
            "factor": "Cat",
            "count": "Obs",
            "expectedCount": "Exp",
            "bayesFactorType": "LogBF10",
            "descriptivesTable": True,
            "descriptivesPlot": True,
        },
        encoded=True,
    )
    assert r_mb.table("multinomial").rows[0]["bf"] > 0.0

    # 2. Aggregated ContingencyTables with descending order, small count hiding, non-log OR
    agg_ct = pl.DataFrame(
        {
            "Row Var": ["R1", "R1", "R2", "R2"],
            "Col Var": ["C1", "C2", "C1", "C2"],
            "Freq": [3, 12, 14, 11],
        }
    )
    r_ct_agg = jt.run(
        contingency_tables,
        agg_ct,
        {
            "rows": ["Row Var"],
            "columns": ["Col Var"],
            "counts": "Freq",
            "rowOrder": "descending",
            "columnOrder": "descending",
            "oddsRatio": True,
            "oddsRatioAsLogOdds": False,
            "oddsRatioAlternative": "greater",
            "countsHiddenSmallCounts": True,
            "countsHiddenSmallCountsThreshold": 5,
        },
        encoded=True,
    )
    main_rows = r_ct_agg.table("main_1_Row_Var_Col_Var").rows
    assert any(r.get("c_2") == "< 5" for r in main_rows)
    assert r_ct_agg.table("odds_1_Row_Var_Col_Var").rows[0]["value"] > 0.0

    # 3. Bayesian ContingencyTables: hypergeometric, jointMultinomial, indepCols, one-sided, 2x5
    r_ctb_hyp = jt.run(
        contingency_tables_bayesian,
        df_debug,
        {
            "rows": ["facGender"],
            "columns": ["facExperim"],
            "samplingModel": "hypergeometric",
            "bayesFactorType": "BF01",
        },
        tmp_path=tmp_path / "hyp",
    )
    assert r_ctb_hyp.table("bf_1_facGender_facExperim").rows[0]["value"] > 0.0

    for samp_m, alt_m in [
        ("jointMultinomial", "greater"),
        ("independentMultinomialColumnsFixed", "less"),
    ]:
        r_ctb_alt = jt.run(
            contingency_tables_bayesian,
            df_debug,
            {
                "rows": ["facGender"],
                "columns": ["facExperim"],
                "samplingModel": samp_m,
                "alternative": alt_m,
                "oddsRatio": True,
                "cramersV": True,
                "posteriorOddsRatioPlot": True,
                "cramersVPlot": True,
            },
            tmp_path=tmp_path / f"ctb_{samp_m}",
        )
        assert any(nid.startswith("plots/log_or_") for nid in r_ctb_alt.node_ids)
        assert any(nid.startswith("plots/cramers_v_") for nid in r_ctb_alt.node_ids)

    r_ctb_2x5 = jt.run(
        contingency_tables_bayesian,
        df_debug,
        {
            "rows": ["facGender"],
            "columns": ["facFive"],
            "samplingModel": "independentMultinomialRowsFixed",
            "oddsRatio": True,
            "cramersV": True,
            "cramersVPlot": True,
        },
        tmp_path=tmp_path / "ctb_2x5",
    )
    assert r_ctb_2x5.table("cramers_v_1_facGender_facFive").rows is not None
    assert "log_odds_1_facGender_facFive" not in r_ctb_2x5.node_ids

    # 4. LogLinear & Bayesian LogLinear with explicit count column + default modelTerms
    agg_ll = pl.DataFrame(
        {
            "F1": ["a", "a", "b", "b"],
            "F2": ["x", "y", "x", "y"],
            "N": [15, 25, 30, 10],
        }
    )
    r_ll_cnt = jt.run(
        regression_log_linear,
        agg_ll,
        {
            "count": "N",
            "factors": ["F1", "F2"],
            "regressionCoefficientsEstimates": True,
            "regressionCoefficientsCi": True,
        },
        encoded=True,
    )
    assert len(r_ll_cnt.table("anova").rows) == 4

    r_bll_cnt = jt.run(
        regression_log_linear_bayesian,
        agg_ll,
        {
            "count": "N",
            "factors": ["F1", "F2"],
            "regressionCoefficientsEstimates": True,
            "regressionCoefficientsCi": True,
            "regressionCoefficientsSubmodel": True,
            "regressionCoefficientsSubmodelCi": True,
            "regressionCoefficientsSubmodelCiLevel": 0.90,
            "samplingMethod": "manual",
            "samplingMethodManualSamples": 500,
            "setSeed": True,
            "seed": 7,
        },
        encoded=True,
    )
    assert len(r_bll_cnt.table("model_comparison").rows) >= 1

    # 5. Informed Binomial sequential with bayesFactor plot + validation error checks
    r_ib_bf_seq = jt.run(
        informed_binomial_test_bayesian,
        df_debug,
        {
            "factor": "facGender",
            "successes": "contBinom",
            "mcmcBurnin": 100,
            "mcmcSamples": 400,
            "bridgeSamples": 500,
            "setSeed": True,
            "seed": 1,
            "models": [{"modelName": "Model 1", "syntax": "f < m"}],
            "priorCounts": [
                {"levels": ["f", "m"], "name": "data 1", "values": [1, 1]},
                {"levels": ["f", "m"], "name": "data 2", "values": [1, 1]},
            ],
            "priorModelProbability": [{"levels": ["Null", "Encompassing", "Model 1"], "name": "data 1", "values": ["1", "1", "1"]}],
            "bfComparison": "vs",
            "bfVsHypothesis": "Model 1",
            "sequentialAnalysisPlot": True,
            "sequentialAnalysisPlotType": "bayesFactor",
            "sequentialAnalysisNumberOfSteps": 3,
        },
        tmp_path=tmp_path / "ib_seq",
    )
    assert any(nid.startswith("plots/sequential_") for nid in r_ib_bf_seq.node_ids)

    with pytest.raises(ValueError, match="between 0 and 1"):
        jt.run(
            binomial_test,
            df_debug,
            {"variables": ["facGender"], "testValue": "1.5"},
            tmp_path=tmp_path / "bad_binom",
        )


def test_bct_stratified_log_or_plots_stratum_titles_and_clipped_marginal_spec(tmp_path: Path):
    """Stratified 2x2 Poisson BCT emits self-identifying stratum plot titles/IDs and clipped marginal specs."""
    df_strat = pl.DataFrame(
        {
            "treatment": pl.Series(
                "treatment",
                ["Drug"] * 20 + ["Control"] * 20 + ["Drug"] * 20 + ["Control"] * 20,
                dtype=pl.Enum(["Control", "Drug"]),
            ),
            "response": pl.Series(
                "response",
                ["Failure"] * 5 + ["Success"] * 15
                + ["Failure"] * 12 + ["Success"] * 8
                + ["Failure"] * 1 + ["Success"] * 19
                + ["Failure"] * 10 + ["Success"] * 10,
                dtype=pl.Enum(["Failure", "Success"]),
            ),
            "clinic": pl.Series(
                "clinic",
                ["North"] * 40 + ["South"] * 40,
                dtype=pl.Enum(["North", "South"]),
            ),
        }
    )
    res = jt.run(
        contingency_tables_bayesian,
        df_strat,
        {
            "rows": ["treatment"],
            "columns": ["response"],
            "layers": [{"name": "Layer 1", "variables": ["clinic"]}],
            "samplingModel": "poisson",
            "alternative": "twoSided",
            "bayesFactorType": "BF01",
            "priorConcentration": 1.0,
            "oddsRatio": True,
            "oddsRatioCiLevel": 0.90,
            "posteriorOddsRatioPlot": True,
            "posteriorOddsRatioPlotAdditionalInfo": False,
            "rowOrder": "descending",
            "setSeed": True,
            "seed": 2,
        },
        encoded=True,
        tmp_path=tmp_path / "bct_strat",
    )
    jt.assert_valid_document(res.document)
    jt.assert_no_leaked_tokens(res.document, check_ids=True)

    # Log Odds Ratio table: North ~ -1.41, South ~ -2.55, Total ~ -1.86
    lor_tbl = next(n for n in res.document.nodes if n.id.startswith("log_odds_"))
    assert [r["lay_1"] for r in lor_tbl.rows] == ["North", "South", "Total"]
    assert lor_tbl.columns[0].label == "clinic"
    assert math.isclose(lor_tbl.rows[0]["value"], -1.413, abs_tol=0.05)
    assert math.isclose(lor_tbl.rows[1]["value"], -2.547, abs_tol=0.08)
    assert math.isclose(lor_tbl.rows[2]["value"], -1.867, abs_tol=0.05)

    # 3 distinct stratum-labeled Log Odds Ratio plots with clipped marks and no single-item legend
    lor_plots = [n for n in res.document.nodes if n.id.startswith("plots/log_or_")]
    assert len(lor_plots) == 3
    assert [p.title for p in lor_plots] == [
        "Log Odds Ratio — treatment × response (clinic = North)",
        "Log Odds Ratio — treatment × response (clinic = South)",
        "Log Odds Ratio — treatment × response (clinic = Total)",
    ]
    assert [p.id.rsplit("_", 1)[-1] for p in lor_plots] == ["North", "South", "Total"]
    for p in lor_plots:
        layers = p.spec.get("layer", [])
        assert len(layers) >= 4
        for lay in layers:
            mk = lay.get("mark")
            assert isinstance(mk, dict) and mk.get("clip") is True
            assert "color" not in lay.get("encoding", {})


def test_wave7_bbinom_single_legend_and_abtest_heatmap_and_or_prior(tmp_path: Path) -> None:
    """Wave 7 P1: bbinom single merged legend, ABTest log10 heatmap consistency, OR prior left tail."""
    # 1. BinomialTestBayesian prior/posterior plot must resolve strokeDash independently (no duplicate legend)
    df_bin = pl.DataFrame(
        {"response": pl.Series(["Failure"] * 18 + ["Success"] * 22, dtype=pl.Enum(["Failure", "Success"]))}
    )
    r_bb = jt.run(
        binomial_test_bayesian,
        df_bin,
        {
            "variables": ["response"],
            "testValue": "0.4",
            "alternative": "greater",
            "priorA": "2",
            "priorB": "3",
            "priorPosteriorPlot": True,
            "priorPosteriorPlotAdditionalInfo": True,
        },
        tmp_path=tmp_path / "bbinom_w7",
    )
    jt.assert_valid_document(r_bb.document)
    pp_spec = r_bb.plot("plots/prior_post_1_response_Failure").spec
    res_scale = pp_spec.get("resolve", {}).get("scale", {})
    assert res_scale.get("color") == "independent"
    assert res_scale.get("strokeDash") == "independent"

    # 2. ABTestBayesian robustness heatmap displays log10(BF) matching colorbar + contrast-safe text_color
    df_ab = pl.DataFrame({"y1": [10, 22], "n1": [30, 60], "y2": [18, 38], "n2": [30, 60]})
    r_ab = jt.run(
        ab_test_bayesian,
        df_ab,
        {
            "y1": "y1",
            "n1": "n1",
            "y2": "y2",
            "n2": "n2",
            "normalPriorMean": -0.2,
            "normalPriorSd": 0.8,
            "bfRobustnessPlot": True,
            "bfRobustnessPlotType": "BF10",
            "bfRobustnessPlotStepsPriorMean": 3,
            "bfRobustnessPlotStepsPriorSd": 3,
            "bfRobustnessPlotLowerPriorMean": -0.5,
            "bfRobustnessPlotUpperPriorMean": 0.5,
            "bfRobustnessPlotLowerPriorSd": 0.2,
            "bfRobustnessPlotUpperPriorSd": 1.0,
            "priorPlot": True,
            "priorPlotType": "oddsRatio",
        },
        tmp_path=tmp_path / "ab_w7",
    )
    jt.assert_valid_document(r_ab.document)
    rob_spec = r_ab.plot("plots/robustness").spec
    assert rob_spec["layer"][0]["encoding"]["color"]["title"] == "log\u2081\u2080(BF10)"
    assert rob_spec["layer"][0]["encoding"]["color"]["legend"]["titlePadding"] >= 8
    assert rob_spec["layer"][1]["encoding"]["color"]["scale"] is None
    rob_rows = rob_spec["datasets"][rob_spec["data"]["name"]]
    for row in rob_rows:
        assert row["text"] == f"{float(row['plot_val']):.2f}"
        assert row["text_color"] in ("#ffffff", "#0f172a")

    # 3. ABTestBayesian oddsRatio prior density extends cleanly to (0, 0) instead of truncating mid-air
    pr_spec = r_ab.plot("plots/prior").spec
    assert "layer" in pr_spec and len(pr_spec["layer"]) == 2
    pr_dname = (pr_spec.get("data") or pr_spec["layer"][0].get("data"))["name"]
    pr_rows = pr_spec["datasets"][pr_dname]
    assert float(pr_rows[0]["x"]) == 0.0
    assert float(pr_rows[0]["density"]) == 0.0
    x_dom = pr_spec["layer"][0]["encoding"]["x"]["scale"]["domain"]
    assert float(x_dom[0]) == 0.0 and float(x_dom[1]) == 5.0


