"""Targeted Wave 1B regression tests for `jasp-frequencies` (P0/P1/P2 fixes)."""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl
import pytest

import jasp
import jasp.testing as jt
from jasp_frequencies.abtest import ab_test_bayesian
from jasp_frequencies.binomial import binomial_test
from jasp_frequencies.contingency import contingency_tables, contingency_tables_bayesian
from jasp_frequencies.informed import _compute_steps, informed_multinomial_test_bayesian
from jasp_frequencies.loglinear import regression_log_linear
from jasp_frequencies.multinomial import multinomial_test


def _node(doc: jasp.Document, nid: str):
    return next(n for n in doc.nodes if n.id == nid)


def test_freq_p0_1_preserves_enum_and_numeric_factor_order(tmp_path: Path) -> None:
    """Freq-Py-P0-1: Preserve Arrow `pl.Enum` order (['Zebra','Alpha'] and ['1','2','10']) across analyses."""
    prio_lvls = ["Zebra", "Alpha"]
    score_lvls = ["1", "2", "10"]
    # Strong positive association in canonical order: Zebra -> 1, Alpha -> 10
    prios = (
        ["Zebra"] * 18
        + ["Zebra"] * 4
        + ["Zebra"] * 2
        + ["Alpha"] * 2
        + ["Alpha"] * 5
        + ["Alpha"] * 19
    )
    scores = (
        ["1"] * 18
        + ["2"] * 4
        + ["10"] * 2
        + ["1"] * 2
        + ["2"] * 5
        + ["10"] * 19
    )
    resp = ["0"] * 20 + ["1"] * 4 + ["0"] * 3 + ["1"] * 23

    df = pl.DataFrame(
        {
            "prio": pl.Series("prio", prios, dtype=pl.Enum(prio_lvls)),
            "score": pl.Series("score", scores, dtype=pl.Enum(score_lvls)),
            "score_int": pl.Series("score_int", [int(s) for s in scores], dtype=pl.Int64),
            "resp": pl.Series("resp", resp, dtype=pl.Enum(["0", "1"])),
        }
    )
    ds = jasp.Dataset.from_polars(df, tmp_path / "freq_enum.arrow")

    # 1. ContingencyTables: preserves ['Zebra', 'Alpha'] & ['1', '2', '10'] -> positive Gamma / Tau-b / Somers' d
    r_ct = jasp.run_analysis(
        contingency_tables,
        ds,
        {
            "rows": ["prio"],
            "columns": ["score", "score_int"],
            "gamma": True,
            "kendallsTauB": True,
            "somersD": True,
            "byIntervalEta": True,
        },
    )
    jt.assert_valid_document(r_ct.document)
    main_enum = _node(r_ct.document, "main_1_prio_score")
    assert [c.label for c in main_enum.columns if c.label in ("1", "2", "10")] == ["1", "2", "10"]
    first_col = main_enum.columns[0].key
    row_labels = [r[first_col] for r in main_enum.rows if r[first_col] in ("Zebra", "Alpha")]
    assert row_labels == ["Zebra", "Alpha"]

    # Enum ['1','2','10'] and integer [1,2,10] must produce IDENTICAL positive ordinal stats!
    g_enum = _node(r_ct.document, "gamma_1_prio_score").rows[0]["gamma"]
    g_int = _node(r_ct.document, "gamma_2_prio_score_int").rows[0]["gamma"]
    assert g_enum > 0.7
    assert g_enum == pytest.approx(g_int, rel=1e-12)

    tb_enum = _node(r_ct.document, "kendall_1_prio_score").rows[0]["value"]
    tb_int = _node(r_ct.document, "kendall_2_prio_score_int").rows[0]["value"]
    assert tb_enum > 0.5
    assert tb_enum == pytest.approx(tb_int, rel=1e-12)

    eta_enum = _node(r_ct.document, "eta_1_prio_score").rows[1]["value"]
    eta_int = _node(r_ct.document, "eta_2_prio_score_int").rows[1]["value"]
    assert eta_enum == pytest.approx(eta_int, rel=1e-12)

    # 2. BinomialTest preserves Enum order ['Zebra', 'Alpha']
    r_bin = jasp.run_analysis(binomial_test, ds, {"variables": ["prio"]})
    assert [r["level"] for r in _node(r_bin.document, "binomial").rows] == ["Zebra", "Alpha"]

    # 3. MultinomialTest preserves Enum order ['1', '2', '10']
    r_mul = jasp.run_analysis(multinomial_test, ds, {"factor": "score", "descriptivesTable": True})
    desc_m = _node(r_mul.document, "descriptives")
    lvl_k = desc_m.columns[0].key
    assert [r[lvl_k] for r in desc_m.rows] == ["1", "2", "10"]

    # 4. RegressionLogLinear preserves Enum order
    r_ll = jasp.run_analysis(
        regression_log_linear,
        ds,
        {"factors": ["prio", "score"], "regressionCoefficientsEstimates": True},
    )
    jt.assert_valid_document(r_ll.document)
    # First level of prio is Zebra (dropped as reference in treatment/sum contrasts -> Alpha is non-ref)
    coef_names = [r["name"] for r in _node(r_ll.document, "coefficients").rows]
    assert any("Alpha" in nm for nm in coef_names)


def test_freq_p1_1_informed_sequential_step_grid(tmp_path: Path) -> None:
    """Freq-Py-P1-1: `_compute_steps` matches Classic R `unique(round(c(seq.int(0, N, length.out=k), N)))[-1]`."""
    assert _compute_steps(80, 4) == [27, 53, 80]
    assert _compute_steps(100, 3) == [50, 100]
    assert _compute_steps(10, 1) == [10]
    assert _compute_steps(5, 0) == [1, 2, 3, 4, 5]
    assert _compute_steps(0, 4) == []

    # End-to-end sequential plot uses [0, 27, 53, 80] without spurious n=1 point
    vals = (["A"] * 10 + ["B"] * 18 + ["C"] * 24 + ["D"] * 28)
    df = pl.DataFrame({"cat": pl.Series("cat", vals, dtype=pl.Enum(["A", "B", "C", "D"]))})
    ds = jasp.Dataset.from_polars(df, tmp_path / "inf_seq.arrow")
    res = jasp.run_analysis(
        informed_multinomial_test_bayesian,
        ds,
        {
            "factor": "cat",
            "models": [{"modelName": "Model 1", "syntax": "A < B < C < D"}],
            "mcmcSamples": 150,
            "mcmcBurnin": 50,
            "bridgeSamples": 100,
            "sequentialAnalysisPlot": True,
            "sequentialAnalysisPlotType": "bayesFactor",
            "sequentialAnalysisNumberOfSteps": 4,
            "setSeed": True,
            "seed": 42,
        },
    )
    jt.assert_valid_document(res.document)
    seq_plot = next(n for n in res.document.nodes if n.id.startswith("plots/sequential_"))
    ns_found = [
        sorted({r["n"] for r in rows if isinstance(r, dict) and "n" in r})
        for rows in seq_plot.spec.get("datasets", {}).values()
    ]
    ns_found = [x for x in ns_found if x]
    assert [0, 27, 53, 80] in ns_found


def test_freq_p2_cmh_nonunit_or_footnote_and_ab_log_heatmap(tmp_path: Path) -> None:
    """Freq-Py-P2-1/2: Non-unit CMH null OR, '2 × 2' footnote, and log10 auto-contrast AB robustness heatmap."""
    # Stratified 2x2 table with sample common OR ~ 4.0 across two strata
    rows_g: list[str] = []
    cols_g: list[str] = []
    lays_g: list[str] = []
    cnts_g: list[int] = []
    for lay, (a, b, c, d) in [("L1", (20, 10, 10, 20)), ("L2", (24, 12, 12, 24))]:
        for rv, cv, cnt in [("R1", "C1", a), ("R1", "C2", b), ("R2", "C1", c), ("R2", "C2", d)]:
            rows_g.append(rv)
            cols_g.append(cv)
            lays_g.append(lay)
            cnts_g.append(cnt)

    df_cmh = pl.DataFrame({"r": rows_g, "c": cols_g, "lay": lays_g, "cnt": cnts_g})
    ds_cmh = jasp.Dataset.from_polars(df_cmh, tmp_path / "cmh.arrow")

    r_or1 = jasp.run_analysis(
        contingency_tables,
        ds_cmh,
        {
            "rows": ["r"],
            "columns": ["c"],
            "counts": "cnt",
            "layers": [{"name": "Layer 1", "variables": ["lay"]}],
            "cochranAndMantel": True,
            "testOddsRatioEquals": 1.0,
        },
    )
    r_or4 = jasp.run_analysis(
        contingency_tables,
        ds_cmh,
        {
            "rows": ["r"],
            "columns": ["c"],
            "counts": "cnt",
            "layers": [{"name": "Layer 1", "variables": ["lay"]}],
            "cochranAndMantel": True,
            "testOddsRatioEquals": 4.0,
        },
    )
    mh1 = _node(r_or1.document, "mantel_1_r_c")
    mh4 = _node(r_or4.document, "mantel_1_r_c")
    # At H0: OR = 1, strong evidence against H0; at H0: OR = 4 (matching sample OR = 4), chi2 ~ 0 & p ~ 1!
    assert mh1.rows[0]["value"] > 10.0 and mh1.rows[0]["p"] < 0.01
    assert mh4.rows[0]["value"] < 0.25 and mh4.rows[0]["p"] > 0.6
    assert any("4" in fn.text for fn in mh4.footnotes)

    # Non-2x2 Bayesian CT footnote uses '2 × 2' multiplication sign
    df_3x2 = pl.DataFrame(
        {
            "r": ["A", "A", "B", "B", "C", "C"],
            "c": ["X", "Y", "X", "Y", "X", "Y"],
            "cnt": [10, 5, 8, 12, 6, 9],
        }
    )
    r_bct = jasp.run_analysis(
        contingency_tables_bayesian,
        jasp.Dataset.from_polars(df_3x2, tmp_path / "bct3x2.arrow"),
        {"rows": ["r"], "columns": ["c"], "counts": "cnt", "samplingModel": "hypergeometric"},
    )
    bf_tbl = _node(r_bct.document, "bf_1_r_c")
    assert any("2 × 2" in fn.text for fn in bf_tbl.footnotes)
    assert not any("2 x 2" in fn.text for fn in bf_tbl.footnotes)

    # AB Test robustness heatmap uses jg.heatmap(log_scale=True, auto_text_color=True) with .2f ticks
    df_ab = pl.DataFrame({"y1": [16], "n1": [70], "y2": [31], "n2": [70]})
    r_ab = jasp.run_analysis(
        ab_test_bayesian,
        jasp.Dataset.from_polars(df_ab, tmp_path / "ab.arrow"),
        {
            "y1": "y1",
            "n1": "n1",
            "y2": "y2",
            "n2": "n2",
            "bfRobustnessPlot": True,
            "bfRobustnessPlotStepsPriorMean": 3,
            "bfRobustnessPlotStepsPriorSd": 3,
            "bfRobustnessPlotLowerPriorMean": -0.5,
            "bfRobustnessPlotUpperPriorMean": 0.5,
            "bfRobustnessPlotLowerPriorSd": 0.5,
            "bfRobustnessPlotUpperPriorSd": 1.5,
        },
    )
    jt.assert_valid_document(r_ab.document)
    rob_spec = _node(r_ab.document, "plots/robustness").spec
    assert "layer" in rob_spec and len(rob_spec["layer"]) == 2
    assert "log₁₀(" in rob_spec["layer"][0]["encoding"]["color"]["title"]
    assert rob_spec["layer"][0]["encoding"]["x"]["sort"] == ["-0.50", "0.00", "0.50"]
    assert rob_spec["layer"][0]["encoding"]["y"]["sort"] == ["1.50", "1.00", "0.50"]


def test_binomial_declarative_max_levels_constraint(tmp_path: Path) -> None:
    """BinomialTest allows filtered >50-declared Enum with <=50 observed levels, rejects >50 observed levels."""
    enum60 = pl.Enum([f"L{i}" for i in range(60)])
    df_ok = pl.DataFrame(
        {"cat": pl.Series("cat", ["L5", "L5", "L5", "L10", "L10"], dtype=enum60)}
    )
    res = jasp.run_analysis(
        binomial_test,
        jasp.Dataset.from_polars(df_ok, tmp_path / "binom_ok.arrow"),
        {"variables": ["cat"]},
    )
    assert res.document.status == "complete"

    df_51 = pl.DataFrame({"cat": [f"L{i}" for i in range(51)]})
    with pytest.raises(jasp.OptionValidationError) as exc_max:
        jasp.run_analysis(
            binomial_test,
            jasp.Dataset.from_polars(df_51, tmp_path / "binom_51.arrow"),
            {"variables": ["cat"]},
        )
    assert exc_max.value.errors[0].option == "variables"
    assert exc_max.value.errors[0].code == "max_levels"
