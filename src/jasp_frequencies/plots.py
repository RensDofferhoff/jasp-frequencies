"""Theme-free Vega-Lite v6 plot builders for `jasp_frequencies` via Altair + `jasp_graphs`."""

from __future__ import annotations

import math
from typing import Sequence

import altair as alt
import numpy as np
import polars as pl

import jasp_graphs as jg


def plot_binom_descriptives(
    levels: Sequence[str],
    props: Sequence[float],
    ci_lo: Sequence[float],
    ci_hi: Sequence[float],
    test_value: float,
    var_label: str,
    *,
    ci_level: float = 0.95,
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart:
    """Binomial descriptives plot (proportion + CI error bars + dashed test-value reference line)."""
    ci_pct = int(round(ci_level * 100))
    y_title = f"Proportion ({ci_pct}% CI)"
    x_title = jg.decode_label(str(var_label))
    lvls = [str(l) for l in levels]
    df = pl.DataFrame(
        {
            "level": lvls,
            "prop": [float(v) for v in props],
            "lo": [float(v) for v in ci_lo],
            "hi": [float(v) for v in ci_hi],
        }
    )
    ref_df = pl.DataFrame({"y": [float(test_value)]})
    y_scale = alt.Scale(domain=[0.0, 1.0])
    x_enc = alt.X("level:N", title=x_title, sort=lvls)

    ref_rule = (
        alt.Chart(ref_df)
        .mark_rule(strokeDash=[5, 4], opacity=0.65, strokeWidth=1.2)
        .encode(y=alt.Y("y:Q", title=y_title, scale=y_scale))
    )
    err = (
        alt.Chart(df)
        .mark_errorbar(ticks={"size": 12}, rule={"strokeWidth": 1.5})
        .encode(
            x=x_enc,
            y=alt.Y("lo:Q", title=y_title, scale=y_scale),
            y2="hi:Q",
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=85)
        .encode(
            x=x_enc,
            y=alt.Y("prop:Q", title=y_title, scale=y_scale),
            tooltip=[
                alt.Tooltip("level:N", title=x_title),
                alt.Tooltip("prop:Q", format=".3f", title="Proportion"),
                alt.Tooltip("lo:Q", format=".3f", title=f"{ci_pct}% CI Lower"),
                alt.Tooltip("hi:Q", format=".3f", title=f"{ci_pct}% CI Upper"),
            ],
        )
    )
    return alt.layer(ref_rule, err, pts).properties(width=int(width), height=int(height))


def _summary_header(
    lines: list[str],
    *,
    bf10: float | None,
    hypothesis: jg.Hypothesis,
    show_pizza: bool,
    width: int,
) -> alt.Chart | alt.HConcatChart:
    text_df = pl.DataFrame([{"line": line, "row": idx} for idx, line in enumerate(lines)])
    has_pizza = bool(show_pizza and bf10 is not None and not math.isnan(bf10) and bf10 >= 0.0)
    text_width = max(180, int(width) - 190) if has_pizza else int(width)
    summary = (
        alt.Chart(text_df)
        .mark_text(align="left", baseline="middle", fontSize=11)
        .encode(
            x=alt.value(6),
            y=alt.Y("row:O", axis=None),
            text="line:N",
        )
        .properties(width=text_width, height=max(64, len(lines) * 18))
    )
    if not has_pizza:
        return summary
    assert bf10 is not None
    pizza = jg.bf_pizza(float(bf10), hypothesis=hypothesis, size=76)
    return alt.hconcat(summary, pizza, spacing=12)


def plot_prior_posterior_at(
    x: Sequence[float] | np.ndarray,
    prior_density: Sequence[float] | np.ndarray | None,
    posterior_density: Sequence[float] | np.ndarray,
    *,
    bf10: float | None = None,
    log_bf10: float | None = None,
    null_x: float | None = 0.0,
    prior_at_null: float | None = None,
    posterior_at_null: float | None = None,
    median: float | None = None,
    ci_lower: float | None = None,
    ci_upper: float | None = None,
    ci_level: float = 0.95,
    parameter_label: str = "Population proportion θ",
    hypothesis: jg.Hypothesis = "two-sided",
    bf_type: jg.BFType = "BF10",
    show_pizza: bool = True,
    show_savage_dickey: bool = True,
    show_cri: bool = True,
    median_prefix: str = "median",
    width: int = 480,
    height: int = 320,
) -> alt.LayerChart | alt.VConcatChart:
    """Prior & Posterior density plot with Savage-Dickey dots at `null_x`, CrI bar, and BF pizza wheel."""
    parameter_label = jg.decode_label(parameter_label)
    x_arr = np.asarray(x, dtype=np.float64)
    post_arr = np.asarray(posterior_density, dtype=np.float64)
    has_prior = prior_density is not None and len(prior_density) == len(x_arr)

    if not has_prior:
        main_chart = jg.marginal_posterior(
            x_arr,
            post_arr,
            point_estimate=median if show_cri else None,
            point_label="Posterior Median",
            ci_lower=ci_lower if show_cri else None,
            ci_upper=ci_upper if show_cri else None,
            ci_level=ci_level,
            zero_line=bool(null_x is not None and math.isfinite(null_x)),
            reference_value=float(null_x) if (null_x is not None and math.isfinite(null_x)) else 0.0,
            parameter_label=parameter_label,
            y_label="Density",
            width=int(width),
            height=int(height),
        )
    else:
        prior_arr = np.asarray(prior_density, dtype=np.float64)
        curves_df = pl.DataFrame(
            {
                "x": np.concatenate([x_arr, x_arr]).tolist(),
                "density": np.concatenate([prior_arr, post_arr]).tolist(),
                "curve": ["Prior"] * len(x_arr) + ["Posterior"] * len(x_arr),
            }
        )
        max_y = float(max(np.nanmax(prior_arr), np.nanmax(post_arr), 1e-9))
        curve_dom = ["Posterior", "Prior"]

        has_cri = (
            show_cri
            and ci_lower is not None
            and ci_upper is not None
            and math.isfinite(ci_lower)
            and math.isfinite(ci_upper)
        )
        y_top = max_y * (1.22 if has_cri else 1.10)
        y_scale = alt.Scale(domain=[0.0, y_top])
        x_scale = alt.Scale(zero=False)

        lines = (
            alt.Chart(curves_df)
            .mark_line(strokeWidth=2.0, clip=True)
            .encode(
                x=alt.X("x:Q", title=parameter_label, scale=x_scale),
                y=alt.Y("density:Q", title="Density", scale=y_scale),
                color=alt.Color(
                    "curve:N",
                    title=None,
                    sort=curve_dom,
                    legend=alt.Legend(title=None),
                ),
                strokeDash=alt.StrokeDash(
                    "curve:N",
                    title=None,
                    sort=curve_dom,
                    scale=alt.Scale(domain=["Posterior", "Prior"], range=[[1, 0], [6, 4]]),
                    legend=alt.Legend(title=None),
                ),
                tooltip=[
                    alt.Tooltip("curve:N", title="Distribution"),
                    alt.Tooltip("x:Q", format=".3f", title=parameter_label),
                    alt.Tooltip("density:Q", format=".4f", title="Density"),
                ],
            )
        )
        layers: list[alt.Chart] = [lines]

        if show_savage_dickey and null_x is not None and math.isfinite(null_x):
            p0 = prior_at_null
            q0 = posterior_at_null
            if p0 is None and x_arr.min() <= null_x <= x_arr.max():
                p0 = float(np.interp(null_x, x_arr, prior_arr))
            if q0 is None and x_arr.min() <= null_x <= x_arr.max():
                q0 = float(np.interp(null_x, x_arr, post_arr))
            if p0 is not None and q0 is not None and math.isfinite(p0) and math.isfinite(q0):
                sd_df = pl.DataFrame(
                    [
                        {"x": float(null_x), "density": float(p0), "point": "Prior at H0"},
                        {"x": float(null_x), "density": float(q0), "point": "Posterior at H0"},
                    ]
                )
                sd_pts = (
                    alt.Chart(sd_df)
                    .mark_point(size=75, filled=True, strokeWidth=1.5, clip=True)
                    .encode(
                        x=alt.X("x:Q", title=parameter_label, scale=x_scale),
                        y=alt.Y("density:Q", title="Density", scale=y_scale),
                        shape=alt.Shape("point:N", legend=None),
                        tooltip=[
                            alt.Tooltip("point:N", title="Savage–Dickey"),
                            alt.Tooltip("density:Q", format=".4f", title="Density"),
                        ],
                    )
                )
                layers.append(sd_pts)

        if has_cri:
            assert ci_lower is not None and ci_upper is not None
            bar_y = max_y * 1.12
            ci_pct = int(round(ci_level * 100))
            ci_df = pl.DataFrame([{"lo": float(ci_lower), "hi": float(ci_upper), "y": bar_y}])
            layers.append(
                alt.Chart(ci_df)
                .mark_rule(strokeWidth=2.0, clip=True)
                .encode(
                    x=alt.X("lo:Q", title=parameter_label, scale=x_scale),
                    x2="hi:Q",
                    y=alt.Y("y:Q", title="Density", scale=y_scale),
                )
            )
            ticks_df = pl.DataFrame(
                [
                    {"x": float(ci_lower), "y": bar_y, "label": f"{ci_pct}% CI Lower"},
                    {"x": float(ci_upper), "y": bar_y, "label": f"{ci_pct}% CI Upper"},
                ]
            )
            layers.append(
                alt.Chart(ticks_df)
                .mark_tick(thickness=2.0, size=10, orient="vertical", clip=True)
                .encode(
                    x=alt.X("x:Q", title=parameter_label, scale=x_scale),
                    y=alt.Y("y:Q", title="Density", scale=y_scale),
                    tooltip=["label:N", alt.Tooltip("x:Q", format=".3f", title="Value")],
                )
            )
            if median is not None and math.isfinite(median):
                med_df = pl.DataFrame(
                    [{"x": float(median), "y": bar_y, "label": "Posterior Median"}]
                )
                layers.append(
                    alt.Chart(med_df)
                    .mark_point(filled=True, size=65, clip=True)
                    .encode(
                        x=alt.X("x:Q", title=parameter_label, scale=x_scale),
                        y=alt.Y("y:Q", title="Density", scale=y_scale),
                        tooltip=["label:N", alt.Tooltip("x:Q", format=".3f", title="Median")],
                    )
                )

        main_chart = (
            alt.layer(*layers)
            .resolve_scale(color="shared")
            .resolve_legend(color="shared")
            .properties(width=int(width), height=int(height))
        )

    lines_text: list[str] = []
    if bf10 is not None and not math.isnan(bf10) and bf10 >= 0.0:
        sym = jg.bf_symbol(bf_type, hypothesis)
        lines_text.append(
            f"{sym} = {jg.format_bf_text(bf10, bf_type, log_bf10=log_bf10)}  "
            f"({jg.jeffreys_evidence_label(bf10, hypothesis)})"
        )
        if bf_type == "BF10":
            lines_text.append(
                f"{jg.bf_symbol('BF01', hypothesis)} = "
                f"{jg.format_bf_text(bf10, 'BF01', log_bf10=log_bf10)}"
            )
    if median is not None and math.isfinite(median):
        if ci_lower is not None and ci_upper is not None and math.isfinite(ci_lower) and math.isfinite(ci_upper):
            ci_pct = int(round(ci_level * 100))
            lines_text.append(
                f"{median_prefix} = {median:.3f}, {ci_pct}% CI: [{ci_lower:.3f}, {ci_upper:.3f}]"
            )
        else:
            lines_text.append(f"{median_prefix} = {median:.3f}")

    if not lines_text or not show_pizza:
        return main_chart

    header = _summary_header(
        lines_text, bf10=bf10, hypothesis=hypothesis, show_pizza=show_pizza, width=width
    )
    return alt.vconcat(header, main_chart, spacing=6).resolve_scale(
        color="independent", shape="independent", strokeDash="independent"
    )


def plot_category_bars(
    categories: Sequence[str],
    values: Sequence[float],
    *,
    ci_lower: Sequence[float] | None = None,
    ci_upper: Sequence[float] | None = None,
    totals: Sequence[float] | None = None,
    x_label: str = "Factor",
    y_label: str = "Observed Counts",
    ci_level: float = 0.95,
    width: int = 460,
    height: int = 300,
) -> alt.Chart | alt.LayerChart:
    """Horizontal categorical bar chart with optional CI whiskers or stacked remaining capacity."""
    cats = [str(c) for c in categories]
    vals = [float(v) for v in values]
    x_title = jg.decode_label(x_label)
    y_title = jg.decode_label(y_label)

    if totals is not None and len(totals) == len(vals):
        tot_f = [float(t) for t in totals]
        rem = [max(0.0, t - v) for t, v in zip(tot_f, vals)]
        df = pl.DataFrame(
            {
                "category": cats + cats,
                "part": ["Successes"] * len(cats) + ["Remaining"] * len(cats),
                "val": vals + rem,
                "total": tot_f + tot_f,
            }
        )
        return (
            alt.Chart(df)
            .mark_bar()
            .encode(
                y=alt.Y("category:N", title=x_title, sort=cats),
                x=alt.X("val:Q", title=y_title, stack="zero"),
                color=alt.Color("part:N", title=None, sort=["Successes", "Remaining"]),
                tooltip=[
                    alt.Tooltip("category:N", title=x_title),
                    alt.Tooltip("part:N", title="Category"),
                    alt.Tooltip("val:Q", format=".3f", title="Count"),
                    alt.Tooltip("total:Q", format=".0f", title="Sample Size"),
                ],
            )
            .properties(width=int(width), height=int(height))
        )

    has_err = ci_lower is not None and ci_upper is not None
    data: dict[str, list[object]] = {"category": cats, "val": vals}
    y_enc = alt.Y("category:N", title=x_title, sort=cats)
    x_scale = alt.Scale(zero=True)
    tt: list[alt.Tooltip] = [
        alt.Tooltip("category:N", title=x_title),
        alt.Tooltip("val:Q", format=".3f", title=y_title),
    ]
    if has_err:
        assert ci_lower is not None and ci_upper is not None
        lo_clean = [float(l) if math.isfinite(float(l)) else v for l, v in zip(ci_lower, vals)]
        hi_clean = [float(h) if math.isfinite(float(h)) else v for h, v in zip(ci_upper, vals)]
        data["ci_lo"] = lo_clean
        data["ci_hi"] = hi_clean
        ci_pct = int(round(ci_level * 100))
        tt.extend(
            [
                alt.Tooltip("ci_lo:Q", format=".3f", title=f"{ci_pct}% CI Lower"),
                alt.Tooltip("ci_hi:Q", format=".3f", title=f"{ci_pct}% CI Upper"),
            ]
        )

    df = pl.DataFrame(data)
    bars = (
        alt.Chart(df)
        .mark_bar(opacity=0.85)
        .encode(
            y=y_enc,
            x=alt.X("val:Q", title=y_title, scale=x_scale),
            tooltip=tt,
        )
    )
    if not has_err:
        return bars.properties(width=int(width), height=int(height))

    err = (
        alt.Chart(df)
        .mark_errorbar(ticks={"size": 12}, rule={"strokeWidth": 1.5})
        .encode(
            y=y_enc,
            x=alt.X("ci_lo:Q", title=y_title, scale=x_scale),
            x2="ci_hi:Q",
        )
    )
    return alt.layer(bars, err).properties(width=int(width), height=int(height))


def plot_sequential_probs(
    step: Sequence[int | float],
    prob: Sequence[float],
    model: Sequence[str],
    *,
    x_title: str = "n",
    y_title: str = "Posterior Probability",
    legend_title: str = "Model",
    width: int = 480,
    height: int = 300,
) -> alt.LayerChart:
    """Multi-series sequential posterior probability plot."""
    df = pl.DataFrame(
        {
            "step": [float(s) for s in step],
            "prob": [float(p) for p in prob],
            "model": [str(m) for m in model],
        }
    )
    mod_ord = list(dict.fromkeys(str(m) for m in model))
    col_enc = alt.Color(
        "model:N",
        title=legend_title,
        sort=mod_ord,
        legend=alt.Legend(title=legend_title),
    )
    y_scale = alt.Scale(domain=[0.0, 1.0])

    lines = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("step:Q", title=x_title),
            y=alt.Y("prob:Q", title=y_title, scale=y_scale),
            color=col_enc,
        )
    )
    pts = (
        alt.Chart(df)
        .mark_point(filled=True, size=55)
        .encode(
            x=alt.X("step:Q", title=x_title),
            y=alt.Y("prob:Q", title=y_title, scale=y_scale),
            color=col_enc,
            tooltip=[
                alt.Tooltip("model:N", title=legend_title),
                alt.Tooltip("step:Q", title=x_title),
                alt.Tooltip("prob:Q", format=".3f", title=y_title),
            ],
        )
    )
    return (
        alt.layer(lines, pts)
        .resolve_scale(color="shared")
        .resolve_legend(color="shared")
        .properties(width=int(width), height=int(height))
    )


def plot_single_density(
    x: Sequence[float] | np.ndarray,
    density: Sequence[float] | np.ndarray,
    x_label: str,
    *,
    curve_label: str = "Posterior",
    median: float | None = None,
    ci_lower: float | None = None,
    ci_upper: float | None = None,
    ci_level: float = 0.95,
    width: int = 440,
    height: int = 280,
) -> alt.Chart | alt.LayerChart:
    """Single-curve density plot with optional median & credible interval whisker."""
    x_title = jg.decode_label(x_label)
    x_arr = np.asarray(x, dtype=np.float64)
    d_arr = np.asarray(density, dtype=np.float64)
    df = pl.DataFrame({"x": x_arr.tolist(), "density": d_arr.tolist()})

    max_y = float(max(np.nanmax(d_arr), 1e-9))
    has_cri = (
        ci_lower is not None
        and ci_upper is not None
        and math.isfinite(ci_lower)
        and math.isfinite(ci_upper)
    )
    y_top = max_y * (1.22 if has_cri else 1.10)
    y_scale = alt.Scale(domain=[0.0, y_top])
    x_scale = alt.Scale(zero=False)

    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("density:Q", title="Density", scale=y_scale),
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title=x_title),
                alt.Tooltip("density:Q", format=".4f", title=f"{curve_label} Density"),
            ],
        )
    )
    if not has_cri:
        return line.properties(width=int(width), height=int(height))

    assert ci_lower is not None and ci_upper is not None
    layers: list[alt.Chart] = [line]
    bar_y = max_y * 1.12
    ci_pct = int(round(ci_level * 100))
    ci_df = pl.DataFrame([{"lo": float(ci_lower), "hi": float(ci_upper), "y": bar_y}])
    layers.append(
        alt.Chart(ci_df)
        .mark_rule(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("lo:Q", title=x_title, scale=x_scale),
            x2="hi:Q",
            y=alt.Y("y:Q", title="Density", scale=y_scale),
        )
    )
    ticks_df = pl.DataFrame(
        [
            {"x": float(ci_lower), "y": bar_y, "label": f"{ci_pct}% CI Lower"},
            {"x": float(ci_upper), "y": bar_y, "label": f"{ci_pct}% CI Upper"},
        ]
    )
    layers.append(
        alt.Chart(ticks_df)
        .mark_tick(thickness=2.0, size=10, orient="vertical", clip=True)
        .encode(
            x=alt.X("x:Q", title=x_title, scale=x_scale),
            y=alt.Y("y:Q", title="Density", scale=y_scale),
            tooltip=["label:N", alt.Tooltip("x:Q", format=".3f", title="Value")],
        )
    )
    if median is not None and math.isfinite(median):
        med_df = pl.DataFrame(
            [{"x": float(median), "y": bar_y, "label": "Posterior Median"}]
        )
        layers.append(
            alt.Chart(med_df)
            .mark_point(filled=True, size=65, clip=True)
            .encode(
                x=alt.X("x:Q", title=x_title, scale=x_scale),
                y=alt.Y("y:Q", title="Density", scale=y_scale),
                tooltip=["label:N", alt.Tooltip("x:Q", format=".3f", title="Median")],
            )
        )
    return alt.layer(*layers).properties(width=int(width), height=int(height))


def plot_ab_robustness_heatmap(
    mu_vals: Sequence[float],
    sigma_vals: Sequence[float],
    log_bf_vals: Sequence[float],
    *,
    bf_label: str = "BF10",
    width: int = 480,
    height: int = 320,
) -> alt.Chart | alt.LayerChart:
    """2D Bayesian A/B Test robustness heatmap with consistent `log10(BF)` color and cell semantics.

    Both tile fill colors and cell annotations report `log10(BF)` directly (centered at 0 = BF 1),
    eliminating legend-vs-cell unit ambiguity while showing both `log10(BF)` and raw `BF` in
    tooltips, with WCAG-calibrated dynamic `#ffffff`/`#0f172a` text colors for Light & Dark modes.
    """
    mu_u = sorted({round(float(m), 6) for m in mu_vals})
    sg_u = sorted({round(float(s), 6) for s in sigma_vals}, reverse=True)
    if not mu_u or not sg_u:
        raise ValueError("Robustness heatmap requires non-empty mu and sigma grids.")

    def _fmt_ticks(vals: list[float]) -> list[str]:
        cand = [f"{v:.2f}" for v in vals]
        if len(set(cand)) == len(vals):
            return cand
        return [f"{v:.3g}" for v in vals]

    mu_labels = _fmt_ticks(mu_u)
    sg_labels = _fmt_ticks(sg_u)
    mu_idx = {v: i for i, v in enumerate(mu_u)}
    sg_idx = {v: i for i, v in enumerate(sg_u)}

    inv_ln10 = 1.0 / math.log(10.0)
    log10_mat = np.full((len(sg_u), len(mu_u)), np.nan, dtype=np.float64)
    bf_mat = np.full((len(sg_u), len(mu_u)), np.nan, dtype=np.float64)
    for m_raw, s_raw, lbf_raw in zip(mu_vals, sigma_vals, log_bf_vals):
        mi = mu_idx.get(round(float(m_raw), 6))
        si = sg_idx.get(round(float(s_raw), 6))
        lv = float(lbf_raw)
        if mi is not None and si is not None and math.isfinite(lv):
            log10_mat[si, mi] = lv * inv_ln10
            bf_mat[si, mi] = math.exp(max(-700.0, min(700.0, lv)))

    fin = log10_mat[np.isfinite(log10_mat)]
    if fin.size > 0:
        d_lo, d_hi = float(fin.min()), float(fin.max())
    else:
        d_lo, d_hi = -1.0, 1.0

    scale_kw: dict[str, object] = {"scheme": "redblue"}
    eff_mid: float | None = None
    if fin.size > 0 and d_lo < 0.0 < d_hi:
        scale_kw["domainMid"] = 0.0
        eff_mid = 0.0

    def _tile_text_color(pv: float) -> str:
        span = d_hi - d_lo
        if not math.isfinite(pv) or span <= 0.0:
            return "#0f172a"
        if eff_mid is not None:
            half = max(abs(d_hi - eff_mid), abs(eff_mid - d_lo), 1e-12)
            # In d3 redblue, red darkens faster than blue; calibrate cutoffs for >= 4.5:1 WCAG contrast
            if pv < eff_mid:
                return "#ffffff" if (eff_mid - pv) / half >= 0.58 else "#0f172a"
            return "#ffffff" if (pv - eff_mid) / half >= 0.72 else "#0f172a"
        rel = (pv - d_lo) / span
        return "#ffffff" if rel >= 0.65 else "#0f172a"

    bf_lbl = jg.decode_label(str(bf_label))
    c_title = f"log\u2081\u2080({bf_lbl})"
    rows: list[dict[str, object]] = []
    for ri, r_lbl in enumerate(sg_labels):
        for ci, c_lbl in enumerate(mu_labels):
            pv = float(log10_mat[ri, ci])
            bv = float(bf_mat[ri, ci])
            if math.isfinite(pv):
                rows.append(
                    {
                        "row": r_lbl,
                        "col": c_lbl,
                        "plot_val": pv,
                        "bf_val": bv if math.isfinite(bv) else None,
                        "text": f"{pv:.2f}",
                        "text_color": _tile_text_color(pv),
                    }
                )
            else:
                rows.append(
                    {
                        "row": r_lbl,
                        "col": c_lbl,
                        "plot_val": None,
                        "bf_val": None,
                        "text": "",
                        "text_color": "#0f172a",
                    }
                )

    df = pl.DataFrame(rows)
    x_enc = alt.X("col:N", title="Prior mean \u03bc\u03c8", sort=mu_labels)
    y_enc = alt.Y("row:N", title="Prior SD \u03c3\u03c8", sort=sg_labels)

    tiles = (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=x_enc,
            y=y_enc,
            color=alt.Color(
                "plot_val:Q",
                title=c_title,
                scale=alt.Scale(**scale_kw),
                legend=alt.Legend(title=c_title, titlePadding=10),
            ),
            tooltip=[
                alt.Tooltip("row:N", title="Prior SD \u03c3\u03c8"),
                alt.Tooltip("col:N", title="Prior mean \u03bc\u03c8"),
                alt.Tooltip("plot_val:Q", format=".2f", title=c_title),
                alt.Tooltip("bf_val:Q", format=".2f", title=bf_lbl),
            ],
        )
    )
    if len(sg_u) > 10 or len(mu_u) > 10:
        return tiles.properties(width=int(width), height=int(height))

    labels = (
        alt.Chart(df)
        .mark_text(baseline="middle", fontSize=11, fontWeight="bold")
        .encode(
            x=x_enc,
            y=y_enc,
            text="text:N",
            color=alt.Color("text_color:N", scale=None, legend=None),
        )
    )
    return (
        alt.layer(tiles, labels)
        .resolve_scale(color="independent")
        .properties(width=int(width), height=int(height))
    )


def plot_ab_prior_density(
    x: Sequence[float] | np.ndarray,
    density: Sequence[float] | np.ndarray,
    *,
    x_label: str = "Odds Ratio",
    x_domain: tuple[float, float] | None = None,
    width: int = 480,
    height: int = 300,
) -> alt.LayerChart:
    """Theme-free Vega-Lite v6 shaded prior density curve extending cleanly across `x_domain`."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(density, dtype=np.float64)
    ok = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[ok]
    y_arr = y_arr[ok]
    y_max = float(np.max(y_arr)) if y_arr.size else 1.0
    x_lbl = jg.decode_label(str(x_label))
    x_scale = (
        alt.Scale(domain=[float(x_domain[0]), float(x_domain[1])], nice=False, zero=False)
        if x_domain is not None
        else alt.Scale(zero=False)
    )
    y_scale = alt.Scale(domain=[0.0, max(y_max * 1.10, 1e-9)])
    df = pl.DataFrame({"x": x_arr.tolist(), "density": y_arr.tolist()})
    area = (
        alt.Chart(df)
        .mark_area(opacity=0.22, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_lbl, scale=x_scale),
            y=alt.Y("density:Q", title="Density", scale=y_scale),
        )
    )
    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0, clip=True)
        .encode(
            x=alt.X("x:Q", title=x_lbl, scale=x_scale),
            y=alt.Y("density:Q", title="Density", scale=y_scale),
            tooltip=[
                alt.Tooltip("x:Q", format=".3f", title=x_lbl),
                alt.Tooltip("density:Q", format=".4f", title="Prior Density"),
            ],
        )
    )
    return alt.layer(area, line).properties(width=int(width), height=int(height))
