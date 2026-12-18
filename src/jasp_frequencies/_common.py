"""Shared helpers, QML option unwrapping, defensive Polars/Arrow coercion, and stats utilities for `jasp_frequencies`."""

from __future__ import annotations

import ast
import math
import re
from typing import Any, Literal, Sequence

import numpy as np
import polars as pl

import jasp
import jasp_graphs as jg

AlternativeQML = Literal["twoSided", "greater", "less"]
_CLEAN_ID_RE = re.compile(r"[^A-Za-z0-9_\-]+")


def import_jaspbayes() -> Any:
    try:
        import jaspbayes_rs as jb  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "jaspbayes_rs is required for Bayesian Frequencies analyses."
        ) from exc
    return jb


def unwrap_qml(val: Any) -> Any:
    """Unwrap JASP QML payload dictionaries like `{'value': ..., 'types': ...}`."""
    if isinstance(val, dict) and "value" in val and (
        "types" in val or "optionKey" in val or len(val) <= 3
    ):
        return val["value"]
    return val


def coerce_str_list(val: Any) -> list[str]:
    v = unwrap_qml(val)
    if v is None:
        return []
    if isinstance(v, str):
        return [v] if v else []
    if isinstance(v, (list, tuple)):
        out: list[str] = []
        for item in v:
            u = unwrap_qml(item)
            if isinstance(u, str) and u:
                out.append(u)
        return out
    return []


def coerce_single_str(val: Any) -> str:
    v = unwrap_qml(val)
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return str(unwrap_qml(v[0])) if v else ""
    return str(v)


def normalize_ci_level(val: Any) -> float:
    if isinstance(val, bool):
        return 0.95
    if isinstance(val, (int, float)):
        fv = float(val)
        if 1.0 < fv <= 100.0:
            return fv / 100.0
        return fv
    return float(val)


def to_jg_hypothesis(alternative: str) -> jg.Hypothesis:
    if alternative == "greater":
        return "greater"
    if alternative == "less":
        return "less"
    return "two-sided"


def to_scipy_alternative(alternative: str) -> Literal["two-sided", "greater", "less"]:
    if alternative == "greater":
        return "greater"
    if alternative == "less":
        return "less"
    return "two-sided"


def clean_id(text: str) -> str:
    out = _CLEAN_ID_RE.sub("_", str(text)).strip("_")
    return out if out else "item"


def make_footnotes(texts: Sequence[str | None]) -> list[jasp.Footnote]:
    clean = [str(t).strip() for t in texts if t is not None and str(t).strip()]
    return [jasp.Footnote(id=f"fn{i}", text=t) for i, t in enumerate(clean, start=1)]


def vovk_sellke_mpr(p: float) -> float:
    """Vovk-Sellke Maximum p-Ratio: 1 / (-e * p * ln(p)) for p < 1/e, else 1.0."""
    if not math.isfinite(p) or p < 0.0:
        return float("nan")
    if p == 0.0:
        return float("inf")
    inv_e = 1.0 / math.e
    if p >= inv_e:
        return 1.0
    return 1.0 / (-math.e * p * math.log(p))


def safe_exp(x: float) -> float:
    if math.isnan(x):
        return float("nan")
    if x > 709.78:
        return float("inf")
    if x < -745.0:
        return 0.0
    return math.exp(x)


def recode_bf(
    bf10: float, bf_type: jg.BFType = "BF10", *, log_bf10: float | None = None
) -> float:
    if math.isnan(bf10) or bf10 < 0.0:
        if log_bf10 is not None and math.isfinite(log_bf10):
            bf10 = math.exp(log_bf10) if log_bf10 < 709.0 else float("inf")
        else:
            return float("nan")
    if bf_type == "LogBF10":
        if log_bf10 is not None and not math.isnan(log_bf10):
            return float(log_bf10)
        if math.isinf(bf10):
            return float("inf")
        if bf10 == 0.0:
            return float("-inf")
        return math.log(bf10)
    if bf_type == "BF01":
        if log_bf10 is not None and math.isfinite(log_bf10):
            if -log_bf10 > 709.0:
                return float("inf")
            if -log_bf10 < -745.0:
                return 0.0
            return math.exp(-log_bf10)
        if math.isinf(bf10):
            return 0.0
        if bf10 == 0.0:
            return float("inf")
        return 1.0 / bf10
    return float(bf10)


def bf_col_label(bf_type: jg.BFType = "BF10", alternative: str = "twoSided") -> str:
    return jg.bf_symbol(bf_type, to_jg_hypothesis(alternative))


_ALLOWED_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "abs": abs,
}
_ALLOWED_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_math_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _ALLOWED_CONSTS:
        return _ALLOWED_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp):
        val = _eval_math_ast(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError("Unsupported unary operator")
    if isinstance(node, ast.BinOp):
        left = _eval_math_ast(node.left)
        right = _eval_math_ast(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            return left**right
        raise ValueError("Unsupported binary operator")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
        if len(node.args) != 1 or node.keywords:
            raise ValueError("Function requires exactly 1 positional argument")
        return float(_ALLOWED_FUNCS[node.func.id](_eval_math_ast(node.args[0])))
    raise ValueError("Unsupported expression")


def parse_formula_num(val: Any, default: float = float("nan"), name: str = "value") -> float:
    """Safely parse a numeric or QML FormulaField expression (e.g. `'1/2'`, `'sqrt(2)'`)."""
    v = unwrap_qml(val)
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        if not v:
            return default
        v = unwrap_qml(v[0])
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Invalid numeric value for '{name}'.")
        return fv
    s = str(v).strip()
    if not s:
        return default
    try:
        fv = float(s)
        if not math.isfinite(fv):
            raise ValueError(f"Invalid numeric value for '{name}': '{s}'")
        return fv
    except ValueError:
        pass

    expr_src = s.replace("^", "**")
    try:
        tree = ast.parse(expr_src, mode="eval")
        res = float(_eval_math_ast(tree))
    except Exception as exc:
        raise ValueError(f"Invalid expression for '{name}': '{s}'") from exc
    if not math.isfinite(res):
        raise ValueError(f"Expression for '{name}' must evaluate to a finite number: '{s}'")
    return res


def raw_formula_str(val: Any, parsed_num: float) -> str:
    v = unwrap_qml(val)
    if isinstance(v, str) and v.strip():
        return v.strip()
    if math.isfinite(parsed_num) and parsed_num == int(parsed_num):
        return str(int(parsed_num))
    return f"{parsed_num:g}"


def series_to_numeric(series: pl.Series) -> np.ndarray:
    """Defensively convert a Polars Series (including Categorical/Enum/String) to float64."""
    if series.dtype in (
        pl.Float32,
        pl.Float64,
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.Boolean,
    ):
        return series.cast(pl.Float64).fill_null(float("nan")).to_numpy()

    out = np.full(len(series), np.nan, dtype=np.float64)
    str_vals = series.cast(pl.String).to_list()
    for idx, raw in enumerate(str_vals):
        if raw is None:
            continue
        s = str(raw).strip()
        if not s or s.lower() in {"na", "nan", "null", "none"}:
            continue
        try:
            out[idx] = float(s)
        except ValueError:
            out[idx] = np.nan
    return out


def series_to_factor_labels(series: pl.Series) -> list[str | None]:
    """Convert any Polars Series into clean string factor labels (preserving None for nulls)."""
    if series.dtype in (
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
    ):
        return [None if v is None else str(int(v)) for v in series.to_list()]

    if series.dtype in (pl.Float32, pl.Float64):
        vals = series.cast(pl.Float64).to_list()
        finite_vals = [v for v in vals if v is not None and math.isfinite(v)]
        all_int = all(v == int(v) for v in finite_vals)
        out: list[str | None] = []
        for v in vals:
            if v is None or not math.isfinite(v):
                out.append(None)
            elif all_int:
                out.append(str(int(v)))
            else:
                out.append(f"{v:g}")
        return out

    if series.dtype == pl.Boolean:
        return [None if v is None else ("TRUE" if v else "FALSE") for v in series.to_list()]

    return [None if v is None else str(v) for v in series.cast(pl.String).to_list()]


def is_numeric_dtype(dtype: pl.DataType) -> bool:
    """Return True if a Polars dtype represents numbers (matching R numeric factor level ordering)."""
    return dtype in (
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.Float32,
        pl.Float64,
    )


def series_factor_levels(series: pl.Series, *, observed_only: bool = True) -> list[str]:
    """Return canonical JASP factor level order aligned with `series_to_factor_labels`.

    Preserves Arrow `pl.Enum` dictionary order (e.g. `['Zebra', 'Alpha']` or `['1', '2', '10']`)
    BEFORE any cast to `pl.String`, sorts numeric columns numerically (including integer-valued
    floats formatted without `.0`), and orders booleans as `['FALSE', 'TRUE']`.
    """
    if isinstance(series.dtype, pl.Enum):
        return jasp.factor_levels(series, observed_only=observed_only)
    if is_numeric_dtype(series.dtype):
        return sorted_levels(series_to_factor_labels(series), numeric=True)
    if series.dtype == pl.Boolean:
        uniq = {v for v in series_to_factor_labels(series) if v is not None}
        return [v for v in ("FALSE", "TRUE") if v in uniq]
    return jasp.factor_levels(series, observed_only=observed_only)


def sorted_levels(
    labels: Sequence[str | None],
    *,
    numeric: bool = False,
    level_order: Sequence[str] | None = None,
) -> list[str]:
    uniq = {str(v) for v in labels if v is not None}
    if level_order is not None:
        ordered = [str(lv) for lv in level_order if str(lv) in uniq]
        seen = set(ordered)
        extras = sorted(uniq - seen)
        return ordered + extras
    if numeric:

        def _num_key(s: str) -> tuple[int, float, str]:
            try:
                return (0, float(s), s)
            except ValueError:
                return (1, 0.0, s)

        return sorted(uniq, key=_num_key)
    return sorted(uniq)


def parse_model_terms(
    raw: Any,
    default_factors: Sequence[str] = (),
    *,
    include_interactions: bool = True,
) -> list[dict[str, Any]]:
    import itertools

    val = unwrap_qml(raw)
    out: list[dict[str, Any]] = []
    if isinstance(val, list) and val:
        for item in val:
            if isinstance(item, dict) and "components" in item:
                comps = coerce_str_list(item.get("components"))
                if comps:
                    out.append(
                        {"components": comps, "is_nuisance": bool(item.get("isNuisance", False))}
                    )
            else:
                comps = coerce_str_list(item)
                if comps:
                    out.append({"components": comps, "is_nuisance": False})
    elif isinstance(val, str) and val.strip():
        out.append({"components": [val.strip()], "is_nuisance": False})

    if out:
        return out

    facs = [f for f in default_factors if f]
    if facs:
        max_ord = len(facs) if include_interactions else 1
        for k in range(1, max_ord + 1):
            for comb in itertools.combinations(facs, k):
                out.append({"components": list(comb), "is_nuisance": False})
    return out


def parse_layers(raw: Any) -> list[dict[str, Any]]:
    val = unwrap_qml(raw)
    out: list[dict[str, Any]] = []
    if not val:
        return out
    if isinstance(val, str):
        if val:
            out.append({"name": "Layer 1", "variables": [val]})
        return out
    if isinstance(val, list):
        for i, el in enumerate(val, start=1):
            if isinstance(el, dict) and "variables" in el:
                vars_list = coerce_str_list(el.get("variables"))
                nm = str(el.get("name") or f"Layer {i}")
                if vars_list:
                    out.append({"name": nm, "variables": vars_list})
            else:
                vars_list = coerce_str_list(el)
                if vars_list:
                    out.append({"name": f"Layer {i}", "variables": vars_list})
    return out


def parse_table_widget(raw: Any) -> list[dict[str, Any]]:
    val = unwrap_qml(raw)
    if not val:
        return []
    if isinstance(val, dict) and "levels" in val and "values" in val:
        val = [val]
    if not isinstance(val, list):
        return []
    out: list[dict[str, Any]] = []
    for item in val:
        if not isinstance(item, dict):
            continue
        lvls_raw = item.get("levels") or []
        if isinstance(lvls_raw, str):
            lvls = [lvls_raw]
        else:
            lvls = [str(x) for x in lvls_raw]
        vals_raw = item.get("values")
        if vals_raw is None:
            vals: list[Any] = []
        elif isinstance(vals_raw, list):
            # Flatten one level if nested (e.g., list of 1-element lists)
            vals = []
            for x in vals_raw:
                if isinstance(x, list):
                    vals.extend(x)
                else:
                    vals.append(x)
        else:
            vals = [vals_raw]
        nm_raw = item.get("name", "data 1")
        if isinstance(nm_raw, list):
            nm = str(nm_raw[0]) if nm_raw else "data 1"
        else:
            nm = str(nm_raw)
        out.append({"name": nm, "levels": lvls, "values": vals})
    return out


def parse_models_tab(raw: Any) -> list[dict[str, str]]:
    val = unwrap_qml(raw)
    if not isinstance(val, list):
        return []
    out: list[dict[str, str]] = []
    for i, item in enumerate(val, start=1):
        if not isinstance(item, dict):
            continue
        mn_raw = item.get("modelName", f"Model {i}")
        if isinstance(mn_raw, list):
            mn = str(mn_raw[0]) if mn_raw else f"Model {i}"
        else:
            mn = str(mn_raw)
        sx_raw = item.get("syntax", "")
        if isinstance(sx_raw, list):
            sx = str(sx_raw[0]) if sx_raw else ""
        else:
            sx = str(sx_raw or "")
        out.append({"modelName": mn, "syntax": sx.strip()})
    return out
