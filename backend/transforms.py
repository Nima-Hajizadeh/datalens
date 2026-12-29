"""Non-destructive data transforms, safe AST derived columns, biotech presets, typo clustering, joins, and step history."""

from __future__ import annotations

import ast
import math
import re
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from backend.ingest import (
    ROW_WARNING_THRESHOLD,
    _disambiguate_headers,
    _numeric_series_to_clean_string,
    infer_dataframe_schema,
    serialize_scalar,
)
from backend.models import ColumnMeta, ColumnType, StepHistoryEntry, TransformStep
from backend.store import DatasetStore, StoredDataset

RECIPE_SCHEMA_VERSION: int = 2
SUPPORTED_RECIPE_SCHEMA_VERSIONS: frozenset[int] = frozenset({2, 3})
MAX_EXPR_LENGTH: int = 2_000
MAX_AST_NODES: int = 250
MAX_AST_DEPTH: int = 25
MAX_PIVOT_COLUMNS: int = 500
MAX_UNPIVOT_ROWS: int = 5_000_000
MAX_CLUSTER_UNIQUE: int = 2_000
MAX_SCALAR_EXPONENT: float = 1_000.0
MAX_TOKEN_REGEX_LENGTH: int = 500

SUPPORTED_STEP_OPS: frozenset[str] = frozenset(
    {
        "derived",
        "rename",
        "type_change",
        "missing",
        "deduplicate",
        "groupby",
        "pivot",
        "biotech_preset",
        "cluster_merge",
        "unpivot",
        "unpivot_plate_grid",
        "extract_tokens",
        "tag_selection",
    }
)

ALLOWED_AGG_FUNCS: frozenset[str] = frozenset(
    {"count", "sum", "mean", "median", "std", "min", "max"}
)
NUMERIC_ONLY_AGG_FUNCS: frozenset[str] = frozenset({"sum", "mean", "median", "std"})
ALLOWED_PIVOT_AGGS: frozenset[str] = frozenset({"mean", "sum", "count", "median", "min", "max"})
ALLOWED_JOIN_HOW: frozenset[str] = frozenset({"inner", "left", "right", "outer"})
ALLOWED_CONCAT_MODES: frozenset[str] = frozenset({"inner", "outer"})
ALLOWED_BIOTECH_PRESETS: frozenset[str] = frozenset(
    {"bh_fdr", "log2p1", "neg_log10", "zscore", "arcsinh"}
)
ALLOWED_COLUMN_TYPES: frozenset[str] = frozenset({"numeric", "categorical", "text"})
_PLATE_ROW_96: tuple[str, ...] = tuple("ABCDEFGH")
_PLATE_ROW_384: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOP")
_PLATE_COL_HEADER_RE = re.compile(r"^(?:col(?:umn)?|c)?[\s_-]*0*([1-9][0-9]?)$", re.IGNORECASE)
_COMPOUND_EXTS: tuple[str, ...] = (
    ".csv.gz",
    ".tsv.gz",
    ".txt.gz",
    ".json.gz",
    ".jsonl.gz",
    ".ndjson.gz",
)
_SIMPLE_EXTS: tuple[str, ...] = (
    ".csv",
    ".tsv",
    ".txt",
    ".xlsx",
    ".parquet",
    ".pq",
    ".json",
    ".jsonl",
    ".ndjson",
    ".gmt",
)

ALLOWED_AST_FUNCTIONS: frozenset[str] = frozenset(
    {
        "abs",
        "log",
        "log2",
        "log10",
        "sqrt",
        "exp",
        "round",
        "clip",
        "fillna",
        "where",
        "lower",
        "upper",
        "strip",
        "len",
        "zscore",
        "rank",
        "col",
    }
)

_FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "type",
        "object",
        "input",
        "breakpoint",
        "memoryview",
        "super",
    }
)

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub, ast.Not, ast.Invert)
_ALLOWED_CMPOPS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
_ALLOWED_BOOLOPS = (ast.And, ast.Or)

_BINOP_TO_STR: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
}

_CMPOP_TO_STR: dict[type[ast.cmpop], str] = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}

_FINGERPRINT_PUNCT_RE = re.compile(r"[^a-z0-9]+")


class TransformError(ValueError):
    """Raised when a transform, expression, join, concat, or recipe fails validation (HTTP 400)."""


# ---------------------------------------------------------------------------
# 1. Safe AST Expression Parser & Compiler (B04 — NEVER eval() / exec())
# ---------------------------------------------------------------------------


def _rewrite_backtick_columns(expr: str) -> str:
    """Rewrite backtick-quoted column identifiers (`weird name`) outside quotes into col('...')."""
    if "`" not in expr:
        return expr

    out: list[str] = []
    i = 0
    n = len(expr)
    in_quote: Optional[str] = None

    while i < n:
        ch = expr[i]
        if in_quote is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(expr[i + 1])
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue

        if ch in ("'", '"'):
            in_quote = ch
            out.append(ch)
            i += 1
            continue

        if ch == "`":
            end = expr.find("`", i + 1)
            if end == -1:
                raise TransformError(
                    "Unclosed backtick in expression. Close column names like `my column` "
                    "or use col('my column')."
                )
            col_name = expr[i + 1 : end]
            if not col_name:
                raise TransformError(
                    "Empty backtick column reference `` is not allowed. "
                    "Specify a valid column name inside backticks or col('...')."
                )
            out.append(f"col({col_name!r})")
            i = end + 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _check_identifier_safe(name: str) -> None:
    """Reject dunder names and forbidden Python builtins."""
    if name.startswith("__") or name.endswith("__") or name in _FORBIDDEN_NAMES:
        raise TransformError(
            f"Identifier {name!r} is forbidden in expressions for security reasons. "
            "Use dataset column names or supported mathematical/string functions."
        )


def _parse_and_validate_ast(
    expr: str,
    columns: Optional[Sequence[str]] = None,
) -> ast.Expression:
    """Parse an expression string and strictly validate EVERY AST node against the whitelist."""
    if not isinstance(expr, str) or not expr.strip():
        raise TransformError(
            "Expression cannot be empty. Provide a formula such as 'log2(expression_level + 1)'."
        )
    if len(expr) > MAX_EXPR_LENGTH:
        raise TransformError(
            f"Expression exceeds maximum length of {MAX_EXPR_LENGTH} characters."
        )

    rewritten = _rewrite_backtick_columns(expr.strip())
    try:
        tree = ast.parse(rewritten, mode="eval")
    except SyntaxError as exc:
        raise TransformError(
            f"Invalid expression syntax ({exc.msg}). Check parentheses, operators, and quotes."
        ) from exc

    col_set = set(columns) if columns is not None else None
    node_count = 0

    def _visit(node: ast.AST, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise TransformError(
                f"Expression is too complex (exceeds {MAX_AST_NODES} AST nodes). Simplify the formula."
            )
        if depth > MAX_AST_DEPTH:
            raise TransformError(
                f"Expression nesting exceeds maximum depth of {MAX_AST_DEPTH}."
            )

        if isinstance(node, ast.Expression):
            _visit(node.body, depth + 1)
            return

        if isinstance(node, ast.Constant):
            val = node.value
            if val is None or isinstance(val, (bool, int, float, str)):
                if isinstance(val, float) and not math.isfinite(val):
                    raise TransformError("Non-finite float constants are not allowed in expressions.")
                return
            raise TransformError(
                f"Unsupported constant type {type(val).__name__!r} in expression."
            )

        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                raise TransformError("Assignments are not allowed inside derived-column expressions.")
            _check_identifier_safe(node.id)
            if col_set is not None and node.id not in col_set:
                if node.id in ALLOWED_AST_FUNCTIONS:
                    raise TransformError(
                        f"Function '{node.id}' must be called with parentheses, e.g. {node.id}(column)."
                    )
                raise TransformError(
                    f"Unknown column {node.id!r} in expression. "
                    "Use an existing column name (or col('name with spaces') for special characters)."
                )
            return

        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise TransformError(
                    f"Binary operator {type(node.op).__name__!r} is not allowed. "
                    "Supported operators: +, -, *, /, //, %, **."
                )
            _visit(node.left, depth + 1)
            _visit(node.right, depth + 1)
            return

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARYOPS):
                raise TransformError(
                    f"Unary operator {type(node.op).__name__!r} is not allowed."
                )
            _visit(node.operand, depth + 1)
            return

        if isinstance(node, ast.Compare):
            if not node.ops or any(not isinstance(op, _ALLOWED_CMPOPS) for op in node.ops):
                raise TransformError(
                    "Unsupported comparison operator. Allowed: ==, !=, <, <=, >, >=."
                )
            _visit(node.left, depth + 1)
            for comp in node.comparators:
                _visit(comp, depth + 1)
            return

        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, _ALLOWED_BOOLOPS):
                raise TransformError("Unsupported boolean operator. Allowed: 'and', 'or'.")
            for v in node.values:
                _visit(v, depth + 1)
            return

        if isinstance(node, ast.IfExp):
            _visit(node.test, depth + 1)
            _visit(node.body, depth + 1)
            _visit(node.orelse, depth + 1)
            return

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise TransformError(
                    "Attribute or dynamic calls (e.g. x.method() or f()()) are forbidden. "
                    f"Only direct calls to whitelisted functions are allowed: {', '.join(sorted(ALLOWED_AST_FUNCTIONS))}."
                )
            fn_name = node.func.id
            _check_identifier_safe(fn_name)
            if fn_name not in ALLOWED_AST_FUNCTIONS:
                raise TransformError(
                    f"Function {fn_name!r} is not allowed. "
                    f"Supported functions: {', '.join(sorted(ALLOWED_AST_FUNCTIONS))}."
                )
            if node.keywords:
                raise TransformError(
                    f"Keyword arguments are not supported in call to '{fn_name}'. Use positional arguments."
                )
            for arg in node.args:
                if isinstance(arg, ast.Starred):
                    raise TransformError("Star-unpacked arguments (*args) are not allowed.")

            _validate_call_arity(fn_name, node.args, col_set)
            if fn_name == "col":
                return
            for arg in node.args:
                _visit(arg, depth + 1)
            return

        if isinstance(node, ast.Attribute):
            raise TransformError(
                "Attribute access ('.') is forbidden in expressions for security reasons. "
                "Use whitelisted functions such as lower(col), strip(col), or fillna(col, 0)."
            )

        raise TransformError(
            f"Unsupported expression construct {type(node).__name__!r}. "
            "Only arithmetic, comparisons, boolean logic, conditionals, column names, and whitelisted functions are allowed."
        )

    _visit(tree, 0)
    return tree


def _validate_call_arity(
    fn_name: str,
    args: list[ast.expr],
    col_set: Optional[set[str]],
) -> None:
    """Validate argument counts and static literal constraints for whitelisted functions."""
    argc = len(args)
    if fn_name == "col":
        if argc != 1 or not isinstance(args[0], ast.Constant) or not isinstance(args[0].value, str):
            raise TransformError("col() requires a single string literal column name, e.g. col('log2 FC').")
        col_name = args[0].value
        if col_set is not None and col_name not in col_set:
            raise TransformError(
                f"Unknown column {col_name!r} referenced in col(). Check spelling against dataset columns."
            )
        return

    single_arg_fns = {
        "abs",
        "log",
        "log2",
        "log10",
        "sqrt",
        "exp",
        "lower",
        "upper",
        "strip",
        "len",
        "zscore",
        "rank",
    }
    if fn_name in single_arg_fns:
        if argc != 1:
            raise TransformError(f"Function '{fn_name}' requires exactly 1 argument (got {argc}).")
        return

    if fn_name == "round":
        if argc not in (1, 2):
            raise TransformError(f"Function 'round' requires 1 or 2 arguments (got {argc}).")
        if argc == 2:
            dec_node = args[1]
            # Allow constant integer or unary minus constant integer
            dec_val = _extract_const_int(dec_node)
            if dec_val is None:
                raise TransformError("Second argument to round(x, decimals) must be an integer constant.")
        return

    if fn_name == "fillna":
        if argc != 2:
            raise TransformError(f"Function 'fillna' requires exactly 2 arguments: fillna(col, value) (got {argc}).")
        return

    if fn_name in ("clip", "where"):
        if argc != 3:
            raise TransformError(f"Function '{fn_name}' requires exactly 3 arguments (got {argc}).")
        return


def _extract_const_int(node: ast.expr) -> Optional[int]:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
        and not isinstance(node.operand.value, bool)
    ):
        val = int(node.operand.value)
        return -val if isinstance(node.op, ast.USub) else val
    return None


def _as_numeric_array_or_scalar(val: Any, index: pd.Index) -> Any:
    """Ensure a Series or scalar is numeric float/int suitable for vectorized math."""
    if isinstance(val, pd.Series):
        if pd.api.types.is_bool_dtype(val.dtype):
            return val.astype(np.float64)
        if pd.api.types.is_numeric_dtype(val.dtype):
            return val
        converted = pd.to_numeric(val, errors="coerce")
        if int(converted.notna().sum()) == 0 and int(val.notna().sum()) > 0:
            raise TransformError(
                f"Cannot apply numeric math to non-numeric column {val.name!r}. "
                "Convert the column to numeric or use string functions instead."
            )
        return converted
    if isinstance(val, (bool, np.bool_)):
        return float(int(val))
    if isinstance(val, (int, float, np.number)):
        return val
    if val is None:
        return np.nan
    raise TransformError(f"Numeric operation received non-numeric value of type {type(val).__name__!r}.")


def _as_bool_series(val: Any, index: pd.Index) -> pd.Series:
    """Coerce an expression result into a non-null boolean Series aligned to index."""
    if isinstance(val, pd.Series):
        if pd.api.types.is_bool_dtype(val.dtype):
            return val.fillna(False).astype(bool)
        return val.fillna(False).astype(bool)
    return pd.Series([bool(val)] * len(index), index=index, dtype=bool)


def _as_string_series(val: Any, index: pd.Index) -> pd.Series:
    """Coerce an expression value to a clean string Series preserving missingness."""
    if isinstance(val, pd.Series):
        if pd.api.types.is_string_dtype(val.dtype):
            return val
        if pd.api.types.is_numeric_dtype(val.dtype):
            return _numeric_series_to_clean_string(val)
        return val.astype("str")
    if val is None:
        return pd.Series([None] * len(index), index=index, dtype="str")
    return pd.Series([str(val)] * len(index), index=index, dtype="str")


def validate_and_eval_expression(df: pd.DataFrame, expr: str) -> pd.Series:
    """Validate an expression via strict AST whitelist and evaluate vectorized on df."""
    tree = _parse_and_validate_ast(expr, columns=[str(c) for c in df.columns])
    index = df.index

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)

        if isinstance(node, ast.Constant):
            return node.value

        if isinstance(node, ast.Name):
            return df[node.id]

        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +_as_numeric_array_or_scalar(operand, index)
            if isinstance(node.op, ast.USub):
                return -_as_numeric_array_or_scalar(operand, index)
            if isinstance(node.op, (ast.Not, ast.Invert)):
                return ~_as_bool_series(operand, index)

        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)

            # Support string concatenation when using '+' on string operands
            if isinstance(node.op, ast.Add) and (
                isinstance(left, str)
                or isinstance(right, str)
                or (isinstance(left, pd.Series) and pd.api.types.is_string_dtype(left.dtype))
                or (isinstance(right, pd.Series) and pd.api.types.is_string_dtype(right.dtype))
            ):
                return _as_string_series(left, index) + _as_string_series(right, index)

            l_num = _as_numeric_array_or_scalar(left, index)
            r_num = _as_numeric_array_or_scalar(right, index)

            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                if isinstance(node.op, ast.Add):
                    return l_num + r_num
                if isinstance(node.op, ast.Sub):
                    return l_num - r_num
                if isinstance(node.op, ast.Mult):
                    return l_num * r_num
                if isinstance(node.op, ast.Div):
                    return l_num / r_num
                if isinstance(node.op, ast.FloorDiv):
                    return l_num // r_num
                if isinstance(node.op, ast.Mod):
                    return l_num % r_num
                if isinstance(node.op, ast.Pow):
                    if (
                        isinstance(r_num, (int, float, np.number))
                        and (not math.isfinite(float(r_num)) or abs(float(r_num)) > MAX_SCALAR_EXPONENT)
                    ):
                        raise TransformError(
                            f"Exponent {r_num} exceeds safe limit (±{MAX_SCALAR_EXPONENT:g})."
                        )
                    if isinstance(l_num, pd.Series) or isinstance(r_num, pd.Series):
                        l_f = l_num.astype(np.float64) if isinstance(l_num, pd.Series) else float(l_num)
                        r_f = r_num.astype(np.float64) if isinstance(r_num, pd.Series) else float(r_num)
                        return np.power(l_f, r_f)
                    return float(l_num) ** float(r_num)

        if isinstance(node, ast.Compare):
            left_val = _eval(node.left)
            acc: Optional[pd.Series] = None
            cur_left = left_val
            for op, comp_node in zip(node.ops, node.comparators):
                cur_right = _eval(comp_node)
                with np.errstate(invalid="ignore"):
                    if isinstance(op, ast.Eq):
                        step_res = cur_left == cur_right
                    elif isinstance(op, ast.NotEq):
                        step_res = cur_left != cur_right
                    elif isinstance(op, ast.Lt):
                        step_res = cur_left < cur_right
                    elif isinstance(op, ast.LtE):
                        step_res = cur_left <= cur_right
                    elif isinstance(op, ast.Gt):
                        step_res = cur_left > cur_right
                    elif isinstance(op, ast.GtE):
                        step_res = cur_left >= cur_right
                    else:
                        raise TransformError(f"Unsupported comparison operator {type(op).__name__}.")
                step_mask = _as_bool_series(step_res, index)
                acc = step_mask if acc is None else (acc & step_mask)
                cur_left = cur_right
            assert acc is not None
            return acc

        if isinstance(node, ast.BoolOp):
            acc = _as_bool_series(_eval(node.values[0]), index)
            for val_node in node.values[1:]:
                nxt = _as_bool_series(_eval(val_node), index)
                if isinstance(node.op, ast.And):
                    acc = acc & nxt
                else:
                    acc = acc | nxt
            return acc

        if isinstance(node, ast.IfExp):
            cond = _as_bool_series(_eval(node.test), index)
            t_val = _eval(node.body)
            f_val = _eval(node.orelse)
            return pd.Series(np.where(cond.to_numpy(dtype=bool), t_val, f_val), index=index)

        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            fn = node.func.id
            if fn == "col":
                assert isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
                return df[node.args[0].value]

            eval_args = [_eval(a) for a in node.args]

            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                if fn == "abs":
                    return np.abs(_as_numeric_array_or_scalar(eval_args[0], index))
                if fn == "log":
                    x = _as_numeric_array_or_scalar(eval_args[0], index)
                    arr = x.to_numpy(dtype=np.float64, na_value=np.nan) if isinstance(x, pd.Series) else np.float64(x)
                    res = np.where(arr > 0.0, np.log(np.where(arr > 0.0, arr, 1.0)), np.nan)
                    return pd.Series(res, index=index, dtype=np.float64) if isinstance(x, pd.Series) else float(res)
                if fn == "log2":
                    x = _as_numeric_array_or_scalar(eval_args[0], index)
                    arr = x.to_numpy(dtype=np.float64, na_value=np.nan) if isinstance(x, pd.Series) else np.float64(x)
                    res = np.where(arr > 0.0, np.log2(np.where(arr > 0.0, arr, 1.0)), np.nan)
                    return pd.Series(res, index=index, dtype=np.float64) if isinstance(x, pd.Series) else float(res)
                if fn == "log10":
                    x = _as_numeric_array_or_scalar(eval_args[0], index)
                    arr = x.to_numpy(dtype=np.float64, na_value=np.nan) if isinstance(x, pd.Series) else np.float64(x)
                    res = np.where(arr > 0.0, np.log10(np.where(arr > 0.0, arr, 1.0)), np.nan)
                    return pd.Series(res, index=index, dtype=np.float64) if isinstance(x, pd.Series) else float(res)
                if fn == "sqrt":
                    x = _as_numeric_array_or_scalar(eval_args[0], index)
                    arr = x.to_numpy(dtype=np.float64, na_value=np.nan) if isinstance(x, pd.Series) else np.float64(x)
                    res = np.where(arr >= 0.0, np.sqrt(np.where(arr >= 0.0, arr, 0.0)), np.nan)
                    return pd.Series(res, index=index, dtype=np.float64) if isinstance(x, pd.Series) else float(res)
                if fn == "exp":
                    x = _as_numeric_array_or_scalar(eval_args[0], index)
                    return np.exp(x)
                if fn == "round":
                    x = _as_numeric_array_or_scalar(eval_args[0], index)
                    dec = int(eval_args[1]) if len(eval_args) == 2 else 0
                    return np.round(x, dec)
                if fn == "clip":
                    x = _as_numeric_array_or_scalar(eval_args[0], index)
                    lo = None if eval_args[1] is None else _as_numeric_array_or_scalar(eval_args[1], index)
                    hi = None if eval_args[2] is None else _as_numeric_array_or_scalar(eval_args[2], index)
                    if isinstance(x, pd.Series):
                        return x.clip(lower=lo, upper=hi)
                    return np.clip(x, lo, hi)
                if fn == "fillna":
                    target = eval_args[0]
                    fill_val = eval_args[1]
                    if isinstance(target, pd.Series):
                        return target.fillna(fill_val)
                    return fill_val if target is None else target
                if fn == "where":
                    cond = _as_bool_series(eval_args[0], index)
                    return pd.Series(
                        np.where(cond.to_numpy(dtype=bool), eval_args[1], eval_args[2]),
                        index=index,
                    )
                if fn == "lower":
                    return _as_string_series(eval_args[0], index).str.lower()
                if fn == "upper":
                    return _as_string_series(eval_args[0], index).str.upper()
                if fn == "strip":
                    return _as_string_series(eval_args[0], index).str.strip()
                if fn == "len":
                    return _as_string_series(eval_args[0], index).str.len().astype(np.float64)
                if fn == "zscore":
                    x = _as_numeric_array_or_scalar(eval_args[0], index)
                    if not isinstance(x, pd.Series):
                        return pd.Series([np.nan] * len(index), index=index, dtype=np.float64)
                    arr = x.to_numpy(dtype=np.float64, na_value=np.nan)
                    fin = arr[np.isfinite(arr)]
                    if len(fin) < 2:
                        return pd.Series([np.nan] * len(index), index=index, dtype=np.float64)
                    sd = float(np.std(fin, ddof=1))
                    if not math.isfinite(sd) or sd == 0.0:
                        return pd.Series([np.nan] * len(index), index=index, dtype=np.float64)
                    mu = float(np.mean(fin))
                    return pd.Series((arr - mu) / sd, index=index, dtype=np.float64)
                if fn == "rank":
                    x = eval_args[0]
                    if not isinstance(x, pd.Series):
                        x = pd.Series([x] * len(index), index=index)
                    return x.rank(method="average", na_option="keep")

        raise TransformError(f"Unable to evaluate AST node {type(node).__name__!r}.")

    try:
        result = _eval(tree)
    except TransformError:
        raise
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        raise TransformError(
            f"Expression evaluation failed: {exc}. Check column types and operands."
        ) from exc

    if isinstance(result, pd.Series):
        return result.reindex(index)
    if isinstance(result, np.ndarray):
        return pd.Series(result, index=index)
    return pd.Series([result] * len(index), index=index)


def compile_ast_to_pandas_expr(
    expr: str,
    df_var: str = "df",
    *,
    columns: Optional[Sequence[str]] = None,
) -> str:
    """Compile a validated AST expression into safe, repr()-quoted vectorized Pandas/NumPy code."""
    if not df_var.isidentifier() or df_var in _FORBIDDEN_NAMES or df_var.startswith("__"):
        raise TransformError(f"Invalid target DataFrame variable name: {df_var!r}.")

    tree = _parse_and_validate_ast(expr, columns=columns)

    def _emit(node: ast.AST) -> str:
        if isinstance(node, ast.Expression):
            return _emit(node.body)

        if isinstance(node, ast.Constant):
            return repr(node.value)

        if isinstance(node, ast.Name):
            return f"{df_var}[{node.id!r}]"

        if isinstance(node, ast.UnaryOp):
            inner = _emit(node.operand)
            if isinstance(node.op, ast.UAdd):
                return f"(+{inner})"
            if isinstance(node.op, ast.USub):
                return f"(-{inner})"
            return f"(~({inner}).fillna(False).astype(bool))"

        if isinstance(node, ast.BinOp):
            op_str = _BINOP_TO_STR[type(node.op)]
            return f"({_emit(node.left)} {op_str} {_emit(node.right)})"

        if isinstance(node, ast.Compare):
            parts: list[str] = []
            cur_left = _emit(node.left)
            for op, comp in zip(node.ops, node.comparators):
                cur_right = _emit(comp)
                parts.append(f"({cur_left} {_CMPOP_TO_STR[type(op)]} {cur_right})")
                cur_left = cur_right
            return "(" + " & ".join(parts) + ")" if len(parts) > 1 else parts[0]

        if isinstance(node, ast.BoolOp):
            joiner = " & " if isinstance(node.op, ast.And) else " | "
            parts = [f"({_emit(v)})" for v in node.values]
            return "(" + joiner.join(parts) + ")"

        if isinstance(node, ast.IfExp):
            return (
                f"pd.Series(np.where({_emit(node.test)}, {_emit(node.body)}, {_emit(node.orelse)}), "
                f"index={df_var}.index)"
            )

        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            fn = node.func.id
            if fn == "col":
                assert isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
                return f"{df_var}[{node.args[0].value!r}]"

            emitted = [_emit(a) for a in node.args]
            if fn == "abs":
                return f"np.abs({emitted[0]})"
            if fn in ("log", "log2", "log10"):
                x = emitted[0]
                return f"pd.Series(np.where(({x}) > 0, np.{fn}(np.where(({x}) > 0, ({x}), 1.0)), np.nan), index={df_var}.index)"
            if fn == "sqrt":
                x = emitted[0]
                return f"pd.Series(np.where(({x}) >= 0, np.sqrt(np.where(({x}) >= 0, ({x}), 0.0)), np.nan), index={df_var}.index)"
            if fn == "exp":
                return f"np.exp({emitted[0]})"
            if fn == "round":
                dec = emitted[1] if len(emitted) == 2 else "0"
                return f"np.round({emitted[0]}, {dec})"
            if fn == "clip":
                return f"({emitted[0]}).clip(lower={emitted[1]}, upper={emitted[2]})"
            if fn == "fillna":
                return f"({emitted[0]}).fillna({emitted[1]})"
            if fn == "where":
                return (
                    f"pd.Series(np.where({emitted[0]}, {emitted[1]}, {emitted[2]}), "
                    f"index={df_var}.index)"
                )
            if fn in ("lower", "upper", "strip"):
                return f"({emitted[0]}).astype('str').str.{fn}()"
            if fn == "len":
                return f"({emitted[0]}).astype('str').str.len().astype(float)"
            if fn == "zscore":
                x = emitted[0]
                return f"(({x}) - ({x}).mean()) / ({x}).std(ddof=1)"
            if fn == "rank":
                return f"({emitted[0]}).rank(method='average', na_option='keep')"

        raise TransformError(f"Cannot compile AST node {type(node).__name__!r}.")

    return _emit(tree)


# ---------------------------------------------------------------------------
# 2. Categorical Typo & Whitespace Clustering Assistant (B06)
# ---------------------------------------------------------------------------


def _levenshtein_bounded(a: str, b: str, max_dist: int) -> int:
    """Compute Levenshtein edit distance with early exit when > max_dist."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la

    prev = list(range(la + 1))
    for j in range(1, lb + 1):
        bj = b[j - 1]
        curr = [j] + [0] * la
        row_min = j
        for i in range(1, la + 1):
            cost = 0 if a[i - 1] == bj else 1
            val = min(prev[i] + 1, curr[i - 1] + 1, prev[i - 1] + cost)
            curr[i] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev = curr
    return prev[la]


def _key_collision_fingerprint(val: str) -> str:
    """Normalize whitespace, case, and punctuation to detect key collisions."""
    return _FINGERPRINT_PUNCT_RE.sub("", val.strip().lower())


def find_typo_clusters(
    series: pd.Series,
    max_edit_distance: int = 2,
    max_unique: int = MAX_CLUSTER_UNIQUE,
) -> list[dict[str, Any]]:
    """Discover candidate near-duplicate categorical/text clusters via key-collision & Levenshtein."""
    if (
        isinstance(max_edit_distance, bool)
        or not isinstance(max_edit_distance, int)
        or max_edit_distance < 0
        or max_edit_distance > 10
    ):
        raise TransformError("max_edit_distance must be an integer between 0 and 10.")
    if isinstance(max_unique, bool) or not isinstance(max_unique, int) or max_unique < 2:
        raise TransformError("max_unique must be an integer >= 2.")

    non_null = series.dropna()
    if len(non_null) == 0:
        return []

    str_series = non_null.astype(str)
    vc = str_series.value_counts()
    if len(vc) < 2:
        return []

    top_vc = vc.head(max_unique)
    values = [str(k) for k in top_vc.index.tolist()]
    counts = [int(v) for v in top_vc.tolist()]
    n = len(values)

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Track reason flags per merged component
    key_merged_indices: set[int] = set()
    edit_merged_indices: set[int] = set()

    # Phase A: Key-collision fingerprinting (O(N))
    fp_groups: dict[str, list[int]] = {}
    for idx, val in enumerate(values):
        fp = _key_collision_fingerprint(val)
        if fp:
            fp_groups.setdefault(fp, []).append(idx)

    for idxs in fp_groups.values():
        if len(idxs) > 1:
            base = idxs[0]
            for other in idxs[1:]:
                union(base, other)
                key_merged_indices.add(base)
                key_merged_indices.add(other)

    # Phase B: Levenshtein edit distance on unique normalized representatives
    if max_edit_distance > 0:
        norm_to_rep: dict[str, int] = {}
        for idx, val in enumerate(values):
            norm = val.strip().lower()
            if norm not in norm_to_rep:
                norm_to_rep[norm] = idx
            else:
                union(norm_to_rep[norm], idx)
                key_merged_indices.add(norm_to_rep[norm])
                key_merged_indices.add(idx)

        reps = sorted(norm_to_rep.items(), key=lambda kv: len(kv[0]))
        m = len(reps)
        for i in range(m):
            norm_a, idx_a = reps[i]
            len_a = len(norm_a)
            if len_a < 3:
                continue
            for j in range(i + 1, m):
                norm_b, idx_b = reps[j]
                len_b = len(norm_b)
                if len_b - len_a > max_edit_distance:
                    break
                if find(idx_a) == find(idx_b):
                    continue
                eff_max = min(max_edit_distance, len_a - 1)
                if eff_max <= 0:
                    continue
                dist = _levenshtein_bounded(norm_a, norm_b, eff_max)
                if dist <= eff_max:
                    union(idx_a, idx_b)
                    edit_merged_indices.add(idx_a)
                    edit_merged_indices.add(idx_b)

    components: dict[int, list[int]] = {}
    for idx in range(n):
        components.setdefault(find(idx), []).append(idx)

    clusters: list[dict[str, Any]] = []
    for idxs in components.values():
        if len(idxs) < 2:
            continue
        members = [
            {"value": values[idx], "count": counts[idx]}
            for idx in sorted(idxs, key=lambda k: (-counts[k], values[k]))
        ]
        total_rows = sum(m["count"] for m in members)
        # Prefer the most frequent cleanly trimmed variant as suggested canonical label
        trimmed_counts: dict[str, int] = {}
        for m in members:
            t = m["value"].strip()
            if t:
                trimmed_counts[t] = trimmed_counts.get(t, 0) + m["count"]
        if trimmed_counts:
            suggested = max(trimmed_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        else:
            suggested = members[0]["value"]

        has_key = any(idx in key_merged_indices for idx in idxs)
        has_edit = any(idx in edit_merged_indices for idx in idxs)
        if has_key and has_edit:
            reason = "mixed"
        elif has_edit:
            reason = "edit_distance"
        else:
            reason = "key_collision"

        clusters.append(
            {
                "suggested_canonical": suggested,
                "total_rows": int(total_rows),
                "variant_count": len(members),
                "reason": reason,
                "members": members,
            }
        )

    clusters.sort(key=lambda c: (-c["total_rows"], -c["variant_count"], c["suggested_canonical"]))
    return clusters


# ---------------------------------------------------------------------------
# 3. Core Non-Destructive Transform Implementations (B04, B05, B06)
# ---------------------------------------------------------------------------


def _require_col(df: pd.DataFrame, col: Any, param_name: str = "column") -> str:
    if not isinstance(col, str) or not col:
        raise TransformError(f"Parameter {param_name!r} requires a non-empty column name.")
    if col not in df.columns:
        raise TransformError(
            f"Column {col!r} was not found in the active dataset. "
            "Check the column name or review earlier transform steps."
        )
    return col


def _require_numeric_col(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    col: Any,
    param_name: str = "column",
) -> str:
    name = _require_col(df, col, param_name=param_name)
    if column_types.get(name) != "numeric":
        raise TransformError(
            f"Column {name!r} has type {column_types.get(name)!r}, but this operation requires a numeric column. "
            "Use 'Type Change' to convert the column to numeric first."
        )
    return name


def _op_derived(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, ColumnType], list[str]]:
    _ = column_types
    raw_new = params.get("new_column")
    if not isinstance(raw_new, str) or not raw_new.strip():
        raise TransformError(
            "Derived column requires a non-empty 'new_column' name."
        )
    new_col = raw_new.strip()
    expr = params.get("expression")
    if expr is None:
        expr = params.get("expr")
    if not isinstance(expr, str) or not expr.strip():
        raise TransformError(
            "Derived column requires a non-empty 'expression' formula."
        )

    work = df.copy(deep=True)
    result = validate_and_eval_expression(work, expr)
    work[new_col] = result
    return work, {}, []


def _op_rename(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, ColumnType], list[str]]:
    _ = column_types
    raw_mapping = params.get("mapping")
    if raw_mapping is None and "old_name" in params and "new_name" in params:
        raw_mapping = {params["old_name"]: params["new_name"]}

    if not isinstance(raw_mapping, Mapping) or not raw_mapping:
        raise TransformError(
            "Rename requires a non-empty 'mapping' of {old_column: new_column}."
        )

    cleaned_map: dict[str, str] = {}
    for old_col, new_col in raw_mapping.items():
        if not isinstance(old_col, str) or old_col not in df.columns:
            raise TransformError(
                f"Cannot rename unknown column {old_col!r}. Select an existing column."
            )
        if not isinstance(new_col, str) or not new_col.strip():
            raise TransformError(
                f"Target column name for {old_col!r} cannot be empty."
            )
        cleaned_map[old_col] = new_col.strip()

    new_cols = [cleaned_map.get(str(c), str(c)) for c in df.columns]
    seen: set[str] = set()
    for col in new_cols:
        if col in seen:
            raise TransformError(
                f"Rename would produce duplicate column name {col!r}. Choose distinct target names."
            )
        seen.add(col)

    work = df.copy(deep=True).rename(columns=cleaned_map)
    return work, {}, []


def _op_type_change(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, ColumnType], list[str]]:
    col = _require_col(df, params.get("column"))
    target = params.get("target_type")
    if not isinstance(target, str) or target not in ALLOWED_COLUMN_TYPES:
        raise TransformError(
            f"Unsupported target_type {target!r}. Choose 'numeric', 'categorical', or 'text'."
        )

    work = df.copy(deep=True)
    warnings_list: list[str] = []
    cur_type = column_types.get(col)

    if target == "numeric":
        if cur_type != "numeric":
            before_non_null = int(work[col].notna().sum())
            converted = pd.to_numeric(work[col], errors="coerce")
            after_non_null = int(converted.notna().sum())
            coerced = before_non_null - after_non_null
            work[col] = converted
            if coerced > 0:
                warnings_list.append(
                    f"Type change on '{col}' to numeric coerced {coerced:,} unparseable value(s) to missing."
                )
    else:
        if cur_type == "numeric":
            work[col] = _numeric_series_to_clean_string(work[col])
        elif not pd.api.types.is_string_dtype(work[col].dtype):
            work[col] = work[col].astype("str")

    return work, {col: target}, warnings_list  # type: ignore[dict-item]


def _op_missing(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, ColumnType], list[str]]:
    action = params.get("action")
    if action not in ("drop", "fill"):
        raise TransformError(
            f"Unsupported missing-value action {action!r}. Choose 'drop' or 'fill'."
        )

    raw_cols = params.get("columns")
    if raw_cols is None and params.get("column") is not None:
        raw_cols = [params.get("column")]

    subset: Optional[list[str]] = None
    if raw_cols is not None:
        if not isinstance(raw_cols, list):
            raise TransformError("Parameter 'columns' must be a list of column names.")
        if raw_cols:
            subset = [_require_col(df, c, "columns") for c in raw_cols]

    work = df.copy(deep=True)
    warnings_list: list[str] = []

    if action == "drop":
        how = params.get("how", "any")
        if how not in ("any", "all"):
            raise TransformError(f"Invalid drop 'how' value {how!r}. Allowed: 'any', 'all'.")
        work = work.dropna(subset=subset, how=how).reset_index(drop=True)
        return work, {}, warnings_list

    # action == "fill"
    strategy = params.get("strategy")
    if strategy not in ("constant", "mean", "median", "mode"):
        raise TransformError(
            f"Unsupported fill strategy {strategy!r}. Choose 'constant', 'mean', 'median', or 'mode'."
        )
    target_cols = subset if subset else [str(c) for c in work.columns]
    if not target_cols:
        raise TransformError("No target columns selected for missing-value fill.")

    for col in target_cols:
        col_type = column_types.get(col, "text")
        if strategy == "constant":
            fill_val = params.get("value")
            if fill_val is None or isinstance(fill_val, bool):
                raise TransformError(
                    "Constant fill requires a non-null 'value'."
                )
            if col_type == "numeric":
                try:
                    num_val = float(str(fill_val).strip()) if isinstance(fill_val, str) else float(fill_val)
                except (TypeError, ValueError) as exc:
                    raise TransformError(
                        f"Constant fill value {fill_val!r} is not a valid finite number for numeric column {col!r}."
                    ) from exc
                if not math.isfinite(num_val):
                    raise TransformError(
                        f"Constant fill value {fill_val!r} must be finite for numeric column {col!r}."
                    )
                work[col] = work[col].fillna(num_val)
            else:
                text_val = str(fill_val)
                if text_val == "":
                    raise TransformError(
                        f"Constant fill value for column {col!r} cannot be an empty string."
                    )
                work[col] = work[col].fillna(text_val)
        elif strategy in ("mean", "median"):
            if col_type != "numeric":
                raise TransformError(
                    f"Fill strategy '{strategy}' requires a numeric column, but {col!r} is {col_type!r}. "
                    "Use 'mode' or 'constant' for categorical/text columns."
                )
            arr = work[col].to_numpy(dtype=np.float64, na_value=np.nan)
            fin = arr[np.isfinite(arr)]
            if len(fin) == 0:
                warnings_list.append(
                    f"Column '{col}' has no finite values; '{strategy}' fill left missing values unchanged."
                )
                continue
            stat_val = float(np.mean(fin)) if strategy == "mean" else float(np.median(fin))
            work[col] = work[col].fillna(stat_val)
        elif strategy == "mode":
            modes = work[col].dropna().mode()
            if len(modes) == 0:
                warnings_list.append(
                    f"Column '{col}' has only missing values; 'mode' fill left values unchanged."
                )
                continue
            work[col] = work[col].fillna(modes.iloc[0])

    return work, {}, warnings_list


def _op_deduplicate(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, ColumnType], list[str]]:
    _ = column_types
    keep = params.get("keep", "first")
    if keep not in ("first", "last"):
        raise TransformError(f"Invalid deduplicate 'keep' value {keep!r}. Allowed: 'first', 'last'.")

    raw_subset = params.get("subset")
    subset: Optional[list[str]] = None
    if raw_subset is not None:
        if not isinstance(raw_subset, list):
            raise TransformError("Parameter 'subset' must be a list of column names.")
        if raw_subset:
            subset = [_require_col(df, c, "subset") for c in raw_subset]

    work = df.copy(deep=True).drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    return work, {}, []


def _op_groupby(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, ColumnType], list[str]]:
    raw_by = params.get("by")
    if isinstance(raw_by, str):
        raw_by = [raw_by]
    if not isinstance(raw_by, list) or not raw_by:
        raise TransformError("Group-by requires at least one grouping column in 'by'.")
    by_cols = [_require_col(df, c, "by") for c in raw_by]
    if len(set(by_cols)) != len(by_cols):
        raise TransformError("Group-by 'by' list contains duplicate column names.")

    raw_aggs = params.get("aggs")
    if not isinstance(raw_aggs, list) or not raw_aggs:
        raise TransformError(
            "Group-by requires a non-empty 'aggs' list of {column, func, alias?} specifications."
        )

    dropna = params.get("dropna", True)
    if not isinstance(dropna, bool):
        raise TransformError("Parameter 'dropna' must be a boolean.")

    agg_specs: list[tuple[str, str, str]] = []
    used_names: set[str] = set(by_cols)

    for idx, item in enumerate(raw_aggs):
        if not isinstance(item, Mapping):
            raise TransformError(f"Aggregation spec at index {idx} must be an object.")
        col = _require_col(df, item.get("column"), f"aggs[{idx}].column")
        func = item.get("func")
        if not isinstance(func, str) or func not in ALLOWED_AGG_FUNCS:
            raise TransformError(
                f"Unsupported aggregation function {func!r} at index {idx}. "
                f"Allowed: {', '.join(sorted(ALLOWED_AGG_FUNCS))}."
            )
        if func in NUMERIC_ONLY_AGG_FUNCS and column_types.get(col) != "numeric":
            raise TransformError(
                f"Aggregation '{func}' requires a numeric column, but {col!r} is {column_types.get(col)!r}."
            )
        raw_alias = item.get("alias")
        if raw_alias is not None and isinstance(raw_alias, str) and raw_alias.strip():
            out_name = raw_alias.strip()
        else:
            out_name = f"{col}_{func}"

        # Ensure unambiguous output column names
        base_name = out_name
        suffix = 1
        while out_name in used_names:
            out_name = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(out_name)
        agg_specs.append((out_name, col, func))

    work = df.copy(deep=True)
    if len(work) == 0:
        empty_cols = by_cols + [spec[0] for spec in agg_specs]
        return pd.DataFrame(columns=empty_cols), {}, []

    named_aggs = {out_name: pd.NamedAgg(column=col, aggfunc=func) for out_name, col, func in agg_specs}
    with np.errstate(invalid="ignore"):
        grouped = work.groupby(by_cols, dropna=dropna, as_index=False, sort=True).agg(**named_aggs)

    grouped = grouped.reset_index(drop=True)
    return grouped, {}, []


def _op_pivot(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, ColumnType], list[str]]:
    raw_index = params.get("index")
    if isinstance(raw_index, str):
        raw_index = [raw_index]
    if not isinstance(raw_index, list) or not raw_index:
        raise TransformError("Pivot requires at least one row index column in 'index'.")
    index_cols = [_require_col(df, c, "index") for c in raw_index]

    col_field = _require_col(df, params.get("columns"), "columns")
    val_field = _require_col(df, params.get("values"), "values")
    if col_field in index_cols:
        raise TransformError(
            f"Pivot 'columns' field {col_field!r} cannot also appear in 'index'."
        )

    aggfunc = params.get("aggfunc", "mean")
    if not isinstance(aggfunc, str) or aggfunc not in ALLOWED_PIVOT_AGGS:
        raise TransformError(
            f"Unsupported pivot aggfunc {aggfunc!r}. "
            f"Allowed: {', '.join(sorted(ALLOWED_PIVOT_AGGS))}."
        )
    if aggfunc != "count" and column_types.get(val_field) != "numeric":
        raise TransformError(
            f"Pivot aggregation '{aggfunc}' requires a numeric 'values' column, "
            f"but {val_field!r} has type {column_types.get(val_field)!r}. Use 'count' or convert to numeric."
        )

    work = df.copy(deep=True)
    n_unique_pivot_cols = int(work[col_field].nunique(dropna=True))
    if n_unique_pivot_cols > MAX_PIVOT_COLUMNS:
        raise TransformError(
            f"Pivot column {col_field!r} has {n_unique_pivot_cols:,} unique values "
            f"(exceeds limit of {MAX_PIVOT_COLUMNS}). Filter the dataset before pivoting."
        )

    with np.errstate(invalid="ignore"):
        piv = pd.pivot_table(
            work,
            index=index_cols,
            columns=col_field,
            values=val_field,
            aggfunc=aggfunc,
        )

    # Flatten column headers cleanly
    if isinstance(piv.columns, pd.MultiIndex):
        flat_val_cols = ["_".join(str(part) for part in tup) for tup in piv.columns.tolist()]
    else:
        flat_val_cols = [str(c) for c in piv.columns.tolist()]

    piv.columns = flat_val_cols
    piv = piv.reset_index()

    raw_headers = [str(c) for c in piv.columns.tolist()]
    final_headers, warnings_list = _disambiguate_headers(raw_headers)
    piv.columns = final_headers
    return piv, {}, warnings_list


def _op_biotech_preset(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, ColumnType], list[str]]:
    preset = params.get("preset")
    if not isinstance(preset, str) or preset not in ALLOWED_BIOTECH_PRESETS:
        raise TransformError(
            f"Unsupported biotech preset {preset!r}. "
            f"Allowed: {', '.join(sorted(ALLOWED_BIOTECH_PRESETS))}."
        )

    col = _require_numeric_col(df, column_types, params.get("column"))
    default_names = {
        "bh_fdr": f"{col}_fdr",
        "log2p1": f"{col}_log2p1",
        "neg_log10": f"{col}_neg_log10",
        "zscore": f"{col}_zscore",
        "arcsinh": f"{col}_arcsinh",
    }
    raw_new = params.get("new_column")
    new_col = raw_new.strip() if isinstance(raw_new, str) and raw_new.strip() else default_names[preset]

    work = df.copy(deep=True)
    warnings_list: list[str] = []
    arr = work[col].to_numpy(dtype=np.float64, na_value=np.nan)

    if preset == "bh_fdr":
        non_na_mask = ~np.isnan(arr)
        non_na_vals = arr[non_na_mask]
        invalid_mask = (~np.isfinite(non_na_vals)) | (non_na_vals < 0.0) | (non_na_vals > 1.0)
        if bool(invalid_mask.any()):
            bad_cnt = int(invalid_mask.sum())
            raise TransformError(
                f"BH FDR requires all non-missing values in {col!r} to lie in [0, 1], "
                f"but found {bad_cnt:,} out-of-range or non-finite value(s). "
                "Filter or clean invalid p-values before computing FDR."
            )
        out = np.full(len(arr), np.nan, dtype=np.float64)
        if len(non_na_vals) == 0:
            warnings_list.append(
                f"Column '{col}' has no non-missing p-values; '{new_col}' filled with missing values."
            )
        else:
            out[non_na_mask] = scipy_stats.false_discovery_control(non_na_vals, method="bh")
        work[new_col] = out
        return work, {}, warnings_list

    if preset == "log2p1":
        fin_mask = np.isfinite(arr)
        invalid_mask = fin_mask & (arr <= -1.0)
        valid_mask = fin_mask & (arr > -1.0)
        if bool(invalid_mask.any()):
            bad_cnt = int(invalid_mask.sum())
            warnings_list.append(
                f"log2(x + 1) on '{col}': {bad_cnt:,} value(s) <= -1 were set to missing."
            )
        out = np.full(len(arr), np.nan, dtype=np.float64)
        if bool(valid_mask.any()):
            out[valid_mask] = np.log2(arr[valid_mask] + 1.0)
        work[new_col] = out
        return work, {}, warnings_list

    if preset == "neg_log10":
        raw_floor = params.get("floor", 1e-300)
        if isinstance(raw_floor, bool):
            raise TransformError("Parameter 'floor' must be a positive finite number.")
        try:
            floor_val = float(raw_floor)
        except (TypeError, ValueError) as exc:
            raise TransformError(f"Invalid floor value {raw_floor!r}: must be a positive finite number.") from exc
        if not math.isfinite(floor_val) or floor_val <= 0.0:
            raise TransformError(f"Invalid floor value {floor_val!r}: must be > 0 and finite.")

        fin_mask = np.isfinite(arr)
        neg_mask = fin_mask & (arr < 0.0)
        zero_or_under_mask = fin_mask & (arr >= 0.0) & (arr < floor_val)
        valid_mask = fin_mask & (arr >= 0.0)

        if bool(neg_mask.any()):
            warnings_list.append(
                f"-log10(p) on '{col}': {int(neg_mask.sum()):,} negative value(s) were set to missing."
            )
        if bool(zero_or_under_mask.any()):
            warnings_list.append(
                f"-log10(p) on '{col}': {int(zero_or_under_mask.sum()):,} value(s) < {floor_val:g} "
                f"(including exact 0) were floored to {floor_val:g}."
            )
        out = np.full(len(arr), np.nan, dtype=np.float64)
        if bool(valid_mask.any()):
            clipped = np.maximum(arr[valid_mask], floor_val)
            out[valid_mask] = -np.log10(clipped) + 0.0
        work[new_col] = out
        return work, {}, warnings_list

    if preset == "arcsinh":
        raw_cofactor = params.get("cofactor", 5.0)
        if isinstance(raw_cofactor, bool):
            raise TransformError("Parameter 'cofactor' must be a positive finite number.")
        try:
            cofactor = float(raw_cofactor)
        except (TypeError, ValueError) as exc:
            raise TransformError(
                f"Invalid arcsinh cofactor {raw_cofactor!r}: must be a positive finite number."
            ) from exc
        if not math.isfinite(cofactor) or cofactor <= 0.0:
            raise TransformError(
                f"Invalid arcsinh cofactor {cofactor!r}: must be > 0 and finite (e.g., 5.0 for CyTOF or 150.0 for flow cytometry)."
            )
        fin_mask = np.isfinite(arr)
        out = np.full(len(arr), np.nan, dtype=np.float64)
        if bool(fin_mask.any()):
            out[fin_mask] = np.arcsinh(arr[fin_mask] / cofactor)
        work[new_col] = out
        return work, {}, warnings_list

    # preset == "zscore"
    group_by = params.get("group_by")
    if group_by is not None and group_by != "":
        grp_col = _require_col(work, group_by, "group_by")
        out = np.full(len(arr), np.nan, dtype=np.float64)
        zero_var_groups = 0
        grp_series = work[grp_col]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for _, grp_idx in grp_series.groupby(grp_series, dropna=True, sort=False).groups.items():
                pos = work.index.get_indexer(grp_idx)
                g_arr = arr[pos]
                g_fin_mask = np.isfinite(g_arr)
                g_fin = g_arr[g_fin_mask]
                if len(g_fin) < 2:
                    zero_var_groups += 1
                    continue
                sd = float(np.std(g_fin, ddof=1))
                mu = float(np.mean(g_fin))
                if not math.isfinite(sd) or not math.isfinite(mu) or sd == 0.0:
                    zero_var_groups += 1
                    continue
                out[pos[g_fin_mask]] = (g_fin - mu) / sd
        if zero_var_groups > 0:
            warnings_list.append(
                f"Z-score on '{col}' grouped by '{grp_col}': {zero_var_groups:,} group(s) had < 2 finite values "
                "or zero variance and were set to missing."
            )
        work[new_col] = out
        return work, {}, warnings_list

    fin_mask = np.isfinite(arr)
    fin = arr[fin_mask]
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if len(fin) < 2:
        warnings_list.append(
            f"Z-score on '{col}': fewer than 2 finite values available; result set to missing."
        )
    else:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            sd = float(np.std(fin, ddof=1))
            mu = float(np.mean(fin))
            if not math.isfinite(sd) or not math.isfinite(mu) or sd == 0.0:
                warnings_list.append(
                    f"Z-score on '{col}': column has zero variance or non-finite standard deviation (std = {sd}); result set to missing."
                )
            else:
                out[fin_mask] = (fin - mu) / sd
    work[new_col] = out
    return work, {}, warnings_list


def _op_cluster_merge(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, ColumnType], list[str]]:
    col = _require_col(df, params.get("column"))
    if column_types.get(col) == "numeric":
        raise TransformError(
            f"Typo clustering applies to categorical/text columns, but {col!r} is numeric."
        )
    mapping = params.get("mapping")
    if not isinstance(mapping, Mapping) or not mapping:
        raise TransformError(
            "cluster_merge requires a non-empty 'mapping' dictionary of {variant: canonical_value}."
        )
    clean_map: dict[str, str] = {}
    for k, v in mapping.items():
        if not isinstance(k, str) or not isinstance(v, str) or not v.strip():
            raise TransformError(
                "All cluster_merge keys must be strings and canonical targets must be non-empty strings."
            )
        clean_map[k] = v

    work = df.copy(deep=True)
    series = work[col]
    # Replace only exact non-null string matches, leaving missing values untouched
    non_null_mask = series.notna()
    replaced = series.astype("str").where(~non_null_mask, series.astype("str").replace(clean_map))
    work[col] = replaced.where(non_null_mask, np.nan)
    return work, {}, []


# ---------------------------------------------------------------------------
# 3B. DataLens v3 Workflow Transforms (V3-34, V3-37, V3-23)
# ---------------------------------------------------------------------------


def _strip_known_file_extension(text: str) -> str:
    """Strip known tabular data extensions (including .csv.gz / .tsv.gz) from a filename string."""
    lowered = text.lower()
    for ext in _COMPOUND_EXTS:
        if lowered.endswith(ext):
            return text[: -len(ext)]
    for ext in _SIMPLE_EXTS:
        if lowered.endswith(ext):
            return text[: -len(ext)]
    return text


def extract_tokens_from_strings(
    values: Sequence[Optional[str]],
    params: Mapping[str, Any],
) -> tuple[list[str], dict[str, list[Optional[str]]], int, int, list[str]]:
    """Parse structured metadata tokens from a sequence of strings via delimiter split or named regex.

    Returns ``(field_names, extracted_columns, matched_count, unmatched_count, warnings)``.
    """
    mode = params.get("mode", "delimiter")
    if mode not in ("delimiter", "regex"):
        raise TransformError(
            f"Unsupported extract_tokens mode {mode!r}. Choose 'delimiter' or 'regex'."
        )
    strip_ext = params.get("strip_extension", False)
    if not isinstance(strip_ext, bool):
        raise TransformError("Parameter 'strip_extension' must be a boolean.")

    warnings_list: list[str] = []
    matched_count = 0
    unmatched_count = 0

    if mode == "delimiter":
        delim = params.get("delimiter", "_")
        if not isinstance(delim, str) or delim == "":
            raise TransformError(
                "Delimiter token extraction requires a non-empty 'delimiter' string (e.g. '_' or '-')."
            )
        raw_fields = params.get("fields")
        if not isinstance(raw_fields, list) or not raw_fields:
            raise TransformError(
                "Delimiter token extraction requires a non-empty 'fields' list of output column names."
            )
        slot_names: list[Optional[str]] = []
        field_names: list[str] = []
        seen_fields: set[str] = set()
        for item in raw_fields:
            if item is None or (isinstance(item, str) and item.strip() == ""):
                slot_names.append(None)
                continue
            if not isinstance(item, str):
                raise TransformError("Every entry in 'fields' must be a column name string or empty skip slot.")
            clean = item.strip()
            if clean in seen_fields:
                raise TransformError(f"Duplicate target field name {clean!r} in 'fields'.")
            seen_fields.add(clean)
            slot_names.append(clean)
            field_names.append(clean)

        if not field_names:
            raise TransformError("At least one non-empty target field name is required in 'fields'.")

        extracted: dict[str, list[Optional[str]]] = {f: [] for f in field_names}
        required_slots = [idx for idx, nm in enumerate(slot_names) if nm is not None]
        for raw_val in values:
            if raw_val is None or pd.isna(raw_val):
                unmatched_count += 1
                for f in field_names:
                    extracted[f].append(None)
                continue
            text = str(raw_val)
            if strip_ext:
                text = _strip_known_file_extension(text)
            parts = text.split(delim)
            row_ok = True
            for idx, nm in enumerate(slot_names):
                if nm is None:
                    continue
                if idx < len(parts) and parts[idx] != "":
                    extracted[nm].append(parts[idx])
                else:
                    extracted[nm].append(None)
                    row_ok = False
            if row_ok and required_slots:
                matched_count += 1
            else:
                unmatched_count += 1

        if unmatched_count > 0:
            warnings_list.append(
                f"Token extraction ({delim!r}): {unmatched_count:,} of {len(values):,} value(s) "
                "had fewer tokens than requested fields; missing slots set to NA."
            )
        return field_names, extracted, matched_count, unmatched_count, warnings_list

    # mode == "regex"
    pattern = params.get("pattern")
    if not isinstance(pattern, str) or not pattern.strip():
        raise TransformError(
            "Regex token extraction requires a non-empty 'pattern' with named groups like '(?P<plate>Plate\\d+)'."
        )
    if len(pattern) > MAX_TOKEN_REGEX_LENGTH:
        raise TransformError(
            f"Regex pattern exceeds maximum length of {MAX_TOKEN_REGEX_LENGTH} characters."
        )
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise TransformError(f"Invalid regular expression {pattern!r}: {exc}") from exc

    if not compiled.groupindex:
        raise TransformError(
            "Regex pattern must include at least one named capture group, e.g. '(?P<plate>[^_]+)_(?P<dose>[^_]+)'."
        )

    field_names = [
        name for name, _ in sorted(compiled.groupindex.items(), key=lambda kv: kv[1])
    ]
    extracted = {f: [] for f in field_names}

    for raw_val in values:
        if raw_val is None or pd.isna(raw_val):
            unmatched_count += 1
            for f in field_names:
                extracted[f].append(None)
            continue
        text = str(raw_val)
        if strip_ext:
            text = _strip_known_file_extension(text)
        m = compiled.search(text)
        if m is None:
            unmatched_count += 1
            for f in field_names:
                extracted[f].append(None)
        else:
            matched_count += 1
            gd = m.groupdict()
            for f in field_names:
                val = gd.get(f)
                extracted[f].append(val if (val is not None and val != "") else None)

    if unmatched_count > 0:
        warnings_list.append(
            f"Regex token extraction: {unmatched_count:,} of {len(values):,} value(s) did not match pattern."
        )
    return field_names, extracted, matched_count, unmatched_count, warnings_list


def preview_extract_tokens(
    samples: Sequence[str],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    """Return live structured preview of delimiter or named-regex token extraction over sample strings."""
    clean_samples = [str(s) for s in samples[:200]]
    field_names, extracted, matched_cnt, unmatched_cnt, warns = extract_tokens_from_strings(
        clean_samples, params
    )
    rows: list[dict[str, Any]] = []
    for idx, inp in enumerate(clean_samples):
        vals = {f: extracted[f][idx] for f in field_names}
        is_matched = all(v is not None for v in vals.values()) if field_names else False
        rows.append({"input": inp, "matched": is_matched, "extracted": vals})
    return {
        "fields": field_names,
        "rows": rows,
        "matched_count": int(matched_cnt),
        "unmatched_count": int(unmatched_cnt),
        "warnings": warns,
    }


def _op_extract_tokens(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, ColumnType], list[str]]:
    """Extract structured metadata columns from an existing text/categorical column (V3-37)."""
    _ = column_types
    col = _require_col(df, params.get("column"))
    work = df.copy(deep=True)
    series = work[col]
    raw_vals: list[Optional[str]] = [
        None if pd.isna(v) else str(v) for v in series.tolist()
    ]
    field_names, extracted, _, _, warns = extract_tokens_from_strings(raw_vals, params)

    for fname in field_names:
        work[fname] = pd.Series(extracted[fname], index=work.index, dtype="str")

    return work, {}, warns


def _op_unpivot(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, ColumnType], list[str]]:
    """Wide-to-long reshape (pandas.melt) with optional drop_na and var_name token split (V3-34)."""
    _ = column_types
    raw_id_vars = params.get("id_vars")
    if raw_id_vars is None:
        id_vars: list[str] = []
    elif isinstance(raw_id_vars, str):
        id_vars = [_require_col(df, raw_id_vars, "id_vars")]
    elif isinstance(raw_id_vars, list):
        id_vars = [_require_col(df, c, "id_vars") for c in raw_id_vars]
    else:
        raise TransformError("Parameter 'id_vars' must be a list of column names.")
    if len(set(id_vars)) != len(id_vars):
        raise TransformError("Parameter 'id_vars' contains duplicate column names.")

    raw_val_vars = params.get("value_vars")
    if raw_val_vars is None or (isinstance(raw_val_vars, list) and len(raw_val_vars) == 0):
        id_set = set(id_vars)
        value_vars = [str(c) for c in df.columns if str(c) not in id_set]
    elif isinstance(raw_val_vars, str):
        value_vars = [_require_col(df, raw_val_vars, "value_vars")]
    elif isinstance(raw_val_vars, list):
        value_vars = [_require_col(df, c, "value_vars") for c in raw_val_vars]
    else:
        raise TransformError("Parameter 'value_vars' must be a list of column names.")

    if not value_vars:
        raise TransformError(
            "Unpivot requires at least one column in 'value_vars' (not all columns can be id_vars)."
        )
    if len(set(value_vars)) != len(value_vars):
        raise TransformError("Parameter 'value_vars' contains duplicate column names.")
    overlap = set(id_vars) & set(value_vars)
    if overlap:
        raise TransformError(
            f"Columns cannot appear in both 'id_vars' and 'value_vars': {', '.join(sorted(overlap))}."
        )

    raw_var_name = params.get("var_name", "variable")
    raw_val_name = params.get("value_name", "value")
    if not isinstance(raw_var_name, str) or not raw_var_name.strip():
        raise TransformError("Parameter 'var_name' must be a non-empty column name.")
    if not isinstance(raw_val_name, str) or not raw_val_name.strip():
        raise TransformError("Parameter 'value_name' must be a non-empty column name.")
    var_name = raw_var_name.strip()
    value_name = raw_val_name.strip()
    if var_name == value_name:
        raise TransformError("Parameters 'var_name' and 'value_name' must be distinct.")
    if var_name in set(id_vars) or value_name in set(id_vars):
        raise TransformError(
            f"Parameters 'var_name' ({var_name!r}) and 'value_name' ({value_name!r}) cannot collide with id_vars."
        )

    drop_na = params.get("drop_na", False)
    if not isinstance(drop_na, bool):
        raise TransformError("Parameter 'drop_na' must be a boolean.")

    est_rows = len(df) * len(value_vars)
    if est_rows > MAX_UNPIVOT_ROWS:
        raise TransformError(
            f"Unpivot would produce {est_rows:,} rows, exceeding the safe limit of {MAX_UNPIVOT_ROWS:,} rows. "
            "Select fewer value columns or filter rows first."
        )

    work = df.copy(deep=True)
    melted = pd.melt(
        work,
        id_vars=id_vars,
        value_vars=value_vars,
        var_name=var_name,
        value_name=value_name,
    )
    if drop_na:
        melted = melted.dropna(subset=[value_name])
    melted = melted.reset_index(drop=True)

    warnings_list: list[str] = []
    split_var = params.get("split_var")
    if split_var is not None:
        if not isinstance(split_var, Mapping):
            raise TransformError("Parameter 'split_var' must be a JSON object with token extraction settings.")
        raw_var_vals = [None if pd.isna(v) else str(v) for v in melted[var_name].tolist()]
        f_names, extracted, _, _, split_warns = extract_tokens_from_strings(raw_var_vals, split_var)
        warnings_list.extend(split_warns)
        for fn in f_names:
            if fn in set(id_vars) or fn == value_name:
                raise TransformError(
                    f"split_var target column {fn!r} collides with an existing output column."
                )
            melted[fn] = pd.Series(extracted[fn], index=melted.index, dtype="str")

    if len(melted) > ROW_WARNING_THRESHOLD:
        warnings_list.append(
            f"Unpivoted dataset contains {len(melted):,} rows (exceeds {ROW_WARNING_THRESHOLD:,} row warning threshold)."
        )

    return melted, {}, warnings_list


def _parse_plate_col_number(header: str, max_col: int) -> Optional[int]:
    """Parse a plate grid column header ('1', '01', 'Col1', 'C12') to 1..max_col or None."""
    m = _PLATE_COL_HEADER_RE.match(str(header).strip())
    if not m:
        return None
    val = int(m.group(1))
    return val if 1 <= val <= max_col else None


def _op_unpivot_plate_grid(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, ColumnType], list[str]]:
    """Unpivot an 8x12 (96-well) or 16x24 (384-well) plate matrix into tidy well records (V3-34)."""
    _ = column_types
    plate_format = str(params.get("plate_format", "auto")).strip().lower()
    if plate_format not in ("auto", "96", "384"):
        raise TransformError(
            f"Unsupported plate_format {plate_format!r}. Allowed: 'auto', '96', or '384'."
        )

    raw_val_name = params.get("value_name", "value")
    if not isinstance(raw_val_name, str) or not raw_val_name.strip():
        raise TransformError("Parameter 'value_name' must be a non-empty column name.")
    value_name = raw_val_name.strip()
    if value_name in ("well", "row_letter", "col_num"):
        raise TransformError(
            f"Parameter 'value_name' cannot be {value_name!r} (reserved plate coordinate column)."
        )

    zero_pad = params.get("zero_pad_well", True)
    if not isinstance(zero_pad, bool):
        raise TransformError("Parameter 'zero_pad_well' must be a boolean.")
    drop_na = params.get("drop_na", False)
    if not isinstance(drop_na, bool):
        raise TransformError("Parameter 'drop_na' must be a boolean.")

    plate_id_col_param = params.get("plate_id_col")
    plate_id_col: Optional[str] = None
    if plate_id_col_param is not None and str(plate_id_col_param).strip() != "":
        plate_id_col = _require_col(df, plate_id_col_param, "plate_id_col")

    plate_id_const = params.get("plate_id")
    if plate_id_const is not None:
        plate_id_const = str(plate_id_const).strip()
        if not plate_id_const:
            plate_id_const = None

    row_label_param = params.get("row_label_col")
    row_label_col: Optional[str] = None
    if row_label_param is not None and str(row_label_param).strip() != "":
        row_label_col = _require_col(df, row_label_param, "row_label_col")
    else:
        valid_letters_all = set(_PLATE_ROW_384)
        for col in df.columns:
            col_s = str(col)
            if col_s == plate_id_col:
                continue
            non_null = df[col_s].dropna()
            if len(non_null) == 0:
                continue
            vals_upper = {str(v).strip().upper() for v in non_null.tolist()}
            if vals_upper and vals_upper.issubset(valid_letters_all):
                row_label_col = col_s
                break
        if row_label_col is None:
            for col in df.columns:
                col_s = str(col)
                if col_s == plate_id_col or _parse_plate_col_number(col_s, 24) is not None:
                    continue
                if col_s.strip().lower() in {"row", "rows", "row_letter", "well_row", "plate_row"}:
                    row_label_col = col_s
                    break

    excluded_cols = {c for c in (row_label_col, plate_id_col) if c is not None}

    raw_value_cols = params.get("value_cols")
    col_pairs: list[tuple[str, int]] = []
    if raw_value_cols is not None and len(raw_value_cols) > 0:
        if not isinstance(raw_value_cols, list):
            raise TransformError("Parameter 'value_cols' must be a list of column names.")
        for idx, c in enumerate(raw_value_cols, start=1):
            cname = _require_col(df, c, "value_cols")
            parsed_num = _parse_plate_col_number(cname, 24)
            col_pairs.append((cname, parsed_num if parsed_num is not None else idx))
    else:
        for col in df.columns:
            col_s = str(col)
            if col_s in excluded_cols:
                continue
            parsed_num = _parse_plate_col_number(col_s, 24)
            if parsed_num is not None:
                col_pairs.append((col_s, parsed_num))

    if not col_pairs:
        raise TransformError(
            "Could not find plate well columns (1–12 or 1–24). "
            "Pass explicit 'value_cols' or ensure column headers match 1..12 / 1..24."
        )

    if row_label_col is not None:
        raw_letters = [
            "" if pd.isna(v) else str(v).strip().upper()
            for v in df[row_label_col].tolist()
        ]
    else:
        n_rows = len(df)
        inferred_span = 16 if (plate_format == "384" or len(col_pairs) > 12 or n_rows > 8) else 8
        if plate_id_col is None and n_rows > inferred_span:
            raise TransformError(
                f"Plate grid has {n_rows} rows without a row-label column (expected <= {inferred_span}). "
                "Specify 'row_label_col' or 'plate_id_col'."
            )
        alphabet = _PLATE_ROW_384 if inferred_span == 16 else _PLATE_ROW_96
        raw_letters = [alphabet[i % inferred_span] for i in range(n_rows)]

    max_col_num = max(cn for _, cn in col_pairs)
    non_empty_letters = [lt for lt in raw_letters if lt != ""]
    has_384_letter = any(lt in set(_PLATE_ROW_384[8:]) for lt in non_empty_letters)
    if plate_format == "auto":
        resolved_fmt = "384" if (max_col_num > 12 or len(col_pairs) > 12 or has_384_letter) else "96"
    else:
        resolved_fmt = plate_format

    allowed_letters = set(_PLATE_ROW_384 if resolved_fmt == "384" else _PLATE_ROW_96)
    max_allowed_col = 24 if resolved_fmt == "384" else 12
    expected_wells = 384 if resolved_fmt == "384" else 96

    bad_letters = sorted({lt for lt in non_empty_letters if lt not in allowed_letters})
    if bad_letters:
        raise TransformError(
            f"Invalid row letter(s) {bad_letters[:5]} for a {resolved_fmt}-well plate "
            f"(expected A–{'P' if resolved_fmt == '384' else 'H'})."
        )
    bad_cols = [cn for _, cn in col_pairs if cn < 1 or cn > max_allowed_col]
    if bad_cols:
        raise TransformError(
            f"Plate column number(s) {bad_cols[:5]} out of range 1–{max_allowed_col} for a {resolved_fmt}-well plate."
        )

    out_plate_ids: list[Optional[str]] = []
    out_wells: list[str] = []
    out_rows: list[str] = []
    out_cols: list[int] = []
    out_vals: list[Any] = []
    include_plate_col = plate_id_col is not None or plate_id_const is not None

    plate_series_vals = (
        [None if pd.isna(v) else str(v) for v in df[plate_id_col].tolist()]
        if plate_id_col is not None
        else [plate_id_const] * len(df)
    )

    per_plate_well_counts: dict[str, int] = {}
    per_plate_seen_wells: dict[str, set[str]] = {}
    dup_wells_count = 0

    for row_idx in range(len(df)):
        r_letter = raw_letters[row_idx]
        if not r_letter:
            continue
        pid_val = plate_series_vals[row_idx]
        pid_key = "__single__" if pid_val is None else pid_val
        for col_name, col_num in col_pairs:
            val = df[col_name].iloc[row_idx]
            if drop_na and pd.isna(val):
                continue
            well_id = f"{r_letter}{col_num:02d}" if zero_pad else f"{r_letter}{col_num}"
            seen_set = per_plate_seen_wells.setdefault(pid_key, set())
            if well_id in seen_set:
                dup_wells_count += 1
            else:
                seen_set.add(well_id)
            per_plate_well_counts[pid_key] = per_plate_well_counts.get(pid_key, 0) + 1
            if include_plate_col:
                out_plate_ids.append(pid_val)
            out_wells.append(well_id)
            out_rows.append(r_letter)
            out_cols.append(col_num)
            out_vals.append(val)

    data_dict: dict[str, Any] = {}
    if include_plate_col:
        out_pid_col = plate_id_col if plate_id_col is not None else "plate_id"
        data_dict[out_pid_col] = pd.Series(out_plate_ids, dtype="str")
    data_dict["well"] = pd.Series(out_wells, dtype="str")
    data_dict["row_letter"] = pd.Series(out_rows, dtype="str")
    data_dict["col_num"] = pd.Series(out_cols, dtype=np.int64)
    data_dict[value_name] = pd.Series(out_vals)

    out_df = pd.DataFrame(data_dict).reset_index(drop=True)
    warnings_list: list[str] = []
    for pid_key, cnt in per_plate_well_counts.items():
        if cnt != expected_wells:
            label = f"plate '{pid_key}'" if pid_key != "__single__" else f"{resolved_fmt}-well plate"
            warnings_list.append(
                f"Ragged plate grid warning: {label} yielded {cnt:,} well(s) (expected {expected_wells})."
            )
    if dup_wells_count > 0:
        warnings_list.append(
            f"Plate grid contained {dup_wells_count:,} duplicate well coordinate(s) within the same plate."
        )

    return out_df, {}, warnings_list


def _op_tag_selection(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    params: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, ColumnType], list[str]]:
    """Tag brushed/lassoed rows into a new or existing categorical label column (V3-23 / M3)."""
    _ = column_types
    raw_new = params.get("new_column")
    if not isinstance(raw_new, str) or not raw_new.strip():
        raise TransformError("tag_selection requires a non-empty 'new_column' name.")
    new_col = raw_new.strip()

    match_mode = params.get("match_mode", "row_indices")
    if match_mode not in ("row_indices", "id_values"):
        raise TransformError(
            f"Unsupported match_mode {match_mode!r}. Allowed: 'row_indices' or 'id_values'."
        )

    raw_sel_lbl = params.get("selected_label", "Selected")
    if not isinstance(raw_sel_lbl, str) or not raw_sel_lbl.strip():
        raise TransformError("Parameter 'selected_label' must be a non-empty string.")
    selected_label = raw_sel_lbl.strip()

    raw_unsel_lbl = params.get("unselected_label", "Other")
    if raw_unsel_lbl is not None and not isinstance(raw_unsel_lbl, str):
        raise TransformError("Parameter 'unselected_label' must be a string or null.")
    unselected_label: Optional[str] = (
        raw_unsel_lbl.strip() if isinstance(raw_unsel_lbl, str) and raw_unsel_lbl.strip() else None
    )

    merge_existing = params.get("merge_into_existing", False)
    if not isinstance(merge_existing, bool):
        raise TransformError("Parameter 'merge_into_existing' must be a boolean.")

    n_rows = len(df)
    warnings_list: list[str] = []

    if match_mode == "row_indices":
        raw_indices = params.get("selected_indices")
        if not isinstance(raw_indices, list):
            raise TransformError("match_mode='row_indices' requires a list of integer 'selected_indices'.")
        valid_indices: set[int] = set()
        oob_count = 0
        for item in raw_indices:
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise TransformError(
                    f"Invalid row index {item!r} in 'selected_indices': expected non-negative integers."
                )
            if item < n_rows:
                valid_indices.add(item)
            else:
                oob_count += 1
        if oob_count > 0:
            warnings_list.append(
                f"tag_selection: ignored {oob_count:,} out-of-range row index(es) (>= {n_rows:,})."
            )
        selected_mask = np.zeros(n_rows, dtype=bool)
        if valid_indices:
            selected_mask[list(valid_indices)] = True
    else:
        id_col = _require_col(df, params.get("id_column"), "id_column")
        raw_vals = params.get("selected_values")
        if not isinstance(raw_vals, list) or not raw_vals:
            raise TransformError(
                "match_mode='id_values' requires a non-empty list of 'selected_values'."
            )
        target_set: set[str] = set()
        for item in raw_vals:
            if item is None or isinstance(item, bool):
                raise TransformError("All entries in 'selected_values' must be non-null strings or numbers.")
            target_set.add(str(item))
        id_series = df[id_col]
        if pd.api.types.is_numeric_dtype(id_series.dtype):
            str_ids = _numeric_series_to_clean_string(id_series)
        else:
            str_ids = id_series.astype("str")
        selected_mask = (id_series.notna() & str_ids.isin(target_set)).to_numpy(dtype=bool)

    work = df.copy(deep=True)
    if merge_existing and new_col in work.columns:
        base_s = work[new_col]
        if pd.api.types.is_numeric_dtype(base_s.dtype):
            base_vals = _numeric_series_to_clean_string(base_s).tolist()
        else:
            base_vals = [None if pd.isna(v) else str(v) for v in base_s.tolist()]
        tagged = [
            selected_label if selected_mask[i] else (base_vals[i] if base_vals[i] is not None else unselected_label)
            for i in range(n_rows)
        ]
    else:
        tagged = [selected_label if selected_mask[i] else unselected_label for i in range(n_rows)]

    work[new_col] = pd.Series(tagged, index=work.index, dtype="str")
    return work, {}, warnings_list


# ---------------------------------------------------------------------------
# 4. Multi-Dataset Join & Concatenate (B03)
# ---------------------------------------------------------------------------


def _normalize_join_keys(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_on: str | Sequence[str],
    right_on: str | Sequence[str],
    how: str,
) -> tuple[list[str], list[str]]:
    if how not in ALLOWED_JOIN_HOW:
        raise TransformError(
            f"Unsupported join type {how!r}. Allowed: 'inner', 'left', 'right', 'outer'."
        )
    l_keys = [left_on] if isinstance(left_on, str) else list(left_on)
    r_keys = [right_on] if isinstance(right_on, str) else list(right_on)

    if not l_keys or not r_keys:
        raise TransformError("Join requires at least one key column on both left and right datasets.")
    if len(l_keys) != len(r_keys):
        raise TransformError(
            f"left_on ({len(l_keys)} columns) and right_on ({len(r_keys)} columns) must have the same length."
        )

    for lk in l_keys:
        if lk not in left_df.columns:
            raise TransformError(f"Left join key column {lk!r} does not exist in the left dataset.")
    for rk in r_keys:
        if rk not in right_df.columns:
            raise TransformError(f"Right join key column {rk!r} does not exist in the right dataset.")

    for lk, rk in zip(l_keys, r_keys):
        l_num = pd.api.types.is_numeric_dtype(left_df[lk].dtype)
        r_num = pd.api.types.is_numeric_dtype(right_df[rk].dtype)
        if l_num != r_num:
            l_kind = "numeric" if l_num else "text/categorical"
            r_kind = "numeric" if r_num else "text/categorical"
            raise TransformError(
                f"Join key type mismatch: left column {lk!r} is {l_kind}, while right column {rk!r} is {r_kind}. "
                "Use 'Type Change' to align both key columns to the same type before joining."
            )

    return l_keys, r_keys


def preview_join(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_on: str | Sequence[str],
    right_on: str | Sequence[str],
    how: str = "inner",
) -> dict[str, Any]:
    """Compute exact pre-join key overlap, estimated output row count, and duplicate columns."""
    l_keys, r_keys = _normalize_join_keys(left_df, right_df, left_on, right_on, how)

    # Compute key multiplicity maps (matching pandas.merge semantics including NaN keys)
    left_tuples = list(left_df[l_keys].itertuples(index=False, name=None))
    right_tuples = list(right_df[r_keys].itertuples(index=False, name=None))

    def _canon_key(tup: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple("__DATALENS_NA__" if pd.isna(v) else v for v in tup)

    left_counts: dict[tuple[Any, ...], int] = {}
    for t in left_tuples:
        ck = _canon_key(t)
        left_counts[ck] = left_counts.get(ck, 0) + 1

    right_counts: dict[tuple[Any, ...], int] = {}
    for t in right_tuples:
        ck = _canon_key(t)
        right_counts[ck] = right_counts.get(ck, 0) + 1

    shared_keys = set(left_counts.keys()) & set(right_counts.keys())
    matched_left_rows = sum(left_counts[k] for k in shared_keys)
    matched_right_rows = sum(right_counts[k] for k in shared_keys)
    inner_rows = sum(left_counts[k] * right_counts[k] for k in shared_keys)

    unmatched_left = len(left_df) - matched_left_rows
    unmatched_right = len(right_df) - matched_right_rows

    if how == "inner":
        est_rows = inner_rows
    elif how == "left":
        est_rows = inner_rows + unmatched_left
    elif how == "right":
        est_rows = inner_rows + unmatched_right
    else:  # outer
        est_rows = inner_rows + unmatched_left + unmatched_right

    left_set = set(str(c) for c in left_df.columns)
    right_set = set(str(c) for c in right_df.columns)
    same_key_set = {lk for lk, rk in zip(l_keys, r_keys) if lk == rk}
    duplicate_columns = sorted((left_set & right_set) - same_key_set)

    return {
        "how": how,
        "left_rows": int(len(left_df)),
        "right_rows": int(len(right_df)),
        "matched_left_keys": int(matched_left_rows),
        "matched_right_keys": int(matched_right_rows),
        "unique_shared_keys": int(len(shared_keys)),
        "estimated_rows": int(est_rows),
        "duplicate_columns": duplicate_columns,
    }


def join_datasets(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_on: str | Sequence[str],
    right_on: str | Sequence[str],
    how: str = "inner",
    suffixes: tuple[str, str] = ("_left", "_right"),
) -> tuple[pd.DataFrame, list[str]]:
    """Non-destructively join two DataFrames with duplicate-column disambiguation."""
    l_keys, r_keys = _normalize_join_keys(left_df, right_df, left_on, right_on, how)

    if (
        not isinstance(suffixes, (tuple, list))
        or len(suffixes) != 2
        or not all(isinstance(s, str) and len(s) > 0 for s in suffixes)
        or suffixes[0] == suffixes[1]
    ):
        raise TransformError(
            "Parameter 'suffixes' must be a pair of two distinct non-empty strings, e.g. ('_left', '_right')."
        )

    warnings_list: list[str] = []
    same_key_set = {lk for lk, rk in zip(l_keys, r_keys) if lk == rk}
    overlap = sorted((set(left_df.columns) & set(right_df.columns)) - same_key_set)
    if overlap:
        warnings_list.append(
            f"Overlapping non-key column(s) {', '.join(overlap)} were disambiguated with suffixes "
            f"{suffixes[0]!r} and {suffixes[1]!r}."
        )

    merged = pd.merge(
        left_df.copy(deep=True),
        right_df.copy(deep=True),
        how=how,  # type: ignore[arg-type]
        left_on=l_keys,
        right_on=r_keys,
        suffixes=(suffixes[0], suffixes[1]),
    )
    final_headers, dup_warnings = _disambiguate_headers([str(c) for c in merged.columns])
    merged.columns = final_headers
    warnings_list.extend(dup_warnings)

    if len(merged) > ROW_WARNING_THRESHOLD:
        warnings_list.append(
            f"Joined dataset contains {len(merged):,} rows (exceeds {ROW_WARNING_THRESHOLD:,} row warning threshold)."
        )

    return merged.reset_index(drop=True), warnings_list


def concat_datasets(
    named_dfs: Sequence[tuple[str, pd.DataFrame]],
    join_mode: str = "outer",
    add_source_col: bool = True,
    source_col: str = "_source_dataset",
) -> tuple[pd.DataFrame, list[str]]:
    """Non-destructively stack 2+ datasets vertically with inner (shared) or outer (union) alignment."""
    if len(named_dfs) < 2:
        raise TransformError("Concatenate requires at least 2 datasets.")
    if join_mode not in ALLOWED_CONCAT_MODES:
        raise TransformError(
            f"Unsupported concat join_mode {join_mode!r}. Allowed: 'outer' (union) or 'inner' (shared columns)."
        )
    if add_source_col and (not isinstance(source_col, str) or not source_col.strip()):
        raise TransformError("Parameter 'source_col' must be a non-empty column name.")

    warnings_list: list[str] = []
    col_sets = [set(str(c) for c in df.columns) for _, df in named_dfs]
    shared_cols = set.intersection(*col_sets)
    union_cols = set.union(*col_sets)

    if join_mode == "inner" and not shared_cols:
        raise TransformError(
            "Concatenate in 'inner' mode failed: the selected datasets share no common columns. "
            "Switch to 'outer' (union) mode or rename columns to match first."
        )

    if join_mode == "inner" and len(shared_cols) < len(union_cols):
        dropped = sorted(union_cols - shared_cols)
        warnings_list.append(
            f"Inner concatenate kept {len(shared_cols)} shared column(s) and omitted: {', '.join(dropped)}."
        )
    elif join_mode == "outer" and len(shared_cols) < len(union_cols):
        padded = sorted(union_cols - shared_cols)
        warnings_list.append(
            f"Outer concatenate padded missing values for non-shared column(s): {', '.join(padded)}."
        )

    actual_source_col = source_col.strip() if add_source_col else ""
    if add_source_col and actual_source_col in union_cols:
        suffix = 1
        candidate = f"{actual_source_col}_{suffix}"
        while candidate in union_cols:
            suffix += 1
            candidate = f"{actual_source_col}_{suffix}"
        warnings_list.append(
            f"Provenance column '{actual_source_col}' conflicted with an existing column and was named '{candidate}'."
        )
        actual_source_col = candidate

    frames: list[pd.DataFrame] = []
    for name, df in named_dfs:
        copy_df = df.copy(deep=True)
        if add_source_col:
            copy_df[actual_source_col] = pd.Series([str(name)] * len(copy_df), index=copy_df.index, dtype="str")
        frames.append(copy_df)

    combined = pd.concat(frames, axis=0, join=join_mode, ignore_index=True)

    # Reorder so provenance column appears cleanly at the end if present
    if add_source_col and actual_source_col in combined.columns:
        cols_order = [c for c in combined.columns if c != actual_source_col] + [actual_source_col]
        combined = combined[cols_order]

    if len(combined) > ROW_WARNING_THRESHOLD:
        warnings_list.append(
            f"Concatenated dataset contains {len(combined):,} rows (exceeds {ROW_WARNING_THRESHOLD:,} row warning threshold)."
        )

    return combined.reset_index(drop=True), warnings_list


# ---------------------------------------------------------------------------
# 5. Step Replay, History, Undo/Redo, Rollback & JSON Recipes (B07)
# ---------------------------------------------------------------------------


def _default_step_label(op: str, params: Mapping[str, Any]) -> str:
    """Generate a concise human-readable label for a transform step."""
    if op == "derived":
        return f"Derive {params.get('new_column', 'column')}"
    if op == "rename":
        return "Rename columns"
    if op == "type_change":
        return f"Set {params.get('column', 'column')} to {params.get('target_type', 'type')}"
    if op == "missing":
        action = params.get("action", "handle")
        strat = params.get("strategy", "")
        return f"Missing: {action}" + (f" ({strat})" if strat else "")
    if op == "deduplicate":
        return "Deduplicate rows"
    if op == "groupby":
        return "Group-by aggregate"
    if op == "pivot":
        return f"Pivot by {params.get('columns', 'column')}"
    if op == "biotech_preset":
        return f"Preset {params.get('preset', '')} on {params.get('column', '')}"
    if op == "cluster_merge":
        return f"Merge typos in {params.get('column', 'column')}"
    if op == "unpivot":
        return f"Unpivot to {params.get('var_name', 'variable')}/{params.get('value_name', 'value')}"
    if op == "unpivot_plate_grid":
        fmt = params.get("plate_format", "auto")
        return f"Unpivot {fmt}-well plate grid"
    if op == "extract_tokens":
        return f"Extract tokens from {params.get('column', 'column')}"
    if op == "tag_selection":
        return f"Tag selection into {params.get('new_column', 'column')}"
    return op


def _apply_single_step(
    df: pd.DataFrame,
    column_types: Mapping[str, ColumnType],
    step: TransformStep,
    explicit_types: dict[str, ColumnType],
) -> tuple[
    pd.DataFrame,
    list[ColumnMeta],
    dict[str, ColumnType],
    list[str],
    dict[str, ColumnType],
    list[str],
]:
    """Execute one TransformStep on a copy and return updated DataFrame, schema, overrides, warnings."""
    op = step.op
    params = step.params

    if op not in SUPPORTED_STEP_OPS:
        raise TransformError(
            f"Unsupported transform operation {op!r}. "
            f"Allowed operations: {', '.join(sorted(SUPPORTED_STEP_OPS))}."
        )

    if op == "derived":
        next_df, new_ov, step_warns = _op_derived(df, column_types, params)
    elif op == "rename":
        next_df, new_ov, step_warns = _op_rename(df, column_types, params)
    elif op == "type_change":
        next_df, new_ov, step_warns = _op_type_change(df, column_types, params)
    elif op == "missing":
        next_df, new_ov, step_warns = _op_missing(df, column_types, params)
    elif op == "deduplicate":
        next_df, new_ov, step_warns = _op_deduplicate(df, column_types, params)
    elif op == "groupby":
        next_df, new_ov, step_warns = _op_groupby(df, column_types, params)
    elif op == "pivot":
        next_df, new_ov, step_warns = _op_pivot(df, column_types, params)
    elif op == "biotech_preset":
        next_df, new_ov, step_warns = _op_biotech_preset(df, column_types, params)
    elif op == "cluster_merge":
        next_df, new_ov, step_warns = _op_cluster_merge(df, column_types, params)
    elif op == "unpivot":
        next_df, new_ov, step_warns = _op_unpivot(df, column_types, params)
    elif op == "unpivot_plate_grid":
        next_df, new_ov, step_warns = _op_unpivot_plate_grid(df, column_types, params)
    elif op == "extract_tokens":
        next_df, new_ov, step_warns = _op_extract_tokens(df, column_types, params)
    elif op == "tag_selection":
        next_df, new_ov, step_warns = _op_tag_selection(df, column_types, params)
    else:  # pragma: no cover
        raise TransformError(f"Unsupported transform operation {op!r}.")

    # Propagate explicit type overrides across renames / schema changes cleanly
    next_explicit = dict(explicit_types)
    if op == "rename":
        raw_map = params.get("mapping") or (
            {params["old_name"]: params["new_name"]}
            if "old_name" in params and "new_name" in params
            else {}
        )
        remapped: dict[str, ColumnType] = {}
        for k, v in next_explicit.items():
            remapped[str(raw_map.get(k, k)).strip()] = v
        next_explicit = remapped
    elif op in ("groupby", "pivot", "unpivot", "unpivot_plate_grid"):
        next_explicit = {}
    elif op in ("derived", "tag_selection"):
        # Overwriting an existing column clears any prior explicit override on that column
        new_col = str(params.get("new_column", "")).strip()
        next_explicit.pop(new_col, None)

    next_explicit.update(new_ov)
    # Prune any override whose column is no longer present
    existing_cols = set(str(c) for c in next_df.columns)
    next_explicit = {k: v for k, v in next_explicit.items() if k in existing_cols}

    inf_df, cols_meta, col_types, num_cols, schema_warns, _ = infer_dataframe_schema(
        next_df,
        type_overrides=next_explicit or None,
    )
    return inf_df, cols_meta, col_types, num_cols, next_explicit, step_warns + schema_warns


def _replay_steps(
    original_df: pd.DataFrame,
    base_type_overrides: Mapping[str, ColumnType],
    steps: Sequence[TransformStep],
    step_cursor: int,
) -> tuple[
    pd.DataFrame,
    list[ColumnMeta],
    dict[str, ColumnType],
    list[str],
    list[StepHistoryEntry],
    list[str],
]:
    """Deterministically replay steps[:step_cursor] (plus preview undone steps) from original_df."""
    if step_cursor < 0 or step_cursor > len(steps):
        raise TransformError(
            f"Invalid step_cursor {step_cursor}: must be between 0 and {len(steps)}."
        )

    base_explicit = {
        k: v for k, v in base_type_overrides.items() if k in set(str(c) for c in original_df.columns)
    }
    cur_df, cur_meta, cur_types, cur_nums, _, _ = infer_dataframe_schema(
        original_df.copy(deep=True),
        type_overrides=base_explicit or None,
    )
    cur_explicit = dict(base_explicit)

    history: list[StepHistoryEntry] = []
    active_warnings: list[str] = []

    # Active steps: 0 .. step_cursor - 1
    for idx in range(step_cursor):
        step = steps[idx]
        cur_df, cur_meta, cur_types, cur_nums, cur_explicit, warns = _apply_single_step(
            cur_df, cur_types, step, cur_explicit
        )
        active_warnings.extend(warns)
        history.append(
            StepHistoryEntry(
                index=idx,
                id=step.id,
                op=step.op,
                label=step.label or _default_step_label(step.op, step.params),
                rows_after=int(len(cur_df)),
                cols_after=len(cur_meta),
                active=True,
            )
        )

    # Snapshot active state before evaluating inactive (undone) redo branch for timeline display
    active_df = cur_df
    active_meta = cur_meta
    active_types = cur_types
    active_nums = cur_nums

    if step_cursor < len(steps):
        redo_df = active_df.copy(deep=True)
        redo_types = dict(active_types)
        redo_explicit = dict(cur_explicit)
        for idx in range(step_cursor, len(steps)):
            step = steps[idx]
            try:
                redo_df, redo_meta, redo_types, _, redo_explicit, _ = _apply_single_step(
                    redo_df, redo_types, step, redo_explicit
                )
                r_after, c_after = int(len(redo_df)), len(redo_meta)
            except TransformError:
                r_after, c_after = int(len(redo_df)), int(len(redo_df.columns))
            history.append(
                StepHistoryEntry(
                    index=idx,
                    id=step.id,
                    op=step.op,
                    label=step.label or _default_step_label(step.op, step.params),
                    rows_after=r_after,
                    cols_after=c_after,
                    active=False,
                )
            )

    return active_df, active_meta, active_types, active_nums, history, active_warnings


def materialize_dataset(
    stored: StoredDataset,
    store: Optional[DatasetStore] = None,
) -> tuple[
    pd.DataFrame,
    list[ColumnMeta],
    dict[str, ColumnType],
    list[str],
    list[StepHistoryEntry],
    list[str],
]:
    """Replay stored.steps[:stored.step_cursor] from stored.original_df and synchronize state."""
    df, cols_meta, col_types, num_cols, history, warnings_list = _replay_steps(
        stored.original_df,
        stored.type_overrides,
        stored.steps,
        stored.step_cursor,
    )

    if store is not None:
        store.update_materialized(
            stored.dataset_id,
            df,
            columns=cols_meta,
            column_types=col_types,
            numeric_columns=num_cols,
            steps=stored.steps,
            step_cursor=stored.step_cursor,
        )
    else:
        stored.df = df
        stored.columns = list(cols_meta)
        stored.column_types = dict(col_types)
        stored.numeric_columns = list(num_cols)
        stored.total_rows = int(len(df))
        stored.invalidate_cache()

    return df, cols_meta, col_types, num_cols, history, warnings_list


def apply_new_step(
    store: DatasetStore,
    dataset_id: str,
    op: str,
    params: Mapping[str, Any],
    label: str = "",
) -> tuple[StoredDataset, list[StepHistoryEntry], list[str]]:
    """Validate, replay, and append a new transform step atomically (truncating undone redo steps)."""
    if not isinstance(params, Mapping):
        raise TransformError("Transform parameters must be a JSON object.")
    stored = store.get(dataset_id)
    new_step = TransformStep(
        id=uuid.uuid4().hex[:12],
        op=op,
        params=dict(params),
        label=label.strip() if isinstance(label, str) and label.strip() else _default_step_label(op, params),
    )

    candidate_steps = list(stored.steps[: stored.step_cursor]) + [new_step]
    candidate_cursor = len(candidate_steps)

    # Atomic replay BEFORE mutating stored state
    df, cols_meta, col_types, num_cols, history, warnings_list = _replay_steps(
        stored.original_df,
        stored.type_overrides,
        candidate_steps,
        candidate_cursor,
    )
    updated = store.update_materialized(
        dataset_id,
        df,
        columns=cols_meta,
        column_types=col_types,
        numeric_columns=num_cols,
        steps=candidate_steps,
        step_cursor=candidate_cursor,
    )
    return updated, history, warnings_list


def undo_step(
    store: DatasetStore,
    dataset_id: str,
) -> tuple[StoredDataset, list[StepHistoryEntry], list[str]]:
    """Step backward by 1 in the non-destructive step history."""
    stored = store.get(dataset_id)
    if stored.step_cursor <= 0:
        raise TransformError("Nothing to undo: dataset is already at its original unmodified state.")

    next_cursor = stored.step_cursor - 1
    df, cols_meta, col_types, num_cols, history, warnings_list = _replay_steps(
        stored.original_df,
        stored.type_overrides,
        stored.steps,
        next_cursor,
    )
    updated = store.update_materialized(
        dataset_id,
        df,
        columns=cols_meta,
        column_types=col_types,
        numeric_columns=num_cols,
        steps=stored.steps,
        step_cursor=next_cursor,
    )
    return updated, history, warnings_list


def redo_step(
    store: DatasetStore,
    dataset_id: str,
) -> tuple[StoredDataset, list[StepHistoryEntry], list[str]]:
    """Step forward by 1 in the non-destructive step history."""
    stored = store.get(dataset_id)
    if stored.step_cursor >= len(stored.steps):
        raise TransformError("Nothing to redo: dataset is already at the latest step.")

    next_cursor = stored.step_cursor + 1
    df, cols_meta, col_types, num_cols, history, warnings_list = _replay_steps(
        stored.original_df,
        stored.type_overrides,
        stored.steps,
        next_cursor,
    )
    updated = store.update_materialized(
        dataset_id,
        df,
        columns=cols_meta,
        column_types=col_types,
        numeric_columns=num_cols,
        steps=stored.steps,
        step_cursor=next_cursor,
    )
    return updated, history, warnings_list


def delete_step(
    store: DatasetStore,
    dataset_id: str,
    step_index: int,
) -> tuple[StoredDataset, list[StepHistoryEntry], list[str]]:
    """Remove a step by 0-based index and atomically replay remaining steps."""
    stored = store.get(dataset_id)
    if isinstance(step_index, bool) or not isinstance(step_index, int) or step_index < 0 or step_index >= len(stored.steps):
        raise TransformError(
            f"Invalid step_index {step_index!r}: dataset currently has {len(stored.steps)} step(s)."
        )

    candidate_steps = stored.steps[:step_index] + stored.steps[step_index + 1 :]
    candidate_cursor = stored.step_cursor - 1 if step_index < stored.step_cursor else stored.step_cursor
    candidate_cursor = max(0, min(candidate_cursor, len(candidate_steps)))

    df, cols_meta, col_types, num_cols, history, warnings_list = _replay_steps(
        stored.original_df,
        stored.type_overrides,
        candidate_steps,
        candidate_cursor,
    )
    updated = store.update_materialized(
        dataset_id,
        df,
        columns=cols_meta,
        column_types=col_types,
        numeric_columns=num_cols,
        steps=candidate_steps,
        step_cursor=candidate_cursor,
    )
    return updated, history, warnings_list


def rollback_to_step(
    store: DatasetStore,
    dataset_id: str,
    cursor: int,
) -> tuple[StoredDataset, list[StepHistoryEntry], list[str]]:
    """Jump step_cursor cleanly to any point in [0, len(steps)] (0 = original data)."""
    stored = store.get(dataset_id)
    if isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0 or cursor > len(stored.steps):
        raise TransformError(
            f"Invalid cursor {cursor!r}: must be an integer between 0 and {len(stored.steps)}."
        )

    df, cols_meta, col_types, num_cols, history, warnings_list = _replay_steps(
        stored.original_df,
        stored.type_overrides,
        stored.steps,
        cursor,
    )
    updated = store.update_materialized(
        dataset_id,
        df,
        columns=cols_meta,
        column_types=col_types,
        numeric_columns=num_cols,
        steps=stored.steps,
        step_cursor=cursor,
    )
    return updated, history, warnings_list


def export_recipe(stored: StoredDataset) -> dict[str, Any]:
    """Serialize active transform steps into a portable versioned JSON recipe."""
    active_steps = stored.steps[: stored.step_cursor]
    return {
        "schema_version": RECIPE_SCHEMA_VERSION,
        "steps": [step.model_dump() for step in active_steps],
    }


def apply_recipe(
    store: DatasetStore,
    dataset_id: str,
    recipe: Mapping[str, Any],
    *,
    replace: bool = False,
) -> tuple[StoredDataset, list[StepHistoryEntry], list[str]]:
    """Validate a JSON operation recipe strictly and replay atomically before mutating state."""
    if not isinstance(recipe, Mapping):
        raise TransformError("Invalid recipe: expected a JSON object with 'schema_version' and 'steps'.")

    version = recipe.get("schema_version")
    if version not in SUPPORTED_RECIPE_SCHEMA_VERSIONS:
        raise TransformError(
            f"Unsupported recipe schema_version {version!r}. Expected 2 or 3."
        )

    raw_steps = recipe.get("steps")
    if not isinstance(raw_steps, list):
        raise TransformError("Invalid recipe: 'steps' must be a list of transform objects.")

    parsed_steps: list[TransformStep] = []
    for idx, item in enumerate(raw_steps):
        if not isinstance(item, Mapping):
            raise TransformError(f"Invalid recipe step at index {idx}: expected a JSON object.")
        op = item.get("op")
        if not isinstance(op, str) or op not in SUPPORTED_STEP_OPS:
            raise TransformError(
                f"Invalid recipe step at index {idx}: unsupported op {op!r}. "
                f"Allowed: {', '.join(sorted(SUPPORTED_STEP_OPS))}."
            )
        params = item.get("params")
        if not isinstance(params, Mapping):
            raise TransformError(
                f"Invalid recipe step at index {idx} ({op!r}): 'params' must be a JSON object."
            )
        raw_id = item.get("id")
        step_id = str(raw_id) if isinstance(raw_id, str) and raw_id.strip() else uuid.uuid4().hex[:12]
        raw_label = item.get("label")
        label = (
            raw_label.strip()
            if isinstance(raw_label, str) and raw_label.strip()
            else _default_step_label(op, params)
        )
        parsed_steps.append(TransformStep(id=step_id, op=op, params=dict(params), label=label))

    stored = store.get(dataset_id)
    base_steps = [] if replace else list(stored.steps[: stored.step_cursor])
    candidate_steps = base_steps + parsed_steps
    candidate_cursor = len(candidate_steps)

    # Atomic validation + full replay BEFORE mutating stored state
    df, cols_meta, col_types, num_cols, history, warnings_list = _replay_steps(
        stored.original_df,
        stored.type_overrides,
        candidate_steps,
        candidate_cursor,
    )
    updated = store.update_materialized(
        dataset_id,
        df,
        columns=cols_meta,
        column_types=col_types,
        numeric_columns=num_cols,
        steps=candidate_steps,
        step_cursor=candidate_cursor,
    )
    return updated, history, warnings_list


# ---------------------------------------------------------------------------
# 6. Step Diff & Retention Audit Inspector (V3-38 / R-WF-07)
# ---------------------------------------------------------------------------


def compute_step_diff(
    original_df: pd.DataFrame,
    base_type_overrides: Mapping[str, ColumnType],
    steps: Sequence[TransformStep],
    step_index: int,
    *,
    max_sample_rows: int = 10,
) -> dict[str, Any]:
    """Compute exact before-vs-after row, column, NaN, and group-imbalance delta for step_index."""
    if (
        isinstance(step_index, bool)
        or not isinstance(step_index, int)
        or step_index < 0
        or step_index >= len(steps)
    ):
        raise TransformError(
            f"Invalid step_index {step_index!r}: dataset has {len(steps)} transform step(s)."
        )
    if (
        isinstance(max_sample_rows, bool)
        or not isinstance(max_sample_rows, int)
        or max_sample_rows < 0
        or max_sample_rows > 100
    ):
        raise TransformError("Parameter 'max_sample_rows' must be an integer between 0 and 100.")

    df_before, _, types_before, _, _, _ = _replay_steps(
        original_df,
        base_type_overrides,
        steps,
        step_index,
    )
    df_after, _, types_after, _, _, step_warnings = _replay_steps(
        original_df,
        base_type_overrides,
        steps,
        step_index + 1,
    )

    step = steps[step_index]
    rows_before = int(len(df_before))
    rows_after = int(len(df_after))
    row_delta = rows_after - rows_before
    retention_pct = 100.0 if rows_before == 0 else round((rows_after / rows_before) * 100.0, 2)

    cols_before_list = [str(c) for c in df_before.columns]
    cols_after_list = [str(c) for c in df_after.columns]
    cols_before_set = set(cols_before_list)
    cols_after_set = set(cols_after_list)

    columns_added = [c for c in cols_after_list if c not in cols_before_set]
    columns_removed = [c for c in cols_before_list if c not in cols_after_set]
    shared_cols = [c for c in cols_after_list if c in cols_before_set]

    columns_type_changed: list[dict[str, str]] = []
    for c in shared_cols:
        bt = types_before.get(c)
        at = types_after.get(c)
        if bt is not None and at is not None and bt != at:
            columns_type_changed.append({"column": c, "before_type": bt, "after_type": at})

    nan_deltas: list[dict[str, Any]] = []
    for c in cols_after_list:
        na_after = int(df_after[c].isna().sum())
        na_before = int(df_before[c].isna().sum()) if c in cols_before_set else 0
        delta = na_after - na_before
        if delta != 0 or (c in columns_added and na_after > 0):
            nan_deltas.append(
                {
                    "column": c,
                    "nan_before": na_before,
                    "nan_after": na_after,
                    "nan_delta": delta,
                }
            )

    row_realigning_ops = {"groupby", "pivot", "unpivot", "unpivot_plate_grid"}
    cells_modified: Optional[int] = None
    sample_changes: list[dict[str, Any]] = []

    if step.op not in row_realigning_ops and rows_before == rows_after and rows_before > 0:
        total_mod = 0
        for c in shared_cols:
            s_b = df_before[c]
            s_a = df_after[c]
            na_b = s_b.isna().to_numpy(dtype=bool)
            na_a = s_a.isna().to_numpy(dtype=bool)
            both_na = na_b & na_a
            same_na = na_b == na_a
            if pd.api.types.is_numeric_dtype(s_b.dtype) and pd.api.types.is_numeric_dtype(s_a.dtype):
                arr_b = s_b.to_numpy(dtype=np.float64, na_value=np.nan)
                arr_a = s_a.to_numpy(dtype=np.float64, na_value=np.nan)
                with np.errstate(invalid="ignore"):
                    eq = (arr_b == arr_a) | (np.isnan(arr_b) & np.isnan(arr_a))
                diff_mask = ~eq
            else:
                vb = s_b.astype("str").to_numpy(dtype=object)
                va = s_a.astype("str").to_numpy(dtype=object)
                diff_mask = (~both_na) & ((~same_na) | (vb != va))
            diff_pos = np.flatnonzero(diff_mask)
            total_mod += int(len(diff_pos))
            if max_sample_rows > 0 and len(sample_changes) < max_sample_rows:
                for pos in diff_pos[: max_sample_rows - len(sample_changes)].tolist():
                    if len(sample_changes) >= max_sample_rows:
                        break
                    sample_changes.append(
                        {
                            "kind": "modified_cell",
                            "row_index": int(pos),
                            "column": c,
                            "before": serialize_scalar(s_b.iloc[pos]),
                            "after": serialize_scalar(s_a.iloc[pos]),
                        }
                    )
        cells_modified = total_mod
    elif step.op in ("missing", "deduplicate") and rows_after < rows_before and max_sample_rows > 0:
        if step.op == "missing":
            raw_cols = step.params.get("columns") or (
                [step.params["column"]] if step.params.get("column") is not None else None
            )
            subset = [str(c) for c in raw_cols] if isinstance(raw_cols, list) and raw_cols else None
            how = str(step.params.get("how", "any"))
            sub_df = df_before[subset] if subset else df_before
            dropped_mask = sub_df.isna().all(axis=1) if how == "all" else sub_df.isna().any(axis=1)
        else:
            raw_sub = step.params.get("subset")
            subset = [str(c) for c in raw_sub] if isinstance(raw_sub, list) and raw_sub else None
            keep = str(step.params.get("keep", "first"))
            dropped_mask = df_before.duplicated(subset=subset, keep=keep)  # type: ignore[arg-type]

        dropped_pos = np.flatnonzero(dropped_mask.to_numpy(dtype=bool))[:max_sample_rows]
        preview_cols = cols_before_list[:12]
        for pos in dropped_pos.tolist():
            row_obj = {
                col_n: serialize_scalar(df_before[col_n].iloc[pos])
                for col_n in preview_cols
            }
            sample_changes.append(
                {
                    "kind": "dropped_row",
                    "row_index": int(pos),
                    "values": row_obj,
                }
            )

    group_imbalance_warnings: list[dict[str, Any]] = []
    if rows_before > 0 and rows_after < rows_before:
        for c in shared_cols:
            if types_before.get(c) != "categorical":
                continue
            vc_before = df_before[c].dropna().astype("str").value_counts()
            if len(vc_before) == 0 or len(vc_before) > 20:
                continue
            vc_after = df_after[c].dropna().astype("str").value_counts()
            for grp_val, cnt_b in vc_before.items():
                cb = int(cnt_b)
                if cb < 2:
                    continue
                ca = int(vc_after.get(grp_val, 0))
                loss_pct = round(((cb - ca) / cb) * 100.0, 2)
                if loss_pct > 50.0:
                    group_imbalance_warnings.append(
                        {
                            "column": c,
                            "group": str(grp_val),
                            "count_before": cb,
                            "count_after": ca,
                            "loss_pct": loss_pct,
                            "message": (
                                f"Group '{grp_val}' in column '{c}' lost {loss_pct:.1f}% of rows "
                                f"({cb:,} -> {ca:,})."
                            ),
                        }
                    )

    return {
        "step_index": int(step_index),
        "step_id": step.id,
        "op": step.op,
        "label": step.label or _default_step_label(step.op, step.params),
        "rows_before": rows_before,
        "rows_after": rows_after,
        "row_delta": int(row_delta),
        "retention_pct": retention_pct,
        "cols_before": len(cols_before_list),
        "cols_after": len(cols_after_list),
        "columns_added": columns_added,
        "columns_removed": columns_removed,
        "columns_type_changed": columns_type_changed,
        "cells_modified": cells_modified,
        "nan_deltas": nan_deltas,
        "group_imbalance_warnings": group_imbalance_warnings,
        "sample_changes": sample_changes,
        "warnings": list(step_warnings),
    }


def _render_token_extract_lines(
    source_col: str,
    params: Mapping[str, Any],
) -> tuple[list[str], set[str]]:
    """Emit safe repr()-quoted Python lines for delimiter or named-regex token extraction."""
    mode = str(params.get("mode", "delimiter"))
    strip_ext = bool(params.get("strip_extension", False))
    extra_imports: set[str] = set()
    lines: list[str] = [
        f"_src_vals = [None if pd.isna(_v) else str(_v) for _v in df[{source_col!r}].tolist()]",
    ]
    if strip_ext:
        lines.extend(
            [
                f"_strip_exts = {(_COMPOUND_EXTS + _SIMPLE_EXTS)!r}",
                "def _strip_ext(_s):",
                "    _lo = _s.lower()",
                "    for _e in _strip_exts:",
                "        if _lo.endswith(_e):",
                "            return _s[:-len(_e)]",
                "    return _s",
                "_src_vals = [None if _v is None else _strip_ext(_v) for _v in _src_vals]",
            ]
        )

    if mode == "delimiter":
        delim = str(params.get("delimiter", "_"))
        raw_fields = list(params.get("fields") or [])
        slot_names = [
            (f.strip() if isinstance(f, str) and f.strip() else None)
            for f in raw_fields
        ]
        field_names = [f for f in slot_names if f is not None]
        lines.extend(
            [
                f"_slot_names = {slot_names!r}",
                f"_extracted = {{_fn: [] for _fn in {field_names!r}}}",
                "for _v in _src_vals:",
                "    _parts = [] if _v is None else _v.split(" + repr(delim) + ")",
                "    for _idx, _nm in enumerate(_slot_names):",
                "        if _nm is None:",
                "            continue",
                "        _extracted[_nm].append(_parts[_idx] if (_idx < len(_parts) and _parts[_idx] != '') else None)",
                f"for _fn in {field_names!r}:",
                "    df[_fn] = pd.Series(_extracted[_fn], index=df.index, dtype='str')",
            ]
        )
        return lines, extra_imports

    extra_imports.add("re")
    raw_pattern = params.get("pattern")
    if not isinstance(raw_pattern, str) or not raw_pattern.strip():
        raise TransformError("Regex token extraction requires a non-empty 'pattern' string.")
    if len(raw_pattern) > MAX_TOKEN_REGEX_LENGTH:
        raise TransformError(
            f"Regex pattern exceeds maximum length of {MAX_TOKEN_REGEX_LENGTH} characters."
        )
    try:
        compiled = re.compile(raw_pattern)
    except re.error as exc:
        raise TransformError(f"Invalid regular expression {raw_pattern!r}: {exc}") from exc
    if not compiled.groupindex:
        raise TransformError(
            "Regex pattern must include at least one named capture group, e.g. '(?P<plate>[^_]+)'."
        )
    pattern = raw_pattern
    field_names = [name for name, _ in sorted(compiled.groupindex.items(), key=lambda kv: kv[1])]
    lines.extend(
        [
            f"_pat = re.compile({pattern!r})",
            f"_extracted = {{_fn: [] for _fn in {field_names!r}}}",
            "for _v in _src_vals:",
            "    _m = None if _v is None else _pat.search(_v)",
            "    _gd = _m.groupdict() if _m is not None else {}",
            f"    for _fn in {field_names!r}:",
            "        _val = _gd.get(_fn)",
            "        _extracted[_fn].append(_val if (_val is not None and _val != '') else None)",
            f"for _fn in {field_names!r}:",
            "    df[_fn] = pd.Series(_extracted[_fn], index=df.index, dtype='str')",
        ]
    )
    return lines, extra_imports


def render_v3_transform_step_code(
    step_num: int,
    step: TransformStep,
    cur_df: pd.DataFrame,
    cur_col_types: Mapping[str, ColumnType],
    need_str_helper: list[bool],
) -> tuple[list[str], set[str]]:
    """Emit exact-parity, strictly repr()-quoted Pandas/NumPy code for v3 transform ops."""
    _ = cur_col_types
    op = step.op
    params = step.params
    extra_imports: set[str] = set()
    label = step.label or _default_step_label(op, params)
    lines: list[str] = [f"# Step {step_num}: {op!r} ({label!r})"]

    if op == "biotech_preset" and str(params.get("preset", "")) == "arcsinh":
        col = str(params.get("column", ""))
        raw_new = params.get("new_column")
        new_col = raw_new.strip() if isinstance(raw_new, str) and raw_new.strip() else f"{col}_arcsinh"
        if "cofactor" in params:
            raw_cof = params["cofactor"]
            if (
                isinstance(raw_cof, bool)
                or not isinstance(raw_cof, (int, float, np.integer, np.floating))
                or not math.isfinite(float(raw_cof))
                or float(raw_cof) <= 0.0
            ):
                raise TransformError(
                    f"Arcsinh preset requires a finite positive 'cofactor' (> 0), got {raw_cof!r}."
                )
            cofactor = float(raw_cof)
        else:
            cofactor = 5.0
        lines.extend(
            [
                f"_arr = df[{col!r}].to_numpy(dtype=np.float64, na_value=np.nan)",
                "_out = np.full(len(_arr), np.nan, dtype=np.float64)",
                "_fin = np.isfinite(_arr)",
                "if bool(_fin.any()):",
                f"    _out[_fin] = np.arcsinh(_arr[_fin] / {cofactor!r})",
                f"df[{new_col!r}] = _out",
            ]
        )
        return lines, extra_imports

    if op == "unpivot":
        raw_id = params.get("id_vars")
        id_vars = [str(raw_id)] if isinstance(raw_id, str) else [str(c) for c in (raw_id or [])]
        raw_vv = params.get("value_vars")
        if raw_vv is None or (isinstance(raw_vv, list) and not raw_vv):
            id_set = set(id_vars)
            value_vars = [str(c) for c in cur_df.columns if str(c) not in id_set]
        elif isinstance(raw_vv, str):
            value_vars = [raw_vv]
        else:
            value_vars = [str(c) for c in raw_vv]
        var_name = str(params.get("var_name", "variable")).strip()
        value_name = str(params.get("value_name", "value")).strip()
        drop_na = bool(params.get("drop_na", False))
        lines.append(
            f"df = pd.melt(df, id_vars={id_vars!r}, value_vars={value_vars!r}, "
            f"var_name={var_name!r}, value_name={value_name!r})"
        )
        if drop_na:
            lines.append(f"df = df.dropna(subset=[{value_name!r}])")
        lines.append("df = df.reset_index(drop=True)")
        split_var = params.get("split_var")
        if isinstance(split_var, Mapping):
            sub_lines, sub_imps = _render_token_extract_lines(var_name, split_var)
            lines.extend(sub_lines)
            extra_imports.update(sub_imps)
        return lines, extra_imports

    if op == "unpivot_plate_grid":
        plate_format = str(params.get("plate_format", "auto")).strip().lower()
        value_name = str(params.get("value_name", "value")).strip()
        zero_pad = bool(params.get("zero_pad_well", True))
        drop_na = bool(params.get("drop_na", False))
        plate_id_col = params.get("plate_id_col")
        plate_id_col = str(plate_id_col).strip() if plate_id_col and str(plate_id_col).strip() else None
        plate_id_const = params.get("plate_id")
        plate_id_const = str(plate_id_const).strip() if plate_id_const and str(plate_id_const).strip() else None

        row_label_col = params.get("row_label_col")
        row_label_col = str(row_label_col).strip() if row_label_col and str(row_label_col).strip() else None
        if row_label_col is None:
            valid_letters_all = set(_PLATE_ROW_384)
            for col in cur_df.columns:
                cs = str(col)
                if cs == plate_id_col:
                    continue
                nn = cur_df[cs].dropna()
                if len(nn) > 0 and {str(v).strip().upper() for v in nn.tolist()}.issubset(valid_letters_all):
                    row_label_col = cs
                    break
        excluded = {c for c in (row_label_col, plate_id_col) if c is not None}
        raw_vc = params.get("value_cols")
        col_pairs: list[tuple[str, int]] = []
        if raw_vc:
            for idx, c in enumerate(raw_vc, start=1):
                cn = _parse_plate_col_number(str(c), 24)
                col_pairs.append((str(c), cn if cn is not None else idx))
        else:
            for col in cur_df.columns:
                cs = str(col)
                if cs in excluded:
                    continue
                cn = _parse_plate_col_number(cs, 24)
                if cn is not None:
                    col_pairs.append((cs, cn))

        inferred_span = 16 if (plate_format == "384" or len(col_pairs) > 12 or len(cur_df) > 8) else 8
        include_pid = plate_id_col is not None or plate_id_const is not None
        out_pid_col = plate_id_col if plate_id_col is not None else "plate_id"
        lines.extend(
            [
                f"_col_pairs = {col_pairs!r}",
                "_records = []",
                f"_alphabet = {list(_PLATE_ROW_384 if inferred_span == 16 else _PLATE_ROW_96)!r}",
                "for _ridx in range(len(df)):",
                (
                    f"    _rl = '' if pd.isna(df[{row_label_col!r}].iloc[_ridx]) else str(df[{row_label_col!r}].iloc[_ridx]).strip().upper()"
                    if row_label_col is not None
                    else f"    _rl = _alphabet[_ridx % {inferred_span}]"
                ),
                "    if not _rl:",
                "        continue",
                "    for _cname, _cnum in _col_pairs:",
                "        _v = df[_cname].iloc[_ridx]",
                f"        if {drop_na!r} and pd.isna(_v):",
                "            continue",
                (
                    "        _well = f'{_rl}{_cnum:02d}'"
                    if zero_pad
                    else "        _well = f'{_rl}{_cnum}'"
                ),
                (
                    f"        _pid = (None if pd.isna(df[{plate_id_col!r}].iloc[_ridx]) else str(df[{plate_id_col!r}].iloc[_ridx]))"
                    if plate_id_col is not None
                    else f"        _pid = {plate_id_const!r}"
                ),
                (
                    f"        _rec = {{{out_pid_col!r}: _pid, 'well': _well, 'row_letter': _rl, 'col_num': _cnum, {value_name!r}: _v}}"
                    if include_pid
                    else f"        _rec = {{'well': _well, 'row_letter': _rl, 'col_num': _cnum, {value_name!r}: _v}}"
                ),
                "        _records.append(_rec)",
                "df = pd.DataFrame(_records).reset_index(drop=True)",
            ]
        )
        return lines, extra_imports

    if op == "extract_tokens":
        col = str(params.get("column", ""))
        tok_lines, tok_imps = _render_token_extract_lines(col, params)
        lines.extend(tok_lines)
        extra_imports.update(tok_imps)
        return lines, extra_imports

    if op == "tag_selection":
        new_col = str(params.get("new_column", "")).strip()
        match_mode = str(params.get("match_mode", "row_indices"))
        sel_lbl = str(params.get("selected_label", "Selected")).strip()
        raw_unsel = params.get("unselected_label", "Other")
        unsel_lbl = raw_unsel.strip() if isinstance(raw_unsel, str) and raw_unsel.strip() else None
        merge_existing = bool(params.get("merge_into_existing", False))
        if match_mode == "row_indices":
            raw_idx = params.get("selected_indices") or []
            if not isinstance(raw_idx, list):
                raise TransformError("Parameter 'selected_indices' must be a list of integers.")
            sel_indices: list[int] = []
            for item in raw_idx:
                if isinstance(item, bool) or not isinstance(item, (int, np.integer)) or int(item) < 0:
                    raise TransformError(f"Invalid row index {item!r} in 'selected_indices'.")
                sel_indices.append(int(item))
            lines.append(f"_sel_mask = df.index.isin({sel_indices!r})")
        else:
            id_col = str(params.get("id_column", ""))
            sel_vals = [str(v) for v in (params.get("selected_values") or [])]
            need_str_helper[0] = True
            lines.extend(
                [
                    f"_id_s = _numeric_to_clean_str(df[{id_col!r}]) if pd.api.types.is_numeric_dtype(df[{id_col!r}].dtype) else df[{id_col!r}].astype('str')",
                    f"_sel_mask = (df[{id_col!r}].notna() & _id_s.isin({sel_vals!r})).to_numpy(dtype=bool)",
                ]
            )
        if merge_existing and new_col in cur_df.columns:
            lines.extend(
                [
                    f"_base = df[{new_col!r}].astype('str').where(df[{new_col!r}].notna(), {unsel_lbl!r})",
                    f"df[{new_col!r}] = pd.Series(np.where(_sel_mask, {sel_lbl!r}, _base), index=df.index, dtype='str')",
                ]
            )
        else:
            lines.append(
                f"df[{new_col!r}] = pd.Series(np.where(_sel_mask, {sel_lbl!r}, {unsel_lbl!r}), index=df.index, dtype='str')"
            )
        return lines, extra_imports

    raise TransformError(f"Unsupported v3 transform op {op!r} for code generation.")
