"""
Row filters for screener result DataFrames (used before the Excel export).

A rule is a tuple: (column, op, value)

  column : column name. Matched ignoring surrounding spaces, so "G1" finds "G1 ".
  op     : ">", ">=", "<", "<=", "==", "!="          numeric compare (text for == / !=)
           "between"      value = (low, high), inclusive
           "in", "not in" value = list of allowed / blocked values
           "contains", "not contains"   case-insensitive text match
  value  : number, text, list or (low, high)

Rows with a missing (NaN / blank) value in a rule's column fail that rule,
except for "!=", "not in" and "not contains", where a missing value passes.
A rule whose column is not in the DataFrame is skipped with a warning.
"""

import pandas as pd

_MISSING = {"", "nan", "none", "null", "n/a", "na"}


def _find_column(df, name):
    want = str(name).strip()
    for col in df.columns:
        if str(col).strip() == want:
            return col
    return None


def _as_text(series):
    return series.astype(str).str.strip()


def _is_missing(series):
    return series.isna() | _as_text(series).str.lower().isin(_MISSING)


def _rule_mask(series, op, value):
    op = op.strip().lower()
    num = pd.to_numeric(series, errors="coerce")
    missing = _is_missing(series)

    if op in (">", ">=", "<", "<="):
        v = float(value)
        return {">": num > v, ">=": num >= v, "<": num < v, "<=": num <= v}[op].fillna(False)

    if op == "between":
        lo, hi = value
        return num.between(float(lo), float(hi)).fillna(False)

    if op in ("==", "!="):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            eq = (num == float(value)).fillna(False)
        else:
            eq = _as_text(series).str.lower() == str(value).strip().lower()
        return (eq & ~missing) if op == "==" else (~eq | missing)

    if op in ("in", "not in"):
        wanted = {str(v).strip().lower() for v in value}
        hit = _as_text(series).str.lower().isin(wanted)
        # also match numerically, so [1, 2] matches 1.0 / "2"
        nums = [float(v) for v in value if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if nums:
            hit = hit | num.isin(nums).fillna(False)
        return (hit & ~missing) if op == "in" else (~hit | missing)

    if op in ("contains", "not contains"):
        hit = _as_text(series).str.lower().str.contains(str(value).strip().lower(), regex=False)
        return (hit & ~missing) if op == "contains" else (~hit | missing)

    raise ValueError(f"Unknown filter op '{op}'")


def apply_filters(df, rules, sort_by=None, sort_desc=True, max_rows=0, label=""):
    """Return (filtered_df, report_lines). The input df is not modified."""
    report = []
    out = df
    tag = f"[filters{(' ' + label) if label else ''}]"
    report.append(f"{tag} start: {len(df)} rows")

    for rule in rules or []:
        col_name, op, value = rule
        col = _find_column(out, col_name)
        if col is None:
            report.append(f"{tag}   SKIP  {col_name!r}: column not found")
            continue
        before = len(out)
        try:
            out = out[_rule_mask(out[col], op, value)]
        except (TypeError, ValueError) as e:
            report.append(f"{tag}   SKIP  {col_name} {op} {value!r}: {e}")
            continue
        report.append(f"{tag}   {col_name} {op} {value!r}: {before} -> {len(out)}")

    if sort_by:
        col = _find_column(out, sort_by)
        if col is None:
            report.append(f"{tag}   sort column {sort_by!r} not found - not sorted")
        else:
            key = pd.to_numeric(out[col], errors="coerce")
            if not key.notna().any():
                key = _as_text(out[col]).str.lower()
            order = key.reset_index(drop=True).sort_values(
                ascending=not sort_desc, na_position="last", kind="stable"
            ).index
            out = out.iloc[order]

    if max_rows and max_rows > 0 and len(out) > max_rows:
        report.append(f"{tag}   keep top {max_rows}: {len(out)} -> {max_rows}")
        out = out.head(max_rows)

    report.append(f"{tag} result: {len(out)} rows")
    return out, report
