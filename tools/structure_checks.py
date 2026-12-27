from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import HIGH_MISSING_RATIO, ID_LIKE_MIN_UNIQUE_RATIO, IMBALANCE_RATIO, OUTLIER_IQR_FENCE, OUTLIER_MAD_THRESHOLD
from utils.findings import make_finding, sample_rows
from utils.text import normalize_text


def find_exact_duplicates(df: pd.DataFrame, text_column: Optional[str] = None) -> List[Dict[str, Any]]:
    if text_column:
        keyed = df.assign(**{text_column: df[text_column].map(normalize_text)})
        duplicated = keyed.duplicated(keep="first")
        how = "after lowercasing and removing punctuation"
    else:
        duplicated = df.duplicated(keep="first")
        how = "exactly"

    if not duplicated.any():
        return []

    return [make_finding(
        "exact_duplicate",
        duplicated.sum(),
        f"{duplicated.sum()} rows repeat an earlier row {how}.",
        rows=sample_rows(df.index[duplicated]),
        extra={"all_rows": [int(row) for row in df.index[duplicated]]},
    )]


def find_missing_and_constant(df: pd.DataFrame) -> List[Dict[str, Any]]:
    findings = []

    for column in df.columns:
        ratio = float(df[column].isna().mean())
        if ratio >= HIGH_MISSING_RATIO:
            findings.append(make_finding(
                "high_missing", df[column].isna().sum(),
                f"{ratio:.0%} of values are missing.", column=column,
            ))

        if df[column].nunique(dropna=True) <= 1:
            findings.append(make_finding(
                "constant_column", len(df),
                "The column has a single value and carries no information.", column=column,
            ))

    return findings


def find_id_like_columns(df: pd.DataFrame, target: Optional[str], text_column: Optional[str]) -> List[Dict[str, Any]]:
    findings = []

    for column in df.columns:
        if column in {target, text_column}:
            continue

        series = df[column].dropna()
        if len(series) < 20:
            continue

        unique_ratio = series.nunique() / len(series)
        is_integer_like = pd.api.types.is_integer_dtype(series) or series.astype(str).str.fullmatch(r"\d+").all()
        is_monotonic = is_integer_like and (series.is_monotonic_increasing or series.is_monotonic_decreasing)

        if unique_ratio >= ID_LIKE_MIN_UNIQUE_RATIO and (is_monotonic or not pd.api.types.is_float_dtype(series)):
            findings.append(make_finding(
                "id_like_column", series.nunique(),
                f"{unique_ratio:.0%} of values are unique: this looks like an identifier, not a feature.",
                column=column,
            ))

    return findings


def find_numeric_outliers(df: pd.DataFrame, target: Optional[str]) -> List[Dict[str, Any]]:
    per_column: Dict[str, int] = {}
    flagged_rows = set()

    for column in df.select_dtypes(include="number").columns:
        if column == target:
            continue

        values = df[column].astype(float)
        q10, q50, q90 = values.quantile([0.1, 0.5, 0.9])
        quantile_skew = (q90 + q10 - 2 * q50) / (q90 - q10) if q90 > q10 else 0.0
        if values.min() >= 0 and quantile_skew > 0.3:
            values = np.log1p(values)

        median = values.median()
        mad = (values - median).abs().median()
        if not mad or np.isnan(mad):
            continue

        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        robust_z = 0.6745 * (values - median).abs() / mad
        outside_fence = (values < q1 - OUTLIER_IQR_FENCE * iqr) | (values > q3 + OUTLIER_IQR_FENCE * iqr)
        mask = (robust_z > OUTLIER_MAD_THRESHOLD) & outside_fence

        if mask.any():
            per_column[column] = int(mask.sum())
            flagged_rows.update(int(row) for row in df.index[mask])

    if not flagged_rows:
        return []

    top = ", ".join(f"{column} ({count})" for column, count in sorted(per_column.items(), key=lambda kv: -kv[1])[:5])
    return [make_finding(
        "numeric_outlier", len(flagged_rows),
        f"{len(flagged_rows)} rows hold extreme values in {len(per_column)} columns: {top}.",
        rows=sample_rows(sorted(flagged_rows)),
        extra={"all_rows": sorted(flagged_rows), "per_column": per_column},
    )]


def find_class_imbalance(df: pd.DataFrame, target: Optional[str]) -> List[Dict[str, Any]]:
    if not target or target not in df:
        return []

    counts = df[target].value_counts()
    if len(counts) < 2:
        return []

    ratio = counts.iloc[0] / counts.iloc[-1]
    if ratio < IMBALANCE_RATIO:
        return []

    return [make_finding(
        "class_imbalance", counts.iloc[-1],
        f"The largest class has {ratio:.1f}x more rows than the smallest ('{counts.index[-1]}').",
        column=target,
        extra={"counts": {str(key): int(value) for key, value in counts.items()}},
    )]


def run_structure_checks(df: pd.DataFrame, target: Optional[str], text_column: Optional[str]) -> List[Dict[str, Any]]:
    return (
        find_exact_duplicates(df, text_column)
        + find_missing_and_constant(df)
        + find_id_like_columns(df, target, text_column)
        + find_numeric_outliers(df, target)
    )
