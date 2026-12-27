import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import (
    CV_FOLDS,
    LABEL_TYPO_MAX_DISTANCE,
    LABEL_TYPO_MAX_SHARE,
    MISLABEL_MAX_GIVEN_PROB,
    MISLABEL_MIN_OTHER_PROB,
    MIN_MODEL_ACCURACY,
    RANDOM_STATE,
)
from tools.structure_checks import find_class_imbalance
from utils.findings import make_finding, sample_rows
from utils.text import edit_distance, normalize_text


def find_label_typos(df: pd.DataFrame, target: str) -> List[Dict[str, Any]]:
    counts = df[target].astype(str).value_counts()
    total = counts.sum()
    findings = []

    for label, count in counts.items():
        if count / total > LABEL_TYPO_MAX_SHARE:
            continue

        candidates = [
            (other, edit_distance(label.lower().strip(), other.lower().strip()))
            for other, other_count in counts.items()
            if other != label and other_count > count * 5
        ]
        candidates = [(other, distance) for other, distance in candidates if distance <= LABEL_TYPO_MAX_DISTANCE]

        if candidates:
            fix_to = min(candidates, key=lambda item: item[1])[0]
            rows = df.index[df[target].astype(str) == label]
            findings.append(make_finding(
                "label_typo", count,
                f"Label '{label}' ({count} rows) looks like a misspelling of '{fix_to}'.",
                column=target,
                rows=sample_rows(rows),
                extra={"from": label, "to": fix_to, "all_rows": [int(row) for row in rows]},
            ))

    return findings


def _feature_key(df: pd.DataFrame, target: str, text_column: Optional[str]) -> pd.Series:
    if text_column:
        return df[text_column].map(normalize_text)

    features = [column for column in df.columns if column != target]
    return pd.util.hash_pandas_object(df[features].astype(str), index=False).astype(str)


def find_conflicting_labels(df: pd.DataFrame, target: str, text_column: Optional[str]) -> List[Dict[str, Any]]:
    keys = _feature_key(df, target, text_column)
    labels_per_key = df.groupby(keys)[target].nunique()
    conflicting_keys = labels_per_key[labels_per_key > 1].index

    if len(conflicting_keys) == 0:
        return []

    mask = keys.isin(conflicting_keys)
    return [make_finding(
        "conflicting_labels", len(conflicting_keys),
        f"{len(conflicting_keys)} inputs appear with more than one label ({mask.sum()} rows).",
        column=target,
        rows=sample_rows(df.index[mask]),
        extra={"all_rows": [int(row) for row in df.index[mask]]},
    )]


def _build_models(df: pd.DataFrame, target: str, text_column: Optional[str], skip_columns: List[str]):
    if text_column:
        x = df[text_column].map(normalize_text)
        models = {
            "char_logreg": make_pipeline(
                TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True),
                LogisticRegression(C=10, max_iter=3000),
            ),
            "word_logreg": make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                LogisticRegression(C=10, max_iter=3000),
            ),
        }
        return models, x

    numeric = df.drop(columns=[target, *skip_columns], errors="ignore").select_dtypes(include="number")
    if numeric.shape[1] == 0:
        return None, None

    x = numeric.fillna(numeric.median())
    x = x.clip(lower=x.quantile(0.01), upper=x.quantile(0.99), axis=1)
    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)),
        "svm":    make_pipeline(StandardScaler(), SVC(C=10, probability=True, random_state=RANDOM_STATE)),
        "knn":    make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=10, weights="distance")),
    }
    return models, x


def out_of_fold_probabilities(df: pd.DataFrame, target: str, text_column: Optional[str], skip_columns: List[str]):
    models, x = _build_models(df, target, text_column, skip_columns)
    if models is None:
        return None, None

    y = df[target].astype(str)
    min_class = int(y.value_counts().min())
    if min_class < 2:
        return None, None

    cv = StratifiedKFold(n_splits=max(2, min(CV_FOLDS, min_class)), shuffle=True, random_state=RANDOM_STATE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        probabilities = {
            name: cross_val_predict(model, x, y, cv=cv, method="predict_proba")
            for name, model in models.items()
        }

    classes = np.array(sorted(y.unique()))
    return probabilities, classes


def _disagrees(probabilities: np.ndarray, given_index: np.ndarray) -> np.ndarray:
    rows = np.arange(len(given_index))
    given_prob = probabilities[rows, given_index]
    other = probabilities.copy()
    other[rows, given_index] = -1
    return (given_prob <= MISLABEL_MAX_GIVEN_PROB) & (other.max(axis=1) >= MISLABEL_MIN_OTHER_PROB)


def find_suspected_mislabels(df: pd.DataFrame, target: str, text_column: Optional[str],
                             skip_columns: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    clean = df.dropna(subset=[target])
    probabilities, classes = out_of_fold_probabilities(clean, target, text_column, skip_columns or [])
    if probabilities is None:
        return []

    given = clean[target].astype(str).to_numpy()
    given_index = np.searchsorted(classes, given)
    average = np.mean(list(probabilities.values()), axis=0)

    model_accuracy = float((average.argmax(axis=1) == given_index).mean())
    if model_accuracy < MIN_MODEL_ACCURACY:
        return [{
            "issue":    "mislabel_check_skipped",
            "severity": "none",
            "column":   target,
            "count":    0,
            "rows":     [],
            "detail":   f"Cross-validated accuracy is {model_accuracy:.0%}, below {MIN_MODEL_ACCURACY:.0%}: "
                        "the models are too weak to judge individual labels.",
            "extra":    {"model_accuracy": round(model_accuracy, 4)},
        }]

    mask = np.all([_disagrees(p, given_index) for p in probabilities.values()], axis=0)
    if not mask.any():
        return []

    rows = clean.index[mask]
    suggestions = {
        int(row): {
            "given":      given[i],
            "suggested":  str(classes[average[i].argmax()]),
            "confidence": round(float(average[i].max()), 3),
        }
        for i, row in zip(np.where(mask)[0], rows)
    }

    return [make_finding(
        "suspected_mislabel", mask.sum(),
        f"{mask.sum()} rows have a label that all {len(probabilities)} cross-validated models reject "
        f"(ensemble accuracy {model_accuracy:.0%}).",
        column=target,
        rows=sample_rows(rows),
        extra={"all_rows": [int(row) for row in rows], "suggestions": suggestions,
               "model_accuracy": round(model_accuracy, 4), "models": list(probabilities)},
    )]


def run_label_checks(df: pd.DataFrame, target: Optional[str], text_column: Optional[str],
                     skip_columns: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    if not target or target not in df:
        return []

    df = df.drop_duplicates(keep="first")
    typos = find_label_typos(df, target)
    mapping = {finding["extra"]["from"]: finding["extra"]["to"] for finding in typos}
    fixed = df.assign(**{target: df[target].astype(str).replace(mapping)}) if mapping else df

    return (
        typos
        + find_class_imbalance(fixed, target)
        + find_conflicting_labels(fixed, target, text_column)
        + find_suspected_mislabels(fixed, target, text_column, skip_columns)
    )
