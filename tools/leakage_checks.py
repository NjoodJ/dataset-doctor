from typing import Any, Dict, List, Optional

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_STATE, TARGET_LEAK_MIN_SCORE
from utils.findings import make_finding, sample_rows
from utils.text import normalize_text


def find_train_test_overlap(train: pd.DataFrame, test: pd.DataFrame, target: Optional[str],
                            text_column: Optional[str]) -> List[Dict[str, Any]]:
    if text_column:
        train_keys = set(train[text_column].map(normalize_text))
        test_keys = test[text_column].map(normalize_text)
    else:
        features = [column for column in train.columns if column != target and column in test.columns]
        train_keys = set(pd.util.hash_pandas_object(train[features].astype(str), index=False))
        test_keys = pd.util.hash_pandas_object(test[features].astype(str), index=False)

    mask = test_keys.isin(train_keys).to_numpy()
    if not mask.any():
        return []

    return [make_finding(
        "train_test_overlap", mask.sum(),
        f"{mask.sum()} test rows ({mask.mean():.1%}) also appear in the training data.",
        column=text_column,
        rows=sample_rows(test.index[mask]),
        extra={"all_rows": [int(row) for row in test.index[mask]], "split": "test"},
    )]


def find_target_leaks(df: pd.DataFrame, target: Optional[str], skip_columns: List[str]) -> List[Dict[str, Any]]:
    if not target or target not in df:
        return []

    y = df[target].astype(str)
    if y.value_counts().min() < 3:
        return []

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    majority = y.value_counts(normalize=True).iloc[0]
    findings = []

    for column in df.columns:
        if column == target or column in skip_columns:
            continue

        series = df[column]
        if pd.api.types.is_numeric_dtype(series):
            x = series.fillna(series.median()).to_frame()
        elif series.nunique() <= 50:
            x = series.astype(str).astype("category").cat.codes.to_frame()
        else:
            continue

        tree = DecisionTreeClassifier(max_leaf_nodes=max(4, 2 * y.nunique()), random_state=RANDOM_STATE)
        score = cross_val_score(tree, x, y, cv=cv).mean()
        if score >= TARGET_LEAK_MIN_SCORE and score > majority + 0.05:
            findings.append(make_finding(
                "target_leak", len(df),
                f"This single column predicts '{target}' with {score:.1%} accuracy: it may encode the label.",
                column=column,
                extra={"single_feature_accuracy": round(float(score), 4)},
            ))

    return findings
