import numpy as np
import pandas as pd

from tools.label_checks import find_conflicting_labels, find_label_typos, run_label_checks
from tools.leakage_checks import find_target_leaks, find_train_test_overlap
from tools.structure_checks import find_exact_duplicates, find_id_like_columns, find_numeric_outliers
from utils.text import edit_distance


def make_frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    label = np.where(x1 + x2 > 0, "positive", "negative")
    return pd.DataFrame({"x1": x1, "x2": x2, "label": label})


def test_edit_distance():
    assert edit_distance("positve", "positive") == 1
    assert edit_distance("abc", "abc") == 0


def test_exact_duplicates_found():
    df = make_frame()
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)
    [finding] = find_exact_duplicates(df)
    assert finding["count"] == 5


def test_text_duplicates_ignore_case_and_punctuation():
    df = pd.DataFrame({"text": ["Great film!", "great film", "Bad film"], "label": ["p", "p", "n"]})
    [finding] = find_exact_duplicates(df, text_column="text")
    assert finding["rows"] == [1]


def test_label_typo_detected():
    df = make_frame()
    df.loc[:4, "label"] = "positve"
    [finding] = find_label_typos(df, "label")
    assert finding["extra"]["to"] == "positive"
    assert finding["count"] == 5


def test_conflicting_labels():
    df = pd.DataFrame({"text": ["same review", "same review", "other"], "label": ["p", "n", "p"]})
    [finding] = find_conflicting_labels(df, "label", "text")
    assert finding["count"] == 1


def test_numeric_outlier_detected():
    df = make_frame()
    df.loc[10, "x1"] = 500.0
    [finding] = find_numeric_outliers(df, "label")
    assert 10 in finding["extra"]["all_rows"]


def test_id_column_flagged():
    df = make_frame()
    df["customer_id"] = np.arange(len(df))
    findings = find_id_like_columns(df, "label", None)
    assert [f["column"] for f in findings] == ["customer_id"]


def test_target_leak_detected():
    df = make_frame()
    df["leak"] = (df["label"] == "positive").astype(int) * 3.0
    findings = find_target_leaks(df, "label", [])
    assert "leak" in [f["column"] for f in findings]
    assert "x1" not in [f["column"] for f in findings]


def test_train_test_overlap():
    df = make_frame()
    train, test = df.iloc[:200].reset_index(drop=True), df.iloc[200:].reset_index(drop=True)
    test = pd.concat([test, train.iloc[:7]], ignore_index=True)
    [finding] = find_train_test_overlap(train, test, "label", None)
    assert finding["count"] == 7


def test_flipped_labels_are_suspected():
    df = make_frame(n=400)
    flipped = [3, 50, 120, 200, 310]
    for row in flipped:
        df.loc[row, "label"] = "negative" if df.loc[row, "label"] == "positive" else "positive"
    findings = run_label_checks(df, "label", None)
    suspected = next(f for f in findings if f["issue"] == "suspected_mislabel")
    assert len(set(flipped) & set(suspected["extra"]["all_rows"])) >= 3
