import argparse
import json
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import train_test_split

from config import BASE_DIR
from tools.label_checks import run_label_checks
from tools.leakage_checks import find_target_leaks, find_train_test_overlap
from tools.structure_checks import run_structure_checks


ASSETS_DIR = BASE_DIR / "assets"

DUPLICATE_RATE = 0.03
TYPO_RATE = 0.02
FLIP_RATE = 0.03
OUTLIER_RATE = 0.01
OVERLAP_RATE = 0.05


def load_clean_datasets() -> Dict[str, pd.DataFrame]:
    datasets = {}
    for name, loader in [("breast_cancer", load_breast_cancer), ("wine", load_wine), ("digits", load_digits)]:
        bunch = loader(as_frame=True)
        frame = bunch.frame.copy()
        names = [str(label) for label in bunch.target_names]
        frame["target"] = frame["target"].map(lambda value: names[int(value)])
        datasets[name] = frame.drop_duplicates().reset_index(drop=True)
    return datasets


def make_typo(label: str) -> str:
    return label[:-1] if len(label) > 3 else label + "x"


def inject(df: pd.DataFrame, rng: np.random.Generator) -> Tuple[pd.DataFrame, Dict[str, Set]]:
    df = df.copy()
    truth: Dict[str, Set] = defaultdict(set)
    n = len(df)
    labels = sorted(df["target"].unique())
    numeric = [column for column in df.columns if column != "target"]

    flip_rows = rng.choice(n, size=max(1, int(n * FLIP_RATE)), replace=False)
    for row in flip_rows:
        current = df.at[row, "target"]
        df.at[row, "target"] = rng.choice([label for label in labels if label != current])
        truth["suspected_mislabel"].add(int(row))

    available = np.setdiff1d(np.arange(n), flip_rows)
    typo_label = df["target"].value_counts().index[0]
    candidates = [row for row in available if df.at[row, "target"] == typo_label]
    typo_rows = rng.choice(candidates, size=max(1, int(n * TYPO_RATE)), replace=False)
    for row in typo_rows:
        df.at[row, "target"] = make_typo(typo_label)
        truth["label_typo"].add(int(row))

    spread_columns = [column for column in numeric if (df[column] - df[column].median()).abs().median() > 0]
    outlier_rows = rng.choice(available, size=max(1, int(n * OUTLIER_RATE)), replace=False)
    for row in outlier_rows:
        column = rng.choice(spread_columns)
        spread = df[column].std() or 1.0
        df.at[row, column] = df[column].median() + spread * rng.choice([-1, 1]) * 40
        truth["numeric_outlier"].add(int(row))

    codes = {label: index for index, label in enumerate(labels)}
    df["leaky_feature"] = df["target"].map(lambda label: codes.get(label, -1)) * 10 + rng.normal(0, 0.5, len(df))
    truth["target_leak"] = {"leaky_feature"}

    duplicate_sources = rng.choice(n, size=max(1, int(n * DUPLICATE_RATE)), replace=False)
    copies = df.iloc[duplicate_sources]
    start = len(df)
    df = pd.concat([df, copies], ignore_index=True)
    truth["exact_duplicate"] = set(range(start, len(df)))

    for offset, source in enumerate(duplicate_sources):
        for issue in ["numeric_outlier"]:
            if int(source) in truth[issue]:
                truth[issue].add(start + offset)

    return df, truth


def inject_overlap(df: pd.DataFrame, rng: np.random.Generator) -> Tuple[pd.DataFrame, pd.DataFrame, Set[int]]:
    train, test = train_test_split(df, test_size=0.2, random_state=int(rng.integers(1_000_000)))
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    leaked = train.sample(n=max(1, int(len(test) * OVERLAP_RATE)), random_state=int(rng.integers(1_000_000)))
    start = len(test)
    test = pd.concat([test, leaked], ignore_index=True)
    return train, test, set(range(start, len(test)))


def detected_rows(findings: List[Dict[str, Any]], issue: str) -> Set:
    rows = set()
    for finding in findings:
        if finding["issue"] != issue:
            continue
        if issue == "target_leak":
            rows.add(finding["column"])
        else:
            rows.update(finding["extra"].get("all_rows", finding["rows"]))
    return rows


def score(truth: Set, predicted: Set, pre_existing: Set) -> Dict[str, int]:
    false_positives = predicted - truth
    return {
        "tp":           len(truth & predicted),
        "fp":           len(false_positives),
        "fp_adjusted":  len(false_positives - pre_existing),
        "fn":           len(truth - predicted),
    }


def run_benchmark(seeds: int) -> Dict[str, Any]:
    empty = lambda: {"tp": 0, "fp": 0, "fp_adjusted": 0, "fn": 0}
    totals: Dict[str, Dict[str, int]] = defaultdict(empty)
    per_dataset: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(lambda: defaultdict(empty))

    for name, clean in load_clean_datasets().items():
        baseline = run_structure_checks(clean, "target", None) + run_label_checks(clean, "target", None)
        pre_existing = {issue: detected_rows(baseline, issue) for issue in
                        ["suspected_mislabel", "label_typo", "numeric_outlier", "exact_duplicate"]}

        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            dirty, truth = inject(clean, rng)

            leaks = find_target_leaks(dirty, "target", [])
            skip = [finding["column"] for finding in leaks]
            findings = (
                run_structure_checks(dirty, "target", None)
                + leaks
                + run_label_checks(dirty, "target", None, skip_columns=skip)
            )

            train, test, overlap_truth = inject_overlap(clean, rng)
            findings += find_train_test_overlap(train, test, "target", None)
            truth["train_test_overlap"] = overlap_truth

            for issue, true_rows in truth.items():
                result = score(true_rows, detected_rows(findings, issue), pre_existing.get(issue, set()))
                for key, value in result.items():
                    totals[issue][key] += value
                    per_dataset[name][issue][key] += value

            print(f"{name:<14} seed {seed:<3} findings {len(findings)}")

    def summarize(counts):
        tp, fp, fn, fp_adj = counts["tp"], counts["fp"], counts["fn"], counts["fp_adjusted"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        precision_adj = tp / (tp + fp_adj) if tp + fp_adj else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "precision":          round(precision, 3),
            "precision_adjusted": round(precision_adj, 3),
            "recall":             round(recall, 3),
            "f1":                 round(f1, 3),
            **counts,
        }

    return {
        "seeds":       seeds,
        "datasets":    list(per_dataset),
        "overall":     {issue: summarize(counts) for issue, counts in totals.items()},
        "per_dataset": {name: {issue: summarize(c) for issue, c in issues.items()} for name, issues in per_dataset.items()},
    }


def save_chart(results: Dict[str, Any], path):
    issues = list(results["overall"])
    precision = [results["overall"][issue]["precision"] for issue in issues]
    recall = [results["overall"][issue]["recall"] for issue in issues]

    x = np.arange(len(issues))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - 0.2, precision, 0.4, label="Precision", color="#6a3fb5")
    ax.bar(x + 0.2, recall, 0.4, label="Recall", color="#b9a3e3")
    ax.axhline(0.85, color="#888888", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([issue.replace("_", "\n") for issue in issues], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Detection on injected errors — {len(results['datasets'])} datasets × {results['seeds']} seeds")
    ax.legend(loc="lower left")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()

    print("=" * 60)
    print("  dataset-doctor — Detector Benchmark")
    print("=" * 60)

    results = run_benchmark(args.seeds)

    print("=" * 60)
    print(f"{'issue':<22}{'precision':>10}{'adj. prec':>10}{'recall':>9}{'f1':>7}")
    for issue, scores in results["overall"].items():
        print(f"{issue:<22}{scores['precision']:>10.3f}{scores['precision_adjusted']:>10.3f}"
              f"{scores['recall']:>9.3f}{scores['f1']:>7.3f}")

    ASSETS_DIR.mkdir(exist_ok=True)
    (ASSETS_DIR / "benchmark_results.json").write_text(json.dumps(results, indent=2))
    save_chart(results, ASSETS_DIR / "benchmark.png")
    print(f"Saved : {ASSETS_DIR / 'benchmark.png'}")


if __name__ == "__main__":
    main()
