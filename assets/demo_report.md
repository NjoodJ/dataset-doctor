# Dataset Doctor Report — `breast_cancer_dirty`

_Generated 2026-12-27 17:45_

**Verdict:** ⛔ Fix critical and high issues before training

| Rows | Columns | Missing cells | Target |
|------|---------|---------------|--------|
| 586 | 32 | 0 | `target` |

## Findings

| | Issue | Column | Rows | Detail |
|---|-------|--------|------|--------|
| 🟥 | `target_leak` | leaky_feature | 586 | This single column predicts 'target' with 100.0% accuracy: it may encode the label. |
| 🟧 | `label_typo` | target | 11 | Label 'benig' (11 rows) looks like a misspelling of 'benign'. |
| 🟨 | `exact_duplicate` | – | 17 | 17 rows repeat an earlier row exactly. |
| 🟨 | `suspected_mislabel` | target | 13 | 13 rows have a label that all 3 cross-validated models reject (ensemble accuracy 95%). |
| ⬜ | `numeric_outlier` | – | 17 | 17 rows hold extreme values in 14 columns: fractal dimension error (5), concavity error (3), concave points error (2), mean radius (1), mean compactness (1). |

![findings](demo_findings.png)

## Applied automatically

| Issue | Action | Rows |
|-------|--------|------|
| `label_typo` | 'benig' → 'benign' | 11 |
| `exact_duplicate` | dropped repeated rows | 17 |

Cleaned file: `breast_cancer_dirty_cleaned.csv`

## Fix plan

3 open issues. Fix critical ones before any training run.

1. **target_leak** — Drop the column or rebuild it from information available at prediction time. _This single column predicts 'target' with 100.0% accuracy: it may encode the label._
2. **suspected_mislabel** — Review the flagged rows with the suggested label shown next to the given one. _13 rows have a label that all 3 cross-validated models reject (ensemble accuracy 95%)._
3. **numeric_outlier** — Check the source system for entry errors; cap or remove confirmed errors. _17 rows hold extreme values in 14 columns: fractal dimension error (5), concavity error (3), concave points error (2), mean radius (1), mean compactness (1)._

## Rows to review

| Row | Given | Suggested | Confidence |
|-----|-------|-----------|------------|
| 2 | benign | malignant | 96% |
| 74 | malignant | benign | 99% |
| 160 | malignant | benign | 97% |
| 168 | benign | malignant | 95% |
| 297 | malignant | benign | 98% |
| 322 | malignant | benign | 96% |
| 346 | malignant | benign | 98% |
| 432 | benign | malignant | 94% |
| 492 | benign | malignant | 96% |
| 498 | benign | malignant | 92% |
| 515 | malignant | benign | 98% |
| 522 | malignant | benign | 99% |
| 567 | benign | malignant | 99% |
