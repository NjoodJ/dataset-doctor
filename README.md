<p align="center"><img src="assets/banner.png" width="100%"></p>

# dataset-doctor 🩺

**A LangGraph multi-agent system that examines a dataset before you train on it.** It finds the errors that quietly inflate or ruin a model (leaked labels, train/test overlap, label typos, mislabeled rows, duplicates, extreme values), fixes the safe ones, and writes a fix plan for the rest.

![python](https://img.shields.io/badge/python-3.10%2B-6a3fb5) ![langgraph](https://img.shields.io/badge/LangGraph-agents-4b1d8f) ![tests](https://img.shields.io/badge/tests-13%20passing-9a7fd6) ![llm](https://img.shields.io/badge/LLM-optional%20·%20vLLM%20%2F%20OpenAI-cdbfee)

---

## Why this exists

Every bug this tool looks for is one I found in my own older projects while reviewing them:

| What I found | Where | What it does to a model |
|--------------|-------|-------------------------|
| A label spelled `positve` next to `positive` | Hand-labeled IMDB reviews | Creates a third class with a handful of rows |
| 95 repeated (name, nationality) pairs | Names dataset | The same name lands in train and test, so test scores look better than they are |

Code finds the problems, and the LLM explains them. Every detector is plain Python with a measurable error rate. The LLM only turns verified findings into a readable plan, so it cannot invent an issue or change a count.

---

## Architecture

```mermaid
flowchart LR
    A[CSV / Excel] --> P[profile_agent]
    P -->|target missing| R
    P --> S[structure_agent<br/>duplicates · missing · constant<br/>ID columns · outliers]
    S --> L[leakage_agent<br/>target leak · train/test overlap]
    L --> B[label_agent<br/>typos · conflicts · imbalance<br/>3-model mislabel vote]
    B --> T{triage_agent<br/>severity}
    T -->|no issues| R[report_agent]
    T -->|issues| F[fix_agent<br/>safe fixes only]
    F --> X[planner_agent<br/>LLM fix plan]
    X --> R
    R --> O[(report.md<br/>chart · cleaned.csv)]

    style T fill:#6a3fb5,color:#fff
    style X fill:#cdbfee
    style F fill:#9a7fd6,color:#fff
```

The order of the agents matters:

- **Leakage runs before labels.** A leaked column makes any model look perfect, and a model that is perfect because of a leak cannot spot a mislabeled row. Leaked and ID-like columns are removed before the mislabel vote.
- **Typos are fixed before imbalance is measured.** Otherwise `positve` (5 rows) shows up as a 50:1 imbalance.
- **Labels are checked on unique rows.** A duplicated wrong label otherwise "confirms" itself during cross-validation.

---

## What it detects

| Issue | Severity | How | Auto-fix |
|-------|----------|-----|----------|
| `train_test_overlap` | 🟥 critical | Hash of feature values (or normalized text) shared by train and test | – |
| `target_leak` | 🟥 critical | A single column predicts the label at ≥ 98% in 3-fold CV | – |
| `label_typo` | 🟧 high | A rare label within edit distance 2 of a label at least 5x more frequent | ✅ |
| `conflicting_labels` | 🟧 high | The same input appears with different labels | – |
| `suspected_mislabel` | 🟨 medium | **Three** cross-validated models (logistic regression, SVM, kNN) all reject the given label | – |
| `exact_duplicate` | 🟨 medium | Repeated rows (text: after lowercasing and removing punctuation) | ✅ |
| `id_like_column` | 🟨 medium | ≥ 98% unique values, looks like an identifier | – |
| `high_missing` | 🟨 medium | ≥ 30% missing | – |
| `class_imbalance` | 🟨 medium | Largest class ≥ 10x the smallest | – |
| `numeric_outlier` | ⬜ low | Robust z-score > 8 **and** beyond 5 × IQR, on a log scale for skewed columns | – |
| `constant_column` | ⬜ low | One distinct value | ✅ |

If the models cannot reach 80% cross-validated accuracy, the mislabel check **refuses to run** and says so. A weak model disagrees with correct labels all the time, and calling those rows mislabeled would be noise. On the names dataset (72% accuracy) this is exactly what happens.

---

## Benchmark: does it find what it claims to find?

`benchmark.py` takes three clean public datasets (breast cancer, wine, digits; bundled with scikit-learn), **injects known errors**, runs the detectors, and scores every detection against the injected ground truth. 3 datasets × 10 random seeds:

| Injected error | Rate | Precision | Precision* | Recall | F1 |
|----------------|------|-----------|------------|--------|----|
| Exact duplicates | 3% of rows | **1.000** | 1.000 | **1.000** | 1.000 |
| Label typos | 2% of rows | **1.000** | 1.000 | **1.000** | 1.000 |
| Target leak column | 1 column | **1.000** | 1.000 | **1.000** | 1.000 |
| Train/test overlap | 5% of test | **1.000** | 1.000 | **1.000** | 1.000 |
| Numeric outliers (±40σ) | 1% of rows | 0.654 | **0.981** | **0.901** | 0.758 |
| Flipped labels | 3% of rows | **0.881** | **0.906** | 0.741 | 0.805 |

<p align="center"><img src="assets/benchmark.png" width="760"></p>

\* **Precision\*** does not count detections that the tool also makes on the original, un-injected data. Those rows were not injected, but they were already extreme or contested: the breast cancer data has real heavy-tailed measurements, and the digits data has a few ambiguous handwritten digits. The plain precision column counts them as errors anyway.

**Reading the numbers:**
- The structural checks are exact: they find everything injected and nothing else.
- Mislabel detection trades recall for precision on purpose. A flagged row goes to a human, so a short, accurate review list is worth more than catching every flip. Requiring all three models to agree raised precision from 0.48 (one model, loose thresholds) to 0.88.
- About a quarter of flipped labels are missed. Most are on the class boundary, where the models are unsure of the true label too.

Reproduce:

```bash
python benchmark.py --seeds 10
```

---

## Example report

```bash
python examples/make_dirty_demo.py
python app.py examples/breast_cancer_dirty.csv --target target
```

```
[Triage]
  {'critical': 1, 'high': 1, 'medium': 2, 'low': 1} | ready to train: False

[Safe Fixes]
  fixed label_typo: 'benig' → 'benign' (11 rows)
  fixed exact_duplicate: dropped repeated rows (17 rows)
```

| | Issue | Column | Rows | Detail |
|---|-------|--------|------|--------|
| 🟥 | `target_leak` | leaky_feature | 586 | This single column predicts 'target' with 100.0% accuracy: it may encode the label. |
| 🟧 | `label_typo` | target | 11 | Label 'benig' (11 rows) looks like a misspelling of 'benign'. |
| 🟨 | `exact_duplicate` | – | 17 | 17 rows repeat an earlier row exactly. |
| 🟨 | `suspected_mislabel` | target | 13 | 13 rows have a label that all 3 cross-validated models reject (ensemble accuracy 95%). |
| ⬜ | `numeric_outlier` | – | 17 | 17 rows hold extreme values in 14 columns. |

<p align="center"><img src="assets/demo_findings.png" width="560"></p>

Full report: [`assets/demo_report.md`](assets/demo_report.md). Every run saves `<name>_report.md`, `<name>_findings.png` and `<name>_cleaned.csv` to `output/`.

---

## Project Structure

```
dataset-doctor/
│
├── app.py                 CLI runner
├── graph.py               LangGraph state machine
├── agents.py              *_node functions
├── state.py               DoctorState
├── prompts.py             fix-plan prompt
├── llm.py                 OpenAI-compatible client + MOCK_MODE
├── constants.py           issue types, severities, auto-fixable set
├── config.py              thresholds
├── benchmark.py           injected-error benchmark
│
├── tools/
│   ├── structure_checks.py
│   ├── leakage_checks.py
│   └── label_checks.py
│
├── utils/
│   ├── findings.py
│   ├── report.py
│   └── text.py
│
├── examples/
└── tests/
```

---

## Installation & Running

```bash
conda create -n dataset-doctor python=3.11 -y
conda activate dataset-doctor

pip install -r requirements.txt
cp .env.example .env
```

The detectors need no model. The LLM is used only for the fix plan; point it at any OpenAI-compatible server (vLLM, Ollama, OpenAI), or set `MOCK_MODE=true` to use a template plan.

```bash
python app.py data.csv --target label

python app.py reviews.csv --target sentiment --text-column review

python app.py train.csv --target label --test test.csv
```

---

## Tests

```bash
pytest
```

13 tests: every detector on small synthetic frames, the full pipeline on the dirty demo, train/test overlap, and the compiled LangGraph graph. They also run on every push through GitHub Actions.

---

## Limitations

- Mislabel detection needs a learnable task (≥ 80% CV accuracy) and enough rows per class.
- Outlier detection skips columns whose median absolute deviation is zero (mostly-constant columns).
- Overlap is exact after normalization; paraphrased near-duplicates are not detected yet.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangGraph |
| Detectors | pandas · scikit-learn |
| Fix plan | Any OpenAI-compatible LLM |
| Report | Markdown · Matplotlib |
| CI | GitHub Actions |
