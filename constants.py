ISSUE_TYPES = [
    "exact_duplicate",
    "conflicting_labels",
    "label_typo",
    "suspected_mislabel",
    "train_test_overlap",
    "target_leak",
    "id_like_column",
    "numeric_outlier",
    "high_missing",
    "constant_column",
    "class_imbalance",
]

SEVERITY = {
    "train_test_overlap": "critical",
    "target_leak":        "critical",
    "conflicting_labels": "high",
    "label_typo":         "high",
    "suspected_mislabel": "medium",
    "exact_duplicate":    "medium",
    "id_like_column":     "medium",
    "high_missing":       "medium",
    "class_imbalance":    "medium",
    "numeric_outlier":    "low",
    "constant_column":    "low",
}

SEVERITY_ORDER = {
    "none":     0,
    "low":      1,
    "medium":   2,
    "high":     3,
    "critical": 4,
}

AUTO_FIXABLE = {
    "exact_duplicate",
    "label_typo",
    "constant_column",
}

AGENT_NAMES = {
    "profile_agent":   "Dataset Profile",
    "structure_agent": "Structure Checks",
    "label_agent":     "Label Checks",
    "leakage_agent":   "Leakage Checks",
    "triage_agent":    "Triage",
    "fix_agent":       "Safe Fixes",
    "planner_agent":   "Fix Plan",
    "report_agent":    "Report",
}
