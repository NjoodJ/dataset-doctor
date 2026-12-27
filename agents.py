import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from config import OUTPUT_DIR
from constants import AUTO_FIXABLE, SEVERITY_ORDER
from llm import run_json_llm
from prompts import FIX_PLAN_PROMPT
from tools.label_checks import run_label_checks
from tools.leakage_checks import find_target_leaks, find_train_test_overlap
from tools.structure_checks import run_structure_checks
from utils.report import write_report


def load_frame(path: str) -> pd.DataFrame:
    if str(path).endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


def ensure_list(value: Any) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def profile_node(state: Dict[str, Any]) -> Dict[str, Any]:
    df = load_frame(state["data_path"])
    target = state.get("target")
    errors = list(state.get("errors") or [])

    if target and target not in df.columns:
        errors.append(f"Target column '{target}' not found.")

    profile = {
        "rows":     int(len(df)),
        "columns":  int(df.shape[1]),
        "dtypes":   {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing":  int(df.isna().sum().sum()),
        "classes":  {str(k): int(v) for k, v in df[target].value_counts().items()} if target in df else {},
    }

    return {"profile": profile, "findings": [], "fixes_applied": [], "errors": errors}


def structure_node(state: Dict[str, Any]) -> Dict[str, Any]:
    df = load_frame(state["data_path"])
    findings = run_structure_checks(df, state.get("target"), state.get("text_column"))
    return {"findings": ensure_list(state.get("findings")) + findings}


def leakage_node(state: Dict[str, Any]) -> Dict[str, Any]:
    df = load_frame(state["data_path"])
    target = state.get("target")
    findings = ensure_list(state.get("findings"))

    skip = [f["column"] for f in findings if f["issue"] == "id_like_column"]
    findings += find_target_leaks(df, target, skip + [state.get("text_column")])

    if state.get("test_path"):
        test = load_frame(state["test_path"])
        findings += find_train_test_overlap(df, test, target, state.get("text_column"))

    return {"findings": findings}


def label_node(state: Dict[str, Any]) -> Dict[str, Any]:
    df = load_frame(state["data_path"])
    findings = ensure_list(state.get("findings"))
    skip = [f["column"] for f in findings if f["issue"] in {"target_leak", "id_like_column"}]

    findings += run_label_checks(df, state.get("target"), state.get("text_column"), skip_columns=skip)
    return {"findings": findings}


def triage_node(state: Dict[str, Any]) -> Dict[str, Any]:
    findings = [f for f in ensure_list(state.get("findings")) if f["severity"] != "none"]
    findings.sort(key=lambda f: SEVERITY_ORDER[f["severity"]], reverse=True)

    counts = {level: 0 for level in ["critical", "high", "medium", "low"]}
    for finding in findings:
        counts[finding["severity"]] += 1

    notes = [f for f in ensure_list(state.get("findings")) if f["severity"] == "none"]
    worst = findings[0]["severity"] if findings else "none"
    return {
        "findings": findings + notes,
        "triage": {
            "worst":          worst,
            "counts":         counts,
            "ready_to_train": counts["critical"] == 0 and counts["high"] == 0,
        },
    }


def fix_node(state: Dict[str, Any]) -> Dict[str, Any]:
    df = load_frame(state["data_path"])
    target = state.get("target")
    applied: List[Dict[str, Any]] = []

    for finding in ensure_list(state.get("findings")):
        if finding["issue"] not in AUTO_FIXABLE:
            continue

        if finding["issue"] == "label_typo":
            before = int((df[target].astype(str) == finding["extra"]["from"]).sum())
            df[target] = df[target].astype(str).replace({finding["extra"]["from"]: finding["extra"]["to"]})
            applied.append({"issue": "label_typo", "action": f"'{finding['extra']['from']}' → '{finding['extra']['to']}'", "rows": before})

        elif finding["issue"] == "constant_column" and finding["column"] in df:
            df = df.drop(columns=[finding["column"]])
            applied.append({"issue": "constant_column", "action": f"dropped column '{finding['column']}'", "rows": 0})

    rows = [r for f in ensure_list(state.get("findings")) if f["issue"] == "exact_duplicate"
            for r in f["extra"].get("all_rows", [])]
    if rows:
        df = df.drop(index=[r for r in rows if r in df.index])
        applied.append({"issue": "exact_duplicate", "action": "dropped repeated rows", "rows": len(rows)})

    cleaned_path = OUTPUT_DIR / f"{Path(state['data_path']).stem}_cleaned.csv"
    df.to_csv(cleaned_path, index=False)

    return {"fixes_applied": applied, "cleaned_path": str(cleaned_path)}


def planner_node(state: Dict[str, Any]) -> Dict[str, Any]:
    open_findings = [
        {"issue": f["issue"], "severity": f["severity"], "column": f["column"], "count": f["count"], "detail": f["detail"]}
        for f in ensure_list(state.get("findings"))
        if f["severity"] != "none" and f["issue"] not in AUTO_FIXABLE
    ]

    if not open_findings:
        return {"fix_plan": {"summary": "No open issues after the automatic fixes.", "steps": []}}

    result = run_json_llm(FIX_PLAN_PROMPT, "Findings:" + json.dumps(open_findings, ensure_ascii=False))
    if "error" in result or "_parse_error" in result or not isinstance(result.get("steps"), list):
        errors = list(state.get("errors") or [])
        errors.append(f"Planner failed: {result.get('error') or result.get('_parse_error') or 'missing steps'}")
        return {"fix_plan": {"summary": "Planner unavailable; see findings.", "steps": []}, "errors": errors}

    return {"fix_plan": result}


def report_node(state: Dict[str, Any]) -> Dict[str, Any]:
    path = write_report(state, OUTPUT_DIR)
    return {"report_path": str(path)}
