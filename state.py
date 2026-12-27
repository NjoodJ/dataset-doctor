from typing import Any, Dict, List, Optional, TypedDict


class DoctorState(TypedDict, total=False):
    data_path: Optional[str]
    test_path: Optional[str]
    target: Optional[str]
    text_column: Optional[str]

    profile: Optional[Dict[str, Any]]
    findings: List[Dict[str, Any]]
    triage: Optional[Dict[str, Any]]

    fixes_applied: List[Dict[str, Any]]
    cleaned_path: Optional[str]
    fix_plan: Optional[Dict[str, Any]]
    report_path: Optional[str]

    errors: List[str]
