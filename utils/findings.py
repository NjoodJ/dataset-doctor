from typing import Any, Dict, List, Optional

from constants import SEVERITY


def make_finding(
    issue: str,
    count: int,
    detail: str,
    column: Optional[str] = None,
    rows: Optional[List[int]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "issue":    issue,
        "severity": SEVERITY[issue],
        "column":   column,
        "count":    int(count),
        "rows":     [int(row) for row in (rows or [])],
        "detail":   detail,
        "extra":    extra or {},
    }


def sample_rows(index, limit: int = 25) -> List[int]:
    return [int(row) for row in list(index)[:limit]]
