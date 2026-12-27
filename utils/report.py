from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


SEVERITY_COLORS = {
    "critical": "#4b1d8f",
    "high":     "#6a3fb5",
    "medium":   "#9a7fd6",
    "low":      "#cdbfee",
}

SEVERITY_ICONS = {
    "critical": "🟥",
    "high":     "🟧",
    "medium":   "🟨",
    "low":      "⬜",
}


def save_severity_chart(findings, path: Path):
    issues = [f for f in findings if f["severity"] in SEVERITY_COLORS]
    if not issues:
        return None

    labels = [f"{f['issue']}" + (f"\n({f['column']})" if f["column"] else "") for f in issues][:15]
    counts = [f["count"] for f in issues][:15]
    colors = [SEVERITY_COLORS[f["severity"]] for f in issues][:15]

    fig, ax = plt.subplots(figsize=(8, 0.45 * len(labels) + 1.2))
    ax.barh(labels[::-1], counts[::-1], color=colors[::-1])
    ax.set_xlabel("Rows affected")
    ax.set_title("Findings by severity")
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_report(state: Dict[str, Any], output_dir: Path) -> Path:
    name = Path(state["data_path"]).stem
    profile = state.get("profile") or {}
    triage = state.get("triage") or {}
    findings = [f for f in state.get("findings") or [] if f["severity"] != "none"]
    notes = [f for f in state.get("findings") or [] if f["severity"] == "none"]

    chart = save_severity_chart(findings, output_dir / f"{name}_findings.png")
    verdict = "✅ Ready to train" if triage.get("ready_to_train") else "⛔ Fix critical and high issues before training"

    lines = [
        f"# Dataset Doctor Report — `{name}`",
        "",
        f"_Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}_",
        "",
        f"**Verdict:** {verdict}",
        "",
        "| Rows | Columns | Missing cells | Target |",
        "|------|---------|---------------|--------|",
        f"| {profile.get('rows')} | {profile.get('columns')} | {profile.get('missing')} | `{state.get('target')}` |",
        "",
        "## Findings",
        "",
        "| | Issue | Column | Rows | Detail |",
        "|---|-------|--------|------|--------|",
    ]

    for f in findings:
        lines.append(f"| {SEVERITY_ICONS[f['severity']]} | `{f['issue']}` | {f['column'] or '–'} | {f['count']} | {f['detail']} |")

    if not findings:
        lines.append("| ✅ | none | – | 0 | No issues found. |")

    for note in notes:
        lines += ["", f"> ℹ️ {note['detail']}"]

    if chart:
        lines += ["", f"![findings]({chart.name})"]

    applied = state.get("fixes_applied") or []
    if applied:
        lines += ["", "## Applied automatically", "", "| Issue | Action | Rows |", "|-------|--------|------|"]
        lines += [f"| `{a['issue']}` | {a['action']} | {a['rows']} |" for a in applied]
        lines += ["", f"Cleaned file: `{Path(state.get('cleaned_path', '')).name}`"]

    plan = state.get("fix_plan") or {}
    if plan.get("steps"):
        lines += ["", "## Fix plan", "", plan.get("summary", ""), ""]
        lines += [f"{i}. **{s['issue']}** — {s['action']} _{s.get('why', '')}_" for i, s in enumerate(plan["steps"], 1)]

    suggestions = next((f["extra"]["suggestions"] for f in findings if f["issue"] == "suspected_mislabel"), None)
    if suggestions:
        lines += ["", "## Rows to review", "", "| Row | Given | Suggested | Confidence |", "|-----|-------|-----------|------------|"]
        for row, s in list(suggestions.items())[:20]:
            lines.append(f"| {row} | {s['given']} | {s['suggested']} | {s['confidence']:.0%} |")

    path = output_dir / f"{name}_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
