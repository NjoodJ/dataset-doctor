from typing import Any, Dict

from langgraph.graph import END, StateGraph

from agents import (
    fix_node,
    label_node,
    leakage_node,
    planner_node,
    profile_node,
    report_node,
    structure_node,
    triage_node,
)
from state import DoctorState


def after_profile(state: Dict[str, Any]) -> str:
    return "report_agent" if state.get("errors") else "structure_agent"


def after_triage(state: Dict[str, Any]) -> str:
    counts = (state.get("triage") or {}).get("counts", {})
    return "fix_agent" if sum(counts.values()) else "report_agent"


def build_graph():
    workflow = StateGraph(DoctorState)

    workflow.add_node("profile_agent",   profile_node)
    workflow.add_node("structure_agent", structure_node)
    workflow.add_node("leakage_agent",   leakage_node)
    workflow.add_node("label_agent",     label_node)
    workflow.add_node("triage_agent",    triage_node)
    workflow.add_node("fix_agent",       fix_node)
    workflow.add_node("planner_agent",   planner_node)
    workflow.add_node("report_agent",    report_node)

    workflow.set_entry_point("profile_agent")

    workflow.add_conditional_edges(
        "profile_agent",
        after_profile,
        {"structure_agent": "structure_agent", "report_agent": "report_agent"},
    )
    workflow.add_edge("structure_agent", "leakage_agent")
    workflow.add_edge("leakage_agent",   "label_agent")
    workflow.add_edge("label_agent",     "triage_agent")

    workflow.add_conditional_edges(
        "triage_agent",
        after_triage,
        {"fix_agent": "fix_agent", "report_agent": "report_agent"},
    )
    workflow.add_edge("fix_agent",       "planner_agent")
    workflow.add_edge("planner_agent",   "report_agent")
    workflow.add_edge("report_agent",    END)

    return workflow.compile()
