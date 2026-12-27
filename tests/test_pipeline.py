import pytest

from agents import fix_node, label_node, leakage_node, planner_node, profile_node, structure_node, triage_node


DIRTY = "examples/breast_cancer_dirty.csv"


@pytest.fixture(autouse=True)
def mock_mode(monkeypatch):
    monkeypatch.setenv("MOCK_MODE", "true")


def run_nodes(state):
    for node in [profile_node, structure_node, leakage_node, label_node, triage_node, fix_node, planner_node]:
        state.update(node(state))
    return state


def test_pipeline_on_dirty_demo():
    state = run_nodes({"data_path": DIRTY, "target": "target", "errors": []})
    issues = {f["issue"] for f in state["findings"]}

    assert {"target_leak", "label_typo", "exact_duplicate"} <= issues
    assert state["findings"][0]["severity"] == "critical"
    assert state["triage"]["ready_to_train"] is False
    assert any(fix["issue"] == "label_typo" for fix in state["fixes_applied"])
    assert state["fix_plan"]["steps"]


def test_overlap_with_test_file():
    state = run_nodes({
        "data_path": "examples/breast_cancer_train.csv",
        "test_path": "examples/breast_cancer_test.csv",
        "target":    "target",
        "errors":    [],
    })
    assert "train_test_overlap" in {f["issue"] for f in state["findings"]}


def test_graph_runs_end_to_end():
    pytest.importorskip("langgraph")
    from graph import build_graph

    final = build_graph().invoke({"data_path": DIRTY, "target": "target", "errors": []})
    assert final["report_path"].endswith("_report.md")
