import argparse
from datetime import datetime

from constants import AGENT_NAMES


def print_result(node_name, data):
    if not isinstance(data, dict):
        return

    print(f"[{AGENT_NAMES.get(node_name, node_name)}]")

    if node_name == "profile_agent":
        profile = data.get("profile") or {}
        print(f"  rows {profile.get('rows')} | columns {profile.get('columns')} | missing cells {profile.get('missing')}")
    elif node_name in {"structure_agent", "leakage_agent", "label_agent"}:
        print(f"  findings so far: {len(data.get('findings') or [])}")
    elif node_name == "triage_agent":
        triage = data.get("triage") or {}
        print(f"  {triage.get('counts')} | ready to train: {triage.get('ready_to_train')}")
    elif node_name == "fix_agent":
        for fix in data.get("fixes_applied") or []:
            print(f"  fixed {fix['issue']}: {fix['action']} ({fix['rows']} rows)")
    elif node_name == "planner_agent":
        print(f"  {len((data.get('fix_plan') or {}).get('steps', []))} steps")
    elif node_name == "report_agent":
        print(f"  {data.get('report_path')}")

    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--target", "-t", required=True)
    ap.add_argument("--text-column", default=None)
    ap.add_argument("--test", default=None)
    args = ap.parse_args()

    from graph import build_graph

    print("=" * 60)
    print("  dataset-doctor")
    print("=" * 60)
    print(f"Data    : {args.data}")
    print(f"Target  : {args.target}")
    print(f"Started : {datetime.now().strftime('%H:%M:%S')}")
    print("=" * 60)
    print()

    graph = build_graph()
    initial = {
        "data_path":   args.data,
        "test_path":   args.test,
        "target":      args.target,
        "text_column": args.text_column,
        "errors":      [],
    }

    for event in graph.stream(initial):
        for node_name, data in event.items():
            print_result(node_name, data)


if __name__ == "__main__":
    main()
