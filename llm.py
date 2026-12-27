import json
import os
from typing import Any, Dict

from dotenv import load_dotenv

from config import OPENAI_BASE_URL, OPENAI_MODEL


load_dotenv(override=True)


def safe_json_loads(value: str) -> Dict[str, Any]:
    if not value:
        return {"_raw_model_output": value, "_parse_error": "Model output was empty."}

    text = value.strip()
    if text.startswith("```json"):
        text = text.replace("```json", "", 1).strip()
    if text.startswith("```"):
        text = text.replace("```", "", 1).strip()
    if text.endswith("```"):
        text = text[:-3].strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass

    return {"_raw_model_output": value, "_parse_error": "Model output was not valid JSON."}


def mock_response(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    if "data quality fix planner" in system_prompt:
        findings = json.loads(user_prompt.split("Findings:", 1)[-1])
        steps = []
        for finding in findings:
            steps.append({
                "issue":  finding["issue"],
                "action": MOCK_ACTIONS.get(finding["issue"], "Review these rows manually."),
                "why":    finding["detail"],
            })
        return {
            "summary": f"{len(findings)} open issues. Fix critical ones before any training run.",
            "steps":   steps,
        }

    return {"message": "Mock response"}


MOCK_ACTIONS = {
    "train_test_overlap": "Remove the overlapping rows from the test set, then split by a group key.",
    "target_leak":        "Drop the column or rebuild it from information available at prediction time.",
    "conflicting_labels": "Send conflicting rows to an annotator and keep one agreed label.",
    "suspected_mislabel": "Review the flagged rows with the suggested label shown next to the given one.",
    "id_like_column":     "Exclude the identifier from the features.",
    "high_missing":       "Impute with a missing-indicator column, or drop the column.",
    "class_imbalance":    "Use stratified splits and class weights; report macro F1, not accuracy.",
    "numeric_outlier":    "Check the source system for entry errors; cap or remove confirmed errors.",
}


def run_json_llm(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    if os.getenv("MOCK_MODE", "false").lower() == "true":
        return mock_response(system_prompt, user_prompt)

    from openai import OpenAI

    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
        base_url=os.getenv("OPENAI_BASE_URL", OPENAI_BASE_URL),
    )

    try:
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", OPENAI_MODEL),
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
    except Exception as exc:
        return {"error": f"LLM request failed: {exc}"}

    return safe_json_loads(response.choices[0].message.content)
