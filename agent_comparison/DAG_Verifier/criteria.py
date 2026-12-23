# Extracted from GCPCodeGEN/src/paper_benchmarks/evaluate_results_with_difficulty.py
import ast
import json
from typing import Any

def parse_maybe_json_or_pyobj(x: Any) -> Any:
    """
    Accepted inputs:
    - Existing dictionaries or lists
    - JSON strings
    - Python literal strings in saved verification reports
    Return None when parsing fails.
    """
    if x is None:
        return None
    if isinstance(x, (dict, list)):
        return x
    if not isinstance(x, str):
        return None

    s = x.strip()
    if not s:
        return None

    # 1) JSON
    try:
        return json.loads(s)
    except Exception:
        pass

    # Parse Python literals from saved verification records.
    try:
        return ast.literal_eval(s)
    except Exception:
        return None

def get_dag_json_state(verify_report: Any) -> str:
    """
    Returns:
      - "missing": the report is not a dictionary or has no dag_json field
      - "empty": dag_json is explicitly empty
      - "nonempty": dag_json is present and nonempty
    """
    vr = parse_maybe_json_or_pyobj(verify_report)
    if not isinstance(vr, dict) or "dag_json" not in vr:
        return "missing"

    dag_json = vr.get("dag_json")
    if isinstance(dag_json, list):
        return "nonempty" if len(dag_json) > 0 else "empty"
    if dag_json is None:
        return "missing"
    return "nonempty"

def is_effective_executable(verify_ok: Any, verify_report: Any) -> bool:
    return (verify_ok is True) and (get_dag_json_state(verify_report) == "nonempty")
