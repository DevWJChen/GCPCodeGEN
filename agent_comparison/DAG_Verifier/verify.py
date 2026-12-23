"""Verify reviewed OGE scripts locally. A Python subprocess is not a security sandbox."""
import argparse
import ast
import re
import json
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import code_verify, criteria
else:
    import code_verify, criteria

BASE = Path(__file__).resolve().parent
SDK = BASE.parent.parent / "oge-2.1.3-py3-none-any.whl"
REGISTRY = BASE.parent / "algorithms.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def error_context(code, report, registry):
    """Extract the failing generated-script line and call from the actual traceback."""
    trace = report.get("err_traceback") or ""
    frames = re.findall(r'File "[^"]*generated_code\.py", line (\d+)', trace)
    if not frames:
        return
    line = int(frames[-1])
    source = code.strip().splitlines()
    if not 1 <= line <= len(source):
        return
    detail = {"line": line, "source": source[line - 1].strip()}
    try:
        tree = ast.parse(code.strip())
    except SyntaxError:
        tree = None
    if tree:
        candidates = []
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "getProcess" and node.args
                    and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)
                    and node.lineno <= line <= node.end_lineno):
                candidates.append(node.args[0].value)
        if len(set(candidates)) == 1:
            name = candidates[0]
            detail["operator"] = name
            if report.get("err_message") == "'NoneType' object has no attribute 'call'":
                algorithms = json.loads(registry.read_text("utf-8-sig"))
                if name not in algorithms:
                    detail["diagnosis"] = f"Operator {name} is unavailable in the selected OGE registry."
    report["error_context"] = detail


def verify(code, *, registry=None, timeout_s=30, sdk=None):
    sdk = Path(sdk or SDK).resolve()
    if not sdk.is_file():
        raise FileNotFoundError(f'OGE SDK unavailable: {sdk}')
    registry = Path(registry or os.getenv("OGE_ALGORITHMS_FILE") or REGISTRY).resolve()
    if not registry.is_file():
        raise FileNotFoundError(f"OGE registry unavailable: {registry}")
    fingerprint = {"sdk": sdk.name, "sdk_sha256": digest(sdk),
                   "registry": str(registry), "registry_sha256": digest(registry),
                   "script_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest()}
    state = code_verify.run(SimpleNamespace(code=code, trace={}), str(registry), timeout_s, sdk=sdk)
    report = json.loads(state.verify_report)
    if report.get("stage") == "setup":
        raise RuntimeError(report.get("err_message", "Invalid OGE verifier environment"))
    if not state.verify_ok:
        error_context(code, report, registry)
    result = {"verify_ok": state.verify_ok, "verify_report": report,
              "dag_json_state": criteria.get_dag_json_state(report),
              "executability_ok": criteria.is_effective_executable(state.verify_ok, report)}
    return {"result": result, "trace": state.trace, "versions": fingerprint}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scripts", nargs="+", type=Path)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reviewed", action="store_true", required=True,
                        help="I reviewed these files for local execution")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("Timeout must be positive")
    failed = False
    for index, path in enumerate(args.scripts, 1):
        record = verify(path.read_text(encoding="utf-8-sig"), registry=args.registry,
                        timeout_s=args.timeout, sdk=args.sdk)
        record["source"] = str(path)
        r = record["result"]
        failed |= not r["executability_ok"]
        text = json.dumps(record, ensure_ascii=False, indent=2)
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            dst = args.output_dir / f"{index:03d}_{path.parent.name}_{path.stem}.json"
            with dst.open("x", encoding="utf-8") as f:
                f.write(text + "\n")
            print(dst, "verify_ok:", r["verify_ok"], "DAG:", r["dag_json_state"],
                  "executability_ok:", r["executability_ok"])
        else:
            print(text)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
