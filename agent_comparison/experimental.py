"""Unified experiment runner for GCPCodeGEN and both OGE agent adaptations."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
import time
import threading

from Single_Agent.local_pipeline import config, request, DEFAULT_SEARCH_BUDGET, REPAIR_SEARCH_RESERVE
from checkpoints import read, save as write

TERMINAL = ('passed', 'failed_verification', 'passed_incomplete_coordination')
STOP = threading.Event()

ROOT = Path(__file__).resolve().parent
RAG = ROOT.parent
DATA = RAG / "data_json/benchmark_with_dag_rebalanced.json"
PLATFORM = RAG / "prompts/codegen/oge_syntax.md"
REGISTRY = ROOT / "algorithms.json"
SDK = RAG / "oge-2.1.3-py3-none-any.whl"
CONFIG = ROOT / "config.yaml"
METHODS = ("OURS", "Single_Agent", "Multi_Agent")
PILOT_IDS = ("T0016", "T0003", "T0062")


def case_record(case):
    return {**{k: case.get(k) for k in ("case_id", "task_type", "lang", "description",
                                        "data_ref", "notes", "difficulty")},
            "target_code": case.get("code"), "target_dag": case.get("dag")}


def case_finished(method, out):
    if method == "OURS":
        return (out / "final.json").is_file()
    summary = out / "summary.json"
    try:
        return summary.is_file() and read(summary)["status"] in TERMINAL
    except (PermissionError, FileNotFoundError):
        return False


def run_case(method, case, settings, run, timeout, retries):
    cid = case["case_id"]
    base = run / method
    base.mkdir(exist_ok=True)
    if STOP.is_set():
        return {'case_id': cid, 'status': 'interrupted'}
    target = base / f"{cid}.json"
    if target.exists():
        return {"case_id": cid, "status": "skipped"}
    work = base / "details" / cid
    work.mkdir(parents=True, exist_ok=True)
    previous = sorted((p for p in work.glob("run_[0-9]*") if p.is_dir()),
                      key=lambda p: int(p.name.rsplit("_", 1)[-1]))
    # Use a stable work directory for new runs and future retries.
    out = previous[-1] if previous else work / "run_0"
    if previous and not (out / "checkpoint_enabled").exists():
        out = work / f"run_{int(previous[-1].name.rsplit('_', 1)[-1]) + 1}"
    out.mkdir(exist_ok=True)
    (out / "checkpoint_enabled").touch()
    n = out.name
    case_input = work / "input.json"
    # Gold code and DAG remain in the benchmark and final records.
    write(case_input, {k: case.get(k) for k in ("case_id", "description", "data_ref", "lang")})
    task = work / "task.txt"
    task.write_text(case["description"] + "\n\n" + (case.get("data_ref") or ""), encoding="utf8")
    model = settings["model"]
    repairs = str(settings["repairs"])
    registry = settings["registry"]
    sdk = settings["sdk"]
    if method == "OURS":
        command = [sys.executable, "-X", "utf8", "-B", "-m", "gcp_runner",
                   "--case", str(case_input), "--out", str(out), "--model", model,
                   "--repairs", repairs, "--registry", registry, "--sdk", sdk,
                   "--config", settings["config"]]
    else:
        command = [sys.executable, "-X", "utf8", "-B", "-m", method + ".local_pipeline",
                   "--config", settings["config"], "--allow-http-model",
                   "--task", str(task), "--platform", str(run / "platform.md"),
                   "--out", str(out), "--model", model, "--budget", str(settings["budget"]),
                   "--repairs", repairs, "--registry", registry, "--sdk", sdk]
    print(method, cid, "start", flush=True)
    start = time.monotonic()
    timing = out / "elapsed.json"
    prior_elapsed = read(timing) if timing.exists() else 0
    returncode = None
    for retry in range(retries + 1):
        if STOP.is_set():
            return {"case_id": cid, "status": "interrupted", "details": str(out)}
        if case_finished(method, out):
            break
        with (work / f"{n}.log").open("a", encoding="utf8") as log:
            log.write(f"\n--- launch {retry + 1} ---\n")
            log.flush()
            proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + timeout
            finished_at = None
            while proc.poll() is None:
                if finished_at is None and case_finished(method, out):
                    finished_at = time.monotonic()
                stopping = STOP.wait(1)
                now = time.monotonic()
                lingering = finished_at is not None and now - finished_at >= 10
                if stopping or now > deadline or lingering:
                    if lingering:
                        print(method, cid, "result saved; stopping lingering task process", flush=True)
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                        except PermissionError:
                            if proc.poll() is None:
                                raise
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    break
            returncode = proc.returncode
        write(timing, round(prior_elapsed + time.monotonic() - start, 2))
        if case_finished(method, out):
            break
        print(method, cid, "interrupted, returncode", returncode, "retry", retry, flush=True)
        if retry < retries and STOP.wait(3):
            break
    elapsed = round(prior_elapsed + time.monotonic() - start, 2)
    if method == "OURS":
        if not (out / "final.json").exists():
            return {"case_id": cid, "status": "interrupted", "returncode": returncode,
                    "details": str(out)}
        record = read(out / "final.json")
    else:
        if not (out / "summary.json").exists():
            return {"case_id": cid, "status": "interrupted", "returncode": returncode,
                    "details": str(out)}
        summary = read(out / "summary.json")
        status = summary["status"]
        if status not in ("passed", "failed_verification", "passed_incomplete_coordination"):
            return {"case_id": cid, "status": status, "returncode": returncode, "details": str(out)}
        attempt = summary["attempts"][-1]["attempt"]
        folder = out / f"attempt_{attempt}"
        verification = read(folder / "verification.json")["result"]
        code = (folder / "generated.py").read_text("utf8")
        record = {"result": dict(verification, code=code, max_fix_num=attempt),
                  "pipeline_state": {"code": code, "summary": summary}, "status": status}
    record["case"] = case_record(case)
    record["result"]["verify_ok_raw"] = record["result"]["verify_ok"]
    record["result"]["first_executability_ok"] = read(out / "attempt_0" / "verification.json")["result"]["executability_ok"]
    record["elapsed_seconds"] = elapsed
    record["details"] = str(out)
    write(target, record)
    return {"case_id": cid, "status": record["status"], "details": str(out),
            "executability_ok": record["result"]["executability_ok"], "elapsed_seconds": elapsed}


def refresh_index(run, cases, methods, workers, failures):
    root_items = []
    index_ok = True
    for method in METHODS:
        base = run / method
        if not base.exists():
            continue
        items = []
        unreadable = []
        for c in cases:
            cid = c["case_id"]
            path = base / f"{cid}.json"
            if path.exists():
                try:
                    obj = read(path)
                except PermissionError:
                    index_ok = False
                    unreadable.append({"case_id": cid, "status": "result_unreadable",
                                       "error_type": "PermissionError", "path": str(path)})
                    print(f"{method} {cid}: result temporarily inaccessible; will check again.", flush=True)
                    continue
                items.append({"case_id": cid, "task_type": c["task_type"], "lang": c["lang"],
                              "verify_ok": obj["result"]["verify_ok"],
                              "executability_ok": obj["result"]["executability_ok"],
                              "status": obj["status"], "path": str(path)})
        index = {"experiment": method, "count": len(cases), "max_workers": workers,
                 "items": items, "failures": [f for f in failures.get(method, [])
                                                if not (base / (f["case_id"] + ".json")).exists()] + unreadable}
        try:
            write(base / "index.json", index)
        except PermissionError:
            index_ok = False
            print(f"{method}: index temporarily inaccessible; will refresh again.", flush=True)
        root_items.append({"name": method, "dir": str(base), "completed": len(items),
                           "expected": len(cases), "failures": index["failures"]})
    try:
        write(run / "index.json", {"run_id": run.name, "count": len(cases), "experiments": root_items})
    except PermissionError:
        index_ok = False
        print("Experiment index temporarily inaccessible; will refresh again.", flush=True)
    return index_ok


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--config", type=Path, default=CONFIG, help="Local experiment configuration")
    p.add_argument("--check", action="store_true", help="Check local experiment resources without model calls")
    p.add_argument("--cases", nargs="+", default=list(PILOT_IDS))
    p.add_argument("--all", action="store_true")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--task-timeout", type=int, default=3600, help="Maximum seconds per task process launch")
    p.add_argument("--retries", type=int, default=2, help="Automatic restarts of interrupted task processes")
    p.add_argument("--repairs", type=int, choices=range(4), default=3)
    p.add_argument("--budget", type=int, default=DEFAULT_SEARCH_BUDGET)
    p.add_argument("--model")
    p.add_argument("--platform", type=Path, help="Agent programming conventions; defaults to the saved version on resume")
    args = p.parse_args()
    if args.budget <= 0:
        p.error('Search budget must be positive.')
    data, registry, sdk, default_platform = DATA, REGISTRY, SDK, PLATFORM
    cases_all = read(data)
    by_id = {x["case_id"]: x for x in cases_all}
    cases = cases_all if args.all else [by_id[x] for x in args.cases]
    if args.workers <= 0 or args.task_timeout <= 0 or args.retries < 0 or len({x["case_id"] for x in cases}) != len(cases):
        p.error("Use positive workers and timeout, nonnegative retries and unique case IDs.")
    if args.check:
        for resource in (data, registry, sdk, args.platform or default_platform):
            if not resource.is_file():
                p.error(f"Missing resource: {resource}")
        if "Single_Agent" in args.methods:
            from Single_Agent.oge_agent import templates
            templates()
        print(f"{len(cases)} cases, {len(args.methods)} methods, SDK {sdk.name}. No API calls made.")
        return 0
    config_path = args.config.resolve()
    endpoint, key, _ = config(config_path)
    names = [x["id"] for x in request(endpoint + "/models", key)["data"]]
    model = args.model or (names[0] if len(names) == 1 else None)
    if model not in names:
        p.error("Select a deployed model: " + str(names))
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    platform = args.platform.resolve() if args.platform else ((run / "platform.md") if (run / "platform.md").exists() else default_platform)
    settings = {"model": model, "temperature": 0.2, "enable_thinking": False,
                "profile": "oge-2.1.3", "dataset": str(data), "config": str(config_path),
                "case_ids": [c["case_id"] for c in cases], "registry": str(registry), "sdk": str(sdk),
                "repairs": args.repairs, "budget": args.budget,
                "search_policy": {"repair_search": True, "reserve_per_repair": REPAIR_SEARCH_RESERVE}}
    if (run / "settings.json").exists():
        existing = read(run / "settings.json")
        for key in ("model", "case_ids", "repairs", "budget", "registry", "profile", "sdk", "dataset"):
            if existing.get(key) != settings[key]:
                raise ValueError(f"Run configuration differs: {key}")
    else:
        write(run / "settings.json", settings)
        (run / "platform.md").write_bytes(platform.read_bytes())
    print("SDK:", sdk.name, "Registry:", registry, flush=True)
    failures = {}
    for method in METHODS:
        idx = run / method / "index.json"
        if idx.exists():
            try:
                failures[method] = read(idx).get("failures", [])
            except PermissionError:
                print(f"{method}: previous index temporarily inaccessible; rebuilding from results.", flush=True)
    # Interleave methods for every case, leaving independent jobs resumable.
    jobs = [(method, c) for c in cases for method in args.methods]
    STOP.clear()
    refresh_index(run, cases, args.methods, args.workers, failures)
    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        pending = {pool.submit(run_case, method, c, settings, run, args.task_timeout, args.retries):
                   (method, c["case_id"]) for method, c in jobs}
        for future in as_completed(pending):
            method, cid = pending[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"case_id": cid, "status": "interrupted", "error_type": type(exc).__name__}
            failures[method] = [f for f in failures.get(method, []) if f["case_id"] != cid]
            if result["status"] not in (*TERMINAL, "skipped"):
                failures[method].append(result)
            print(method, cid, result, flush=True)
            refresh_index(run, cases, args.methods, args.workers, failures)
    except KeyboardInterrupt:
        STOP.set()
        print("Stopping active tasks; run the same command to resume.", flush=True)
        return 130
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        index_ok = refresh_index(run, cases, args.methods, args.workers, failures)
    if not index_ok:
        print("Some index files remain inaccessible. Run the same command to refresh them.", flush=True)
    return int(not index_ok or any(failures.get(m) for m in args.methods))


if __name__ == "__main__":
    raise SystemExit(main())
