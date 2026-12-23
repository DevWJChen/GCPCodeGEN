"""Evaluate saved experiment results with the original GCPCodeGEN Batch correctness judges."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RAG = ROOT.parent
DEFAULT_RUN = ROOT / "benchmarks_results/agent_comparison"
JUDGE_CONFIG = ROOT / "config.yaml"
METHODS = ("OURS", "Single_Agent", "Multi_Agent")
MODEL = None


def configure(run, config_path=JUDGE_CONFIG, model=None, inspect_only=False):
    global MODEL
    sys.path.insert(0, str(RAG))
    from src.paper_benchmarks import correctness_judges_batch as batch
    from src.paper_benchmarks import summary_all_results_with_difficulty as summary
    from src.tools import prompt_loader, config

    prompt_loader.PROMPTS_DIR = RAG / "prompts"

    local = config.load_config(str(config_path)) if Path(config_path).is_file() else {}
    judge_settings = local.get("judge", {})
    batch.RUN_DIR = run
    batch.EXPERIMENTS = list(METHODS)
    batch.TEST_MODE = False
    MODEL = model or judge_settings.get("model")
    if not MODEL:
        registry = batch.load_json(batch.get_out_dir() / "batch_jobs_registry.json", [])
        recorded_models = {row["model"] for row in registry if row.get("model")}
        if len(recorded_models) == 1:
            MODEL = recorded_models.pop()
    if inspect_only and not MODEL:
        MODEL = "inspection-model"

    def judge_config(_path):
        llm = dict(judge_settings)
        if inspect_only:
            # The client only constructs JSONL requests in this stage.
            llm.update(provider="dashscope", api_key="local-inspection-only",
                       base_url="https://example.invalid/v1", timeout_s=120)
        elif not MODEL or not all(llm.get(k) for k in ("provider", "api_key", "base_url", "timeout_s")):
            raise ValueError("Supply the judging model and service settings in config.yaml.")
        llm["model"] = MODEL
        return {"llm": llm}

    batch.BATCH_ENABLE_THINKING = False
    batch.load_config = judge_config

    original_judges = batch.build_judges
    styles = {
        "semantic": "Assess semantic fidelity and the appropriateness of data roles. Check whether the task, data, factors, and outputs align with the request.",
        "fulfillment": "Assess task completion and output quality. Check whether the code delivers the requested, usable results.",
        "param": "Assess parameter validity and result plausibility, including bands, formulas, product levels, scaling, thresholds, windows, timing, and verification evidence.",
    }

    def english_judges():
        judges = original_judges()
        for judge in judges:
            judge.judge_style = styles[judge.judge_type]
        return judges

    def output_contract(judge):
        schema = json.dumps(judge.schema.model_json_schema(), ensure_ascii=False, indent=2)
        return ("\n\nOutput requirements\nReturn exactly one JSON object, without explanatory "
                "text or Markdown fences. Include every required field, following this JSON Schema:\n"
                + schema)

    batch.build_judges = english_judges
    batch.build_output_contract_hint = output_contract
    return batch, summary


def collect_records(batch):
    run = batch.RUN_DIR
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8-sig"))
    case_ids = set(settings["case_ids"])
    if not case_ids:
        raise ValueError("The experiment has no selected tasks.")
    expected = {(method, case_id) for method in METHODS for case_id in case_ids}
    records = batch.collect_all_records()
    keys = [(method, case_id) for method, case_id, _ in records]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("One or more methods have missing or duplicate result records.")
    for method, case_id, record in records:
        case, result = record["case"], record["result"]
        if not all((case.get(k) or "").strip() for k in ("description", "target_code")):
            raise ValueError(f"{method} {case_id}: missing task description or reference code.")
        if not (result.get("code") or "").strip():
            raise ValueError(f"{method} {case_id}: no saved generated code.")
        if not {"verify_ok", "executability_ok", "dag_json_state", "verify_report"} <= result.keys():
            raise ValueError(f"{method} {case_id}: verification metadata missing.")
    with (run / "metrics_by_case.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    metric_keys = [(row["experiment"], row["case_id"]) for row in rows]
    if len(metric_keys) != len(expected) or set(metric_keys) != expected:
        raise ValueError("Existing structural metrics do not cover all saved results.")
    return records, expected


def inspect(batch, records):
    client, provider, model = batch.build_batch_client()
    system_prompt = batch.render(batch.PROMPT_SYSTEM)
    print(f"Provider: {provider}; model: {model}; thinking: {batch.BATCH_ENABLE_THINKING}")
    print(f"Structured output: {batch.BATCH_STRUCTURED_OUTPUT_MODE}; local inspection only.")
    ids = set()
    for judge in batch.build_judges():
        size = 0
        for method, case_id, record in records:
            request = batch.build_request_for_case(
                method, case_id, record, judge, system_prompt, client
            )
            body = request["body"]
            if body["model"] != MODEL or body["enable_thinking"] is not False:
                raise ValueError("Unexpected model or thinking setting in request.")
            if request["custom_id"] in ids:
                raise ValueError("Duplicate Batch custom_id.")
            ids.add(request["custom_id"])
            size += len(json.dumps(request, ensure_ascii=False).encode("utf-8")) + 1
        print(f"{judge.judge_id}: {len(records)} requests, {size / 1024**2:.2f} MiB (local JSONL)")
    print(f"Prepared and checked {len(ids)} requests in memory.")
    for method in METHODS:
        n = sum(m == method for m, _, _ in records)
        passed = sum(r["result"]["executability_ok"] is True for m, _, r in records if m == method)
        print(f"{method}: {n} cases, {passed} passed DAG verification.")
    batch.inspect_run_plan()


def merge_metrics(batch, summary, records, expected):
    run = batch.RUN_DIR
    out = batch.get_out_dir()
    judgement_path = out / "summary_by_case.jsonl"
    rows = [json.loads(line) for line in judgement_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    scored = {
        (row["experiment"], row["case_id"])
        for row in rows
        if row["judge_count_ok"] == row["judge_count_total"]
        and (row.get("aggregate") or {}).get("score_overall") is not None
    }
    if scored != expected or len(rows) != len(expected):
        counts = Counter(method for method, _ in expected - scored)
        raise ValueError(f"Correctness incomplete; missing scores by method: {dict(counts)}. "
                         "Harvest all jobs and use the retry stage for missing judgments.")
    score_map, exp_scores = summary.load_correctness_from_summary(str(judgement_path))
    case_meta = {case_id: record["case"] for _, case_id, record in records}
    summary.update_metrics_by_case_csv(
        str(run / "metrics_by_case.csv"), score_map, case_meta,
        output_path=str(out / "metrics_by_case.csv"),
    )
    summary.update_metrics_summary(
        str(run / "metrics_summary.json"), exp_scores,
        output_path=str(out / "metrics_summary.json"), normalize_to_01=False,
    )
    from evaluate_results import difficulty_name
    data = json.loads((run / "metrics_summary_by_difficulty.json").read_text(encoding="utf-8"))
    metric_rows = summary.load_metrics_by_case_rows(str(out / "metrics_by_case.csv"))
    for difficulty, group in [("overall", data["overall"]), *data["by_difficulty"].items()]:
        for item in group["experiments"]:
            selected = [
                dict(row, experiment="OURS") for row in metric_rows
                if row["experiment"] == item["experiment"]
                and (difficulty == "overall" or difficulty_name(row["difficulty"]) == difficulty_name(difficulty))
            ]
            item["Correctness"] = summary.aggregate_rows_to_summary(
                selected, difficulty
            )["experiments"][0]["Correctness"]
    data["correctness_judge_model"] = MODEL
    target = out / "metrics_summary_by_difficulty.json"
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Complete correctness metrics saved to {target}")
    for item in data["overall"]["experiments"]:
        print(f'{item["experiment"]}: Correctness = {item["Correctness"]:.6f}')


def install_success_checkpoints(batch):
    """Only successfully scored requests count as done, so failed scores can be retried."""
    def successful_keys(path):
        if not path.is_file():
            return set()
        done = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("ok") is True and row.get("experiment") and row.get("case_id"):
                done.add(f'{row["experiment"]}::{row["case_id"]}')
        return done
    batch.load_done_keys = successful_keys


def retry(batch):
    registry_path = batch.get_out_dir() / "batch_jobs_registry.json"
    registry = batch.load_json(registry_path, [])
    if not registry or not all(row.get("harvested") for row in registry):
        raise ValueError("Submit and harvest all existing batches before retrying missing scores.")
    original_job_id = batch.make_local_job_id
    suffix = f"_retry{len(registry) + 1}"
    batch.make_local_job_id = lambda judge_id, part_idx: original_job_id(judge_id, part_idx) + suffix
    batch.prepare_and_submit_jobs()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--config", type=Path, default=JUDGE_CONFIG)
    parser.add_argument("--model", help="Override the configured judging model")
    parser.add_argument("--stage", choices=("inspect", "submit", "harvest", "retry", "summary"),
                        default="inspect")
    args = parser.parse_args()
    run = args.run.resolve()
    batch, summary = configure(run, args.config, args.model, args.stage == "inspect")
    records, expected = collect_records(batch)
    install_success_checkpoints(batch)

    if args.stage == "inspect":
        inspect(batch, records)
    elif args.stage == "submit":
        batch.prepare_and_submit_jobs()
    elif args.stage == "retry":
        retry(batch)
    elif args.stage == "harvest":
        batch.poll_and_harvest_jobs()
        registry = batch.load_json(batch.get_out_dir() / "batch_jobs_registry.json", [])
        if registry and all(row.get("harvested") for row in registry):
            batch.rebuild_summary()
            merge_metrics(batch, summary, records, expected)
    else:
        batch.rebuild_summary()
        merge_metrics(batch, summary, records, expected)


if __name__ == "__main__":
    main()

