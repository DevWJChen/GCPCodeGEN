"""Use the original GCPCodeGEN structural evaluator and aggregate the agent comparison."""
import argparse
import csv
import importlib.util
import math
from pathlib import Path
import sys
from collections import Counter

from experimental import RAG, DATA, METHODS, read, write


def load_script(name):
    path = RAG / "src/paper_benchmarks" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def exact_pruned_matching(matrix):
    """Same lexicographic optimum as exhaustive DAG matching, with safe upper bounds."""
    m, n = len(matrix), len(matrix[0])
    transposed = m > n
    rows = list(zip(*matrix)) if transposed else matrix
    k, width = len(rows), len(rows[0])
    ranked = [sorted(range(width), key=lambda j: row[j][2], reverse=True) for row in rows]
    best_sim = -1.0
    best_v = best_e = 0.0
    best_columns = []
    chosen = []

    def search(i, used, sim, v, e):
        nonlocal best_sim, best_v, best_e, best_columns
        if i == k:
            if sim > best_sim:
                best_sim, best_v, best_e = sim, v, e
                best_columns = chosen.copy()
            return

        # Each remaining row's best available score is an upper bound even
        # without requiring all choices to be distinct. Sum in the original
        # exhaustive loop's order to preserve floating-point comparisons.
        upper = sim
        for row_index in range(i, k):
            for j in ranked[row_index]:
                if not used & (1 << j):
                    upper += rows[row_index][j][2]
                    break
        if upper <= best_sim:
            return

        for j in range(width):
            bit = 1 << j
            if used & bit:
                continue
            f1_v, f1_e, weight = rows[i][j]
            chosen.append(j)
            search(i + 1, used | bit, sim + weight, v + f1_v, e + f1_e)
            chosen.pop()

    search(0, 0, 0.0, 0.0, 0.0)
    pairs = [(j, i, *matrix[j][i]) if transposed else (i, j, *matrix[i][j])
             for i, j in enumerate(best_columns)]
    return best_sim / width, best_v / width, best_e / width, pairs


def accelerate_matching(evaluation):
    original = evaluation.best_dag_matching

    def matching(pred_graphs, gold_graphs, w_edge=evaluation.EDGE_WEIGHT,
                 brute_force_limit=evaluation.BRUTE_FORCE_MATCH_LIMIT):
        m, n = len(pred_graphs), len(gold_graphs)
        k = min(m, n)
        if not k or k > brute_force_limit or math.perm(max(m, n), k) <= 100_000:
            return original(pred_graphs, gold_graphs, w_edge, brute_force_limit)
        matrix = [[evaluation.dag_pair_scores(p, g, w_edge=w_edge)
                   for g in gold_graphs] for p in pred_graphs]
        return exact_pruned_matching(matrix)

    evaluation.best_dag_matching = matching

def difficulty_name(value):
    labels = {"\u7b80\u5355": "easy", "\u4e2d\u7b49": "moderate",
              "\u56f0\u96be": "hard", "medium": "moderate"}
    key = str(value).strip().lower()
    return labels.get(key, key)


def initial_verification(run, method, case_id):
    record = read(run / method / f"{case_id}.json")
    result = record["result"]
    if "first_executability_ok" in result:
        return result["first_executability_ok"] is True
    # Support records produced before the first-verification field was added.
    detail = Path(record["details"])
    if not detail.is_absolute():
        detail = run / detail
    return read(detail / "attempt_0" / "verification.json")["result"]["executability_ok"] is True


def evaluate(run, partial=False):
    settings = read(run / "settings.json")
    expected = set(settings["case_ids"])
    for method in METHODS:
        index = run / method / "index.json"
        actual = {x["case_id"] for x in read(index)["items"]} if index.exists() else set()
        if actual != expected and not partial:
            raise ValueError(f"{method}: completed {len(actual)} of {len(expected)} cases")
    evaluation = load_script("evaluate_results_with_difficulty")
    evaluation.RUN_DIR = run
    evaluation.EXPERIMENTS = list(METHODS)
    evaluation.BENCHMARK_META_PATH = Path(settings.get('dataset', str(DATA)))
    evaluation.EXPORT_DOT = False
    accelerate_matching(evaluation)
    evaluation.main()

    summary = load_script("summary_all_results_with_difficulty")
    with (run / "metrics_by_case.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["first_executability_ok"] = initial_verification(run, row["experiment"], row["case_id"])
    if rows:
        with (run / "metrics_by_case.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def aggregate(subset, name):
        grouped = []
        for method in METHODS:
            original = [r for r in subset if r["experiment"] == method]
            if not original:
                continue
            # The original aggregation function has a fixed OURS/woIU/woKR/IOP list.
            # Map one method at a time to its supported name, then restore the actual name.
            mapped = [dict(r, experiment="OURS") for r in original]
            item = summary.aggregate_rows_to_summary(mapped, name)["experiments"][0]
            item["experiment"] = method
            item["debugging@0"] = sum(r["first_executability_ok"] for r in original) / len(original)
            item["structural_metric_counts"] = {
                k: sum(r[k] not in ("", "-1", "-1.0") for r in original)
                for k in ("NMR", "EMR", "TS")
            }
            grouped.append(item)
        return {"difficulty": name, "experiments": grouped}

    result = {"run_dir": str(run), "overall": aggregate(rows, "overall"),
              "by_difficulty": {d: aggregate([r for r in rows if difficulty_name(r["difficulty"]) == d], d)
                                for d in ("easy", "moderate", "hard")}, "partial": partial}
    write(run / "metrics_summary_by_difficulty.json", result)
    original_summary = read(run / "metrics_summary.json")
    first_metrics = {item["experiment"]: item["debugging@0"] for item in result["overall"]["experiments"]}
    for item in original_summary["experiments"]:
        method = item["experiment"]
        if method in first_metrics:
            item["debugging@0"] = first_metrics[method]
            item["difficulty_counts"] = dict(Counter(difficulty_name(r["difficulty"]) for r in rows if r["experiment"] == method))
    write(run / "metrics_summary.json", original_summary)
    print("Saved:", run / "metrics_summary_by_difficulty.json")
    for item in result["overall"]["experiments"]:
        print(item)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--allow-partial", action="store_true")
    args = p.parse_args()
    evaluate(args.run.resolve(), args.allow_partial)


if __name__ == "__main__":
    main()
