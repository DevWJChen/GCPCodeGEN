"""Run the existing GCPCodeGEN benchmark pipeline with the shared verifier."""
import argparse
from dataclasses import asdict
from functools import wraps
import json
import os
from pathlib import Path
import sys

from Single_Agent.local_pipeline import verify_automatically
from checkpoints import completed, read, save

ROOT = Path(__file__).resolve().parent
RAG = ROOT.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--repairs", type=int, default=3)
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--sdk", type=Path)
    p.add_argument("--config", type=Path, required=True)
    args = p.parse_args()
    case = json.loads(args.case.read_text("utf-8"))
    args.out = args.out.resolve()
    args.registry = args.registry.resolve()
    args.sdk = args.sdk.resolve() if args.sdk else None
    args.config = args.config.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(RAG))
    os.chdir(RAG)
    from src.tools.config import load_config
    from src.core.pipeline_state import PipelineState, KnowledgeDoc
    from src.paper_benchmarks import main_auto_oge_coder as original
    cfg = load_config(str(args.config))
    # Use the same generation model and connection as the agent approaches.
    local = cfg["llm_predata"]
    cfg["llm"] = dict(cfg["llm"], provider="openai_compatible", model=args.model,
                      api_key=local["api_key"], base_url=local["base_url"],
                      temperature=0.2, timeout_s=300)
    cfg.setdefault("controller", {})["max_iters"] = args.repairs
    cfg["modules"] = dict.fromkeys(("intent", "retrieval_data", "retrieval_knowledge",
                                    "codegen", "code_verify"), True)

    # Reuse all GCPCodeGEN stages. Only align the model settings and verifier.
    client = original.ChatLLMClient
    def make_client(**kwargs):
        return client(**kwargs, enable_thinking=False)
    original.ChatLLMClient = make_client
    attempts = []

    def resume_initial_stage(module, name):
        original_run = module.run
        first = True

        @wraps(original_run)
        def run(state, *positional, **kwargs):
            nonlocal first
            if not first:
                return original_run(state, *positional, **kwargs)
            first = False
            path = args.out / "stages" / (name + ".json")
            if not path.exists():
                result = original_run(state, *positional, **kwargs)
                save(path, asdict(result))
                return result
            print("Resume:", name, flush=True)
            snapshot = read(path)
            snapshot["data_docs"] = [KnowledgeDoc(**doc) for doc in snapshot["data_docs"]]
            snapshot["knowledge_docs"] = {
                kind: [KnowledgeDoc(**doc) for doc in docs]
                for kind, docs in snapshot["knowledge_docs"].items()
            }
            return PipelineState(**snapshot)
        module.run = run

    # Save the four original initial stages; ReAct retains its existing control flow.
    for name in ("intent", "retrieval_data", "retrieval_knowledge", "codegen"):
        resume_initial_stage(getattr(original, name), name)

    def run_verify(state, timeout_s=30):
        code = state.code or ""
        folder = args.out / f"attempt_{len(attempts)}"
        folder.mkdir(exist_ok=True)
        script_path = folder / "generated.py"
        verification = folder / "verification.json"
        if script_path.exists() and script_path.read_text("utf8") != code and verification.exists():
            verification.unlink()
        script_path.write_text(code, encoding="utf8")
        record = completed(verification, lambda: verify_automatically(code, registry=args.registry, timeout_s=timeout_s, sdk=args.sdk))
        raw = record["result"]
        attempts.append(record)
        state.trace.setdefault("verify", {}).update(record["trace"].get("verify", {}))
        state.verify_ok = raw["executability_ok"]
        report = dict(raw["verify_report"])
        if raw["verify_ok"] and not state.verify_ok:
            report.update(ok=False, stage="dag", err_message="No DAG emitted.")
        state.verify_report = json.dumps(report, ensure_ascii=False)
        return state
    original.code_verify.run = run_verify
    state = original.run_oge_coder(user_query=case["description"],
                                   query_lang=case.get("lang") or "en", cfg=cfg,
                                   data_info=case.get("data_ref") or "")
    code = state.code or ""
    if not attempts:
        raise RuntimeError("Pipeline returned without any verification")
    last = attempts[-1]["result"]
    result = dict(last, code=code, max_fix_num=state.max_fix_num,
                  has_modules=state.has_modules)
    # Store only the evaluation-facing final state and trace. Do not save credentials.
    final = {"result": result, "pipeline_state": {"code": code, "trace": state.trace},
             "status": "passed" if last["executability_ok"] else "failed_verification"}
    save(args.out / "final.json", final)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

