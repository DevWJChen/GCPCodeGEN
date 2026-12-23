"""Prepare the English benchmark knowledge collections using GCPCodeGEN's upload modules."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
COLLECTIONS = {
    "operators": ("collection_operators", "operator_info.json", 157),
    "tasks": ("collection_tasks", "task_info_total.json", 93),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--kind", choices=("both", *COLLECTIONS), default="both")
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--check", action="store_true", help="Check local resources without service calls")
    parser.add_argument("--recreate", action="store_true", help="Recreate the explicitly configured collections")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("Batch size must be positive")
    selected = tuple(COLLECTIONS) if args.kind == "both" else (args.kind,)
    for kind in selected:
        _, name, expected = COLLECTIONS[kind]
        path = REPO / "data_json" / name
        records = json.loads(path.read_text(encoding="utf-8-sig"))
        if len(records) != expected:
            raise ValueError(f"{name}: expected {expected} records, found {len(records)}")
        print(f"{kind}: {len(records)} records")
    if args.check:
        return
    cfg = yaml.safe_load(args.config.resolve().read_text(encoding="utf8"))
    if not all(cfg["milvus"].get(COLLECTIONS[kind][0]) for kind in selected):
        parser.error("Set the collection names in the experiment configuration.")
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    for kind in selected:
        _, filename, _ = COLLECTIONS[kind]
        module = importlib.import_module(f"script.{kind}_upload2milvus")
        module.load_config = lambda _path: cfg
        sys.argv = [module.__file__, "--json", str(REPO / "data_json" / filename),
                    "--batch_size", str(args.batch_size)]
        if args.recreate:
            sys.argv.append("--recreate")
        module.main(ide_run=False)


if __name__ == "__main__":
    main()
