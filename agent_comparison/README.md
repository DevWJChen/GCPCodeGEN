# Supplementary Agent Comparison

This directory contains the supplementary evaluation of GCPCodeGEN against single-agent and hierarchical multi-agent approaches adapted to the Open Geospatial Engine (OGE). The adaptations take [GeoCogent](https://doi.org/10.1080/13658816.2025.2549460) and [GeoAgent](https://doi.org/10.1080/13658816.2026.2624784) as methodological references. The original source distributions are linked below and can be downloaded from the authors’ Figshare releases.

The three methods use the repository's 147-task English benchmark, OGE SDK 2.1.3, the same programming conventions and DAG verification, and up to three repair attempts. The agent approaches acquire platform knowledge through independent web search and retrieval (up to 15 combined calls per task). GCPCodeGEN uses its original knowledge retrieval and generation pipeline.

## Setup

Use Python 3.12. From this directory, install the repository dependencies and create a local configuration from the provided template.

```bash
python -m pip install -r ../requirements.txt
python -m pip install --no-deps ../oge-2.1.3-py3-none-any.whl
```

Download the upstream GeoCogent source dependency before running Single-Agent:

```bash
python -m prepare_upstream
```

GeoAgent's original source is optional reference material and can also be downloaded using the same utility:

```bash
python -m prepare_upstream --method geoagent
```

If downloading manually, obtain Code.zip from the GeoCogent Figshare release and extract its Code directory into Single_Agent/upstream, so the adapter can access Code/app.py and Code/memory.py. Both local upstream directories are excluded from version control.

Copy config.template.yaml to config.yaml and fill in your own connection settings. The llm_predata section configures the shared OpenAI-compatible generation service; llm_official.api_key enables the independent DeepSeek search API. To run GCPCodeGEN, also configure the embedding service, data retrieval service, and your Milvus collections. The optional judge section configures the semantic evaluation Batch API.

Prepare the English knowledge collections using the existing GCPCodeGEN upload modules, if needed:

```bash
python -m prepare_knowledge --check
python -m prepare_knowledge
```

## Run the comparison

```bash
python -m experimental --run benchmarks_results/supplementary --all --check
python -m experimental --run benchmarks_results/supplementary --all --model deepseek-v4.1-flash --workers 8 --repairs 3 --budget 15
python -m evaluate_results --run benchmarks_results/supplementary
```

Use --cases T0016 T0062 to run a small subset or --methods Single_Agent Multi_Agent to select methods. Repeating a run command resumes saved cases. Structural metrics, including first-attempt DAG verification (Debugging@0) and final verifiable executability, are calculated from the saved results.

For optional semantic correctness evaluation, configure the Batch API (the paper comparison used Qwen3.8-Max), then perform the following stages. Inspection is local; submission incurs API usage.

```bash
python -m evaluate_correctness --run benchmarks_results/supplementary --stage inspect
python -m evaluate_correctness --run benchmarks_results/supplementary --stage submit
python -m evaluate_correctness --run benchmarks_results/supplementary --stage harvest
```

Use --stage retry for missing judgments after harvesting the submitted batches. The semantic evaluation outputs are stored in correctness_judgements within the run directory.

## Upstream references

- GeoCogent: [article](https://doi.org/10.1080/13658816.2025.2549460), [Figshare v4 source materials](https://doi.org/10.6084/m9.figshare.28078871.v4), in Single_Agent/upstream. The adaptation reads the upstream prompt templates and uses its document memory component.
- GeoAgent: [article](https://doi.org/10.1080/13658816.2026.2624784), [Figshare v1 source materials](https://doi.org/10.6084/m9.figshare.29145008.v1), in Multi_Agent/upstream. The adaptation implements the Planner, Manager, Coder, and CodeReviewer coordination roles.

The upstream releases are downloaded directly from their original distribution locations and remain local to the user. API keys, model identifiers, and service connection fields in the comparison configuration template are blank.
