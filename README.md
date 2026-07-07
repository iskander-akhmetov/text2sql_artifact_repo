# Text-to-SQL Reliability Artifact for PVLDB

This repository contains the public experimental artifact for the TKDE/PVLDB Text-to-SQL reliability study. It includes code, cached outputs, per-example CSVs, figures, and reports for the public benchmark suite used in the paper:

- Spider dev
- PAUQ / Spider-RU dev
- KaggleDBQA metadata examples
- BIRD Mini-Dev SQLite

No private Credit Register data, schema names, SQL examples, API keys, or logs are included.

## Artifact Claims

The artifact supports these claims from the paper:

1. BM25+E5 retrieval improves schema grounding most clearly on PAUQ and BIRD Mini-Dev.
2. The primary BM25+E5 RAG generation run covers the full available public splits used in the paper.
3. Validation and repair improve Valid SQL Rate and improve BIRD Mini-Dev execution accuracy.
4. The BIRD Mini-Dev result is reproducible with the official evaluator outputs included under `bird_official_eval/`.
5. Statistical confidence intervals can be recomputed from cached per-example artifacts without any model API call.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `download_public_datasets.py` | Downloads public datasets into `public_data/`. |
| `public_benchmark_experiments.py` | Lexical retrieval baselines: BM25, TF-IDF, local hybrid. |
| `public_embedding_retrieval_experiments.py` | E5 dense retrieval and BM25+E5 hybrid retrieval. |
| `public_llm_generation_experiments.py` | Provider-hosted LLM SQL generation experiments. |
| `public_validation_repair_ablation.py` | Validation and repair post-processing over generated SQL. |
| `public_bird_official_eval.py` | Wrapper around the official BIRD Mini-Dev evaluator. |
| `public_statistical_analysis.py` | Bootstrap and Wilson interval post-analysis. |
| `public_pauq_error_analysis.py` | PAUQ error categorization over cached results. |
| `*_results.json`, `*_per_example.csv` | Cached result artifacts used by the paper. |
| `docs/` | Human-readable generated reports and reproducibility notes. |
| `figures/` | Paper figures generated from the cached results. |
| `bird_official_eval/` | BIRD official evaluator input/output files. |
| `public_data/dataset_manifest.json` | Manifest from the dataset download run. |

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The cached post-analysis can be checked without API keys or downloading databases:

```bash
python public_statistical_analysis.py
python public_pauq_error_analysis.py
python generate_public_benchmark_figures.py
```

## Reproducing From Public Data

Copy `.env.example` to `.env` and set `TOGETHER_API_KEY` only if you want to rerun embedding or SQL-generation experiments.

Download public datasets:

```bash
python download_public_datasets.py
```

Run retrieval experiments:

```bash
python public_benchmark_experiments.py
python public_embedding_retrieval_experiments.py --embedding-model intfloat/multilingual-e5-large-instruct
```

Run the primary generation configuration:

```bash
python public_llm_generation_experiments.py --modes rag_bm25_e5 --top-k 8 --resume
python public_validation_repair_ablation.py
```

Run statistical post-analysis:

```bash
python public_statistical_analysis.py
```

## Cached Main Results

The checked-in cached artifacts report:

| Dataset | Primary condition | N | Main reported metric |
| --- | --- | ---: | --- |
| Spider dev | BM25+E5 RAG after repair | 1,034 | local EX 0.753 |
| PAUQ / Spider-RU dev | BM25+E5 RAG after repair | 1,076 | local EX 0.505 |
| KaggleDBQA | BM25+E5 RAG | 185 | EM 0.151, no EX |
| BIRD Mini-Dev | BM25+E5 RAG after repair | 500 | official EX 52.20% |

KaggleDBQA execution accuracy is intentionally not reported because the public GitHub release contains metadata and SQL examples but does not bundle the raw executable databases.

## External Data And Licensing

This repo does not vendor full third-party datasets. Use `download_public_datasets.py` and the upstream licenses/terms for Spider, PAUQ, KaggleDBQA, BIRD, and Spider 2.0-Lite. Downloaded data is ignored by Git except for `public_data/dataset_manifest.json`.

## Expected Hardware

Cached analysis runs on a laptop CPU. Full generation and embedding reruns require network access and a provider API key. BIRD/Spider/PAUQ execution also requires the downloaded SQLite database packages.

