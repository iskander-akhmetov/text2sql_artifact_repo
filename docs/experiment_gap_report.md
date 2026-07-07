# Experiment Coverage Against Text2SQL Article Plan v2

Generated: 2026-05-28

## Important Scope Change

Credit Register data cannot be used for article experiments. All final experiments must be moved to public Text-to-SQL benchmarks. Credit Register can remain only as private motivation for the architecture, without data, SQL examples, schema names, or benchmark numbers.

Recommended public benchmark stack:

- **PAUQ / Spider-RU** for Russian-language Text-to-SQL.
- **BIRD** for realistic large-database and knowledge-augmented evaluation.
- **KaggleDBQA** for small but realistic schemas from Kaggle.
- **Spider** for canonical academic comparability.
- **Spider 2.0-Lite** as optional enterprise workflow stress test.

## Completed in This Workspace

| Planned item | Status | Artifact |
|---|---|---|
| Fixed article workspace | Done | `docs/Article/README.md` |
| Extract plan from DOCX | Done | `Text2SQL_Article_Plan_v2_extracted.txt` |
| Public dataset strategy | Done | `public_datasets_experiment_plan.md` |
| Legacy private pilot from current V3 questions | Done but not publishable | `article_experiments.py`, `pilot_experiment_results.json` |
| Component-wise SQL metrics on private pilot | Done but not publishable | `pilot_experiment_report.md`, CSV files |
| Complexity and category breakdown on private pilot | Done but not publishable | `pilot_experiment_by_complexity.csv`, `pilot_experiment_by_category.csv` |
| Retrieval table coverage on private pilot | Done but not publishable | recall@10 and precision@10 in `pilot_experiment_results.json` |
| Draft article | Done as draft | `Text2SQL_article_draft.md` |
| Public Spider/PAUQ/KaggleDBQA dataset download | Done | `public_benchmark_experiments.py`, `public_data/` |
| Public dataset package download for BIRD Mini-Dev and Spider 2.0-Lite metadata | Done | `download_public_datasets.py`, `public_dataset_download_report.md`, `public_data/` |
| Public schema retrieval experiment | Done | `public_benchmark_retrieval_results.json`, `public_benchmark_retrieval_per_example.csv`, `public_benchmark_experiment_report.md` |
| Public retrieval results integrated into article | Done | `Text2SQL_article_draft.md` section 6 |
| `openai/gpt-oss-120b` SQL generation sample | Done | `public_llm_generation_results.json`, `public_llm_generation_per_example.csv`, `public_llm_generation_report.md` |
| LLM generation figure | Done | `figures/llm_generation_metrics.png` |
| Comparison with published benchmarks | Done as positioning table | `public_benchmark_comparison.md`, `Text2SQL_article_draft.md` Table 14 |
| `intfloat/multilingual-e5-large-instruct` embedding retrieval | Done | `public_embedding_retrieval_results.json`, `public_embedding_retrieval_per_example.csv`, `public_embedding_retrieval_report.md` |
| Validation and repair ablation | Done | `public_validation_repair_results.json`, `public_validation_repair_per_example.csv`, `public_validation_repair_report.md` |

## Current Private Pilot Results

The current experiment uses the 20-question V3 subset and generated SQL from the existing offline V3 report. These numbers must not be used as article results if Credit Register data is disallowed. They can be used internally to validate the harness only.

| Metric | Value |
|---|---:|
| Questions | 20 |
| SQL generation rate | 1.000 |
| Exact Match | 0.000 |
| Valid SQL Rate, basic | 1.000 |
| Tables Jaccard | 0.958 |
| Columns Jaccard | 0.833 |
| Where Jaccard | 0.922 |
| Aggregations Jaccard | 0.900 |
| Group By Jaccard | 0.950 |
| Retrieval table recall@10 | 1.000 |
| Retrieval table precision@10 | 0.060 |

## Completed Public Retrieval Experiment

The first publishable public-data experiment has been run. It evaluates schema retrieval and schema grounding, not LLM SQL generation.

| Dataset | Examples | Schemas | Best Table R@3 | Best Column R@3 | Notes |
|---|---:|---:|---:|---:|---|
| Spider dev | 1,034 | 166 | 0.985 | 0.989 | TF-IDF/hybrid outperform BM25 at top-3 |
| PAUQ dev | 1,076 | 166 | 0.772 | 0.818 | Russian questions make schema linking harder |
| KaggleDBQA test files | 185 | 8 | 0.992 | 0.995 | Small schemas make R@5/R@10 saturated |

The result should be cited as evidence for RQ1 only: schema retrieval and grounding. It should not be presented as Text-to-SQL execution accuracy.

## Completed Public LLM Generation Experiments

After the API key became available, SQL generation was run with `openai/gpt-oss-120b`, temperature 0. BM25+E5 RAG is the primary full-split configuration; the other prompt modes remain 50-example controls.

| Dataset | Mode | N | Valid SQL | Exact Match | Execution Accuracy | Execution N |
|---|---|---:|---:|---:|---:|---:|
| Spider | full schema | 50 | 1.000 | 0.260 | 0.840 | 50 |
| Spider | RAG BM25+E5 | 1034 | 0.984 | 0.179 | 0.750 | 1024 |
| Spider | RAG E5 | 50 | 1.000 | 0.280 | 0.840 | 50 |
| Spider | RAG TF-IDF | 50 | 1.000 | 0.240 | 0.840 | 50 |
| PAUQ | full schema | 50 | 1.000 | 0.300 | 0.640 | 50 |
| PAUQ | RAG BM25+E5 | 1076 | 0.987 | 0.144 | 0.505 | 1066 |
| PAUQ | RAG E5 | 50 | 1.000 | 0.260 | 0.600 | 50 |
| PAUQ | RAG TF-IDF | 50 | 1.000 | 0.300 | 0.620 | 50 |
| KaggleDBQA | full schema | 50 | 0.840 | 0.120 | N/A | 0 |
| KaggleDBQA | RAG BM25+E5 | 185 | 1.000 | 0.151 | N/A | 0 |
| KaggleDBQA | RAG E5 | 50 | 1.000 | 0.140 | N/A | 0 |
| KaggleDBQA | RAG TF-IDF | 50 | 0.760 | 0.100 | N/A | 0 |
| BIRD Mini-Dev | full schema | 50 | 0.920 | 0.020 | 0.596 | 47 |
| BIRD Mini-Dev | RAG BM25+E5 | 500 | 0.930 | 0.030 | 0.484 local / 0.506 official | 486 local / 500 official |
| BIRD Mini-Dev | RAG E5 | 50 | 0.920 | 0.020 | 0.574 | 47 |
| BIRD Mini-Dev | RAG TF-IDF | 50 | 0.840 | 0.040 | 0.553 | 47 |

The primary BM25+E5 results can be used as full public-split evidence for Spider dev, PAUQ dev, KaggleDBQA metadata examples, and BIRD Mini-Dev. BIRD also has official Mini-Dev EX: 50.60 before repair and 52.20 after repair. KaggleDBQA still lacks Execution Accuracy because raw databases are not bundled in the official metadata release.

## Remaining Incomplete Work

These items require artifacts or infrastructure not available in the current repository snapshot.

| Planned item | Blocker | Required next action |
|---|---|---|
| KaggleDBQA Execution Accuracy | Official GitHub metadata release does not include raw executable databases | Add raw Kaggle databases manually or replace with an executable realistic-schema benchmark |
| Baseline B: LLM + full/large DDL context | Done on 50 examples per dataset | Scale only if the article needs a full non-primary prompt-mode comparison |
| Baseline C: RAG without QueryIntent/validation | Done on 50 examples per dataset with TF-IDF and E5, and full with BM25+E5 | Scale only if the article needs all modes at full size |
| Ablations: -BM25, -graph, -validator, -repair | Some toggles exist, but not exposed in one article harness | Add experiment config matrix |
| Statistical testing | Needs larger N and paired execution outcomes | Bootstrap CI and McNemar after final public runs |
| Russian-specific generation evaluation | PAUQ Russian-direct generation sample is done; translate-then-SQL mode is not | Add translate-then-SQL mode and compare against Russian direct mode |

## Recommendation

Do not use Credit Register pilot results in the final article. For a journal submission, rerun the same evaluation idea on public datasets after adding:

1. Public benchmark adapters for PAUQ, Spider, KaggleDBQA, and BIRD.
2. `run_matrix.yaml` with baselines and ablations.
3. SQLite/BIRD execution evaluators.
4. A dataset-independent schema retrieval layer.
5. Bootstrap confidence intervals for all primary outcomes.

Minimum publishable first run:

- PAUQ: Russian-language core result.
- Spider dev: canonical academic baseline.
- KaggleDBQA: realistic schema stress.
- BIRD dev sample or full dev: realistic execution-oriented result.
