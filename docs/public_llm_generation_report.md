# Public LLM Generation Experiment Report

Created at: 2026-05-30 02:33:37
Model: `openai/gpt-oss-120b`
Temperature: 0.0

| Dataset | Mode | N | Valid SQL | Exact Match | Execution Accuracy | Execution N | Avg latency, sec |
|---|---|---:|---:|---:|---:|---:|---:|
| bird | full_schema | 50 | 0.920 | 0.020 | 0.596 | 47 | 17.20 |
| bird | rag_bm25_e5 | 500 | 0.930 | 0.030 | 0.484 | 486 | 3.38 |
| bird | rag_e5 | 50 | 0.920 | 0.020 | 0.574 | 47 | 3.40 |
| bird | rag_tfidf | 50 | 0.840 | 0.040 | 0.553 | 47 | 15.59 |
| kaggledbqa | full_schema | 50 | 0.840 | 0.120 | N/A | 0 | 11.79 |
| kaggledbqa | rag_bm25_e5 | 185 | 1.000 | 0.151 | N/A | 0 | 2.19 |
| kaggledbqa | rag_e5 | 50 | 1.000 | 0.140 | N/A | 0 | 1.93 |
| kaggledbqa | rag_tfidf | 50 | 0.760 | 0.100 | N/A | 0 | 10.28 |
| pauq | full_schema | 50 | 1.000 | 0.300 | 0.640 | 50 | 3.26 |
| pauq | rag_bm25_e5 | 1076 | 0.987 | 0.144 | 0.505 | 1066 | 2.21 |
| pauq | rag_e5 | 50 | 1.000 | 0.260 | 0.600 | 50 | 1.71 |
| pauq | rag_tfidf | 50 | 1.000 | 0.300 | 0.620 | 50 | 2.08 |
| spider | full_schema | 50 | 1.000 | 0.260 | 0.840 | 50 | 1.82 |
| spider | rag_bm25_e5 | 1034 | 0.984 | 0.179 | 0.750 | 1024 | 2.07 |
| spider | rag_e5 | 50 | 1.000 | 0.280 | 0.840 | 50 | 1.94 |
| spider | rag_tfidf | 50 | 1.000 | 0.240 | 0.840 | 50 | 1.86 |

Notes:

- Execution Accuracy is computed only when the corresponding local SQLite database is available.
- KaggleDBQA raw databases are not bundled in the public repository, so this script reports generation and Exact Match for KaggleDBQA unless databases are added separately.
- Prompts and generated SQL are saved in the CSV/JSON artifacts for audit and error analysis.
