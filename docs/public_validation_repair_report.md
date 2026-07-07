# Public Validation and Repair Ablation Report

Created at: 2026-05-30 02:39:15
Repair model: `openai/gpt-oss-120b`

| Dataset | Mode | N | Repaired | Valid before | Valid after | EX before | EX after | Execution N |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bird | full_schema | 50 | 2 | 0.920 | 0.960 | 0.596 | 0.617 | 47 |
| bird | rag_bm25_e5 | 500 | 28 | 0.930 | 0.974 | 0.484 | 0.504 | 486 |
| bird | rag_e5 | 50 | 1 | 0.920 | 0.920 | 0.574 | 0.574 | 47 |
| bird | rag_tfidf | 50 | 5 | 0.840 | 0.920 | 0.553 | 0.617 | 47 |
| kaggledbqa | full_schema | 50 | 0 | 0.840 | 0.840 | N/A | N/A | 0 |
| kaggledbqa | rag_bm25_e5 | 185 | 0 | 1.000 | 1.000 | N/A | N/A | 0 |
| kaggledbqa | rag_e5 | 50 | 0 | 1.000 | 1.000 | N/A | N/A | 0 |
| kaggledbqa | rag_tfidf | 50 | 0 | 0.760 | 0.760 | N/A | N/A | 0 |
| pauq | full_schema | 50 | 0 | 1.000 | 1.000 | 0.640 | 0.640 | 50 |
| pauq | rag_bm25_e5 | 1076 | 7 | 0.987 | 0.993 | 0.505 | 0.505 | 1066 |
| pauq | rag_e5 | 50 | 0 | 1.000 | 1.000 | 0.600 | 0.600 | 50 |
| pauq | rag_tfidf | 50 | 0 | 1.000 | 1.000 | 0.620 | 0.620 | 50 |
| spider | full_schema | 50 | 0 | 1.000 | 1.000 | 0.840 | 0.840 | 50 |
| spider | rag_bm25_e5 | 1034 | 8 | 0.984 | 0.988 | 0.750 | 0.753 | 1024 |
| spider | rag_e5 | 50 | 0 | 1.000 | 1.000 | 0.840 | 0.840 | 50 |
| spider | rag_tfidf | 50 | 0 | 1.000 | 1.000 | 0.840 | 0.840 | 50 |

Notes:

- Repair is attempted only for rows with local execution available and invalid predicted SQL.
- This ablation measures whether repair improves syntactic/execution validity; it does not repair semantically valid but wrong SQL.
