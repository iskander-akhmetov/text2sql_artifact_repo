# Public E5 Embedding Retrieval Report

Created at: 2026-05-29 23:17:34
Embedding model: `intfloat/multilingual-e5-large-instruct`

| Dataset | Method | Examples | Avg tables | Table R@3 | Table R@5 | Table R@10 | Table P@3 | Column R@3 | Column R@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bird | bm25_e5_hybrid | 500 | 7.3 | 0.824 | 0.928 | 0.999 | 0.547 | 0.900 | 1.000 |
| bird | e5_dense | 500 | 7.3 | 0.792 | 0.907 | 0.999 | 0.527 | 0.877 | 1.000 |
| kaggledbqa | bm25_e5_hybrid | 185 | 2.2 | 0.995 | 1.000 | 1.000 | 0.706 | 0.997 | 1.000 |
| kaggledbqa | e5_dense | 185 | 2.2 | 0.995 | 1.000 | 1.000 | 0.706 | 0.997 | 1.000 |
| pauq | bm25_e5_hybrid | 1076 | 4.5 | 0.976 | 0.997 | 1.000 | 0.498 | 0.983 | 1.000 |
| pauq | e5_dense | 1076 | 4.5 | 0.977 | 0.997 | 1.000 | 0.499 | 0.984 | 1.000 |
| spider | bm25_e5_hybrid | 1034 | 4.5 | 0.986 | 0.998 | 1.000 | 0.508 | 0.990 | 1.000 |
| spider | e5_dense | 1034 | 4.5 | 0.986 | 0.997 | 1.000 | 0.508 | 0.993 | 1.000 |
