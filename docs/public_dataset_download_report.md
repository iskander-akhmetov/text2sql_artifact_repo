# Public Dataset Download Report

All files are stored under `docs/Article/public_data/`.

| Dataset | Status | Dev/examples | Schemas | SQLite files |
|---|---|---:|---:|---:|
| spider | ready_with_databases | 1034 | 166 | 744 |
| pauq | ready_with_databases | 1076 |  | 166 |
| kaggledbqa | ready_metadata | 544 |  |  |
| bird | ready_minidev | 500 | 11 | 11 |
| spider2_lite | ready_metadata | 260 |  |  |

Notes:

- `ready_metadata` means question/schema metadata is downloaded and usable for retrieval experiments.
- `ready_with_databases` means metadata plus SQLite database files are available.
- `ready_minidev` means the BIRD Mini-Dev package was downloaded and extracted.
- KaggleDBQA raw databases are not bundled in the GitHub repository; source Kaggle links are saved in `DATASETS.md`.
- Spider 2.0-Lite metadata is downloaded; full execution can require external warehouse resources.
