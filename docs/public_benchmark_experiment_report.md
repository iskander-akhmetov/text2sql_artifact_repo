# Public Benchmark Experiment Report

Created at: 2026-05-30 02:46:08
Runtime: 14.22 seconds

## Scope

This report contains real retrieval/schema-grounding experiments on public Text-to-SQL datasets. It does not use private Credit Register data.

This retrieval run covers RQ1: whether hybrid schema retrieval improves table and column grounding. A separate `openai/gpt-oss-120b` SQL generation sample is available in `public_llm_generation_report.md`.

## Public Data Loaded

| Dataset | Examples | Schemas | Source |
|---|---:|---:|---|
| spider | 1034 | 166 | https://raw.githubusercontent.com/taoyds/spider/master/evaluation_examples/examples/dev.json |
| pauq | 1076 | 166 | https://raw.githubusercontent.com/ai-spiderweb/pauq/main/dataset/pauq_dev.json |
| kaggledbqa | 185 | 8 | https://github.com/Chia-Hsuan-Lee/KaggleDBQA |
| bird | 500 | 11 | BIRD Mini-Dev SQLite package |

## Retrieval Results

| Dataset | Method | Examples | Avg tables | Table R@3 | Table R@5 | Table R@10 | Table P@3 | Table P@10 | Column R@3 | Column R@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bird | bm25 | 500 | 7.3 | 0.692 | 0.827 | 0.984 | 0.450 | 0.347 | 0.777 | 0.996 |
| bird | tfidf | 500 | 7.3 | 0.821 | 0.909 | 0.995 | 0.545 | 0.349 | 0.889 | 0.998 |
| bird | hybrid | 500 | 7.3 | 0.823 | 0.911 | 0.995 | 0.548 | 0.351 | 0.891 | 0.997 |
| kaggledbqa | bm25 | 185 | 2.2 | 0.943 | 1.000 | 1.000 | 0.683 | 0.681 | 0.964 | 1.000 |
| kaggledbqa | tfidf | 185 | 2.2 | 0.992 | 1.000 | 1.000 | 0.705 | 0.681 | 0.995 | 1.000 |
| kaggledbqa | hybrid | 185 | 2.2 | 0.989 | 1.000 | 1.000 | 0.705 | 0.681 | 0.994 | 1.000 |
| pauq | bm25 | 1076 | 4.5 | 0.745 | 0.861 | 0.996 | 0.376 | 0.396 | 0.803 | 1.000 |
| pauq | tfidf | 1076 | 4.5 | 0.772 | 0.872 | 1.000 | 0.393 | 0.396 | 0.818 | 0.999 |
| pauq | hybrid | 1076 | 4.5 | 0.772 | 0.872 | 0.992 | 0.393 | 0.396 | 0.818 | 0.994 |
| spider | bm25 | 1034 | 4.5 | 0.873 | 0.933 | 0.996 | 0.443 | 0.399 | 0.912 | 1.000 |
| spider | tfidf | 1034 | 4.5 | 0.984 | 0.995 | 1.000 | 0.507 | 0.399 | 0.989 | 1.000 |
| spider | hybrid | 1034 | 4.5 | 0.985 | 0.995 | 1.000 | 0.507 | 0.400 | 0.988 | 1.000 |

## Interpretation

- BM25 is a lexical baseline and is expected to perform well when question words overlap with table or column names.
- TF-IDF char n-gram retrieval is a local dense-lite baseline that captures partial lexical similarity without external embeddings.
- Hybrid retrieval combines BM25, TF-IDF, and schema graph expansion. It is optimized for recall, so precision may decrease when graph expansion adds neighboring tables.
- These results should be cited as retrieval-grounding experiments, not as full Text-to-SQL generation accuracy.

## Follow-Up Work

- BM25+E5 generation has been scaled to full Spider dev, PAUQ dev, KaggleDBQA metadata examples, and BIRD Mini-Dev in `public_llm_generation_report.md`.
- Official BIRD Mini-Dev evaluation is available in `public_bird_official_eval_report.md`.
- KaggleDBQA execution remains unavailable unless raw Kaggle database files are added separately.
