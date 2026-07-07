# Artifact Evaluation Notes

## Scope

This artifact is designed for reproducibility of the public experiments in the paper. It is not a leaderboard submission and does not claim state-of-the-art Text-to-SQL performance.

## Badges Targeted

- Available: GitHub repository with code, cached results, and documentation.
- Reusable: scripts accept local public datasets and write transparent JSON/CSV outputs.
- Reproducible: cached per-example artifacts support recomputing reports, figures, and confidence intervals.

## Minimal Evaluation

The minimal evaluator path does not require API keys:

```bash
pip install -r requirements.txt
python public_statistical_analysis.py
python public_pauq_error_analysis.py
python generate_public_benchmark_figures.py
```

Expected outputs are refreshed in-place:

- `public_statistical_analysis_results.json`
- `public_statistical_analysis_report.md`
- `public_pauq_error_analysis_results.json`
- `public_pauq_error_analysis_report.md`
- `figures/*.png`

## Full Evaluation

Full reruns require:

- public dataset downloads via `python download_public_datasets.py`
- a Together-compatible API key in `.env`
- the official BIRD Mini-Dev evaluator package when rerunning official BIRD evaluation

The repository includes official BIRD input/output files already used for the paper in `bird_official_eval/`.

## Known Limitations

- KaggleDBQA raw executable databases are not bundled upstream, so this artifact reports EM and validity for KaggleDBQA but not EX.
- Full-split generation is cached for the primary BM25+E5 RAG condition. Full-schema, TF-IDF RAG, and E5-only modes are exploratory controls.
- API-backed reruns may vary if provider model endpoints change after the recorded run.
