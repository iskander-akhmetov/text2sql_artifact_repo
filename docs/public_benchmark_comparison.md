# Comparison with Published Benchmarks

Generated: 2026-05-30

## Scope

This report compares the current workspace results with published benchmark numbers. The comparison is intentionally conservative: the primary BM25+E5 RAG mode is now run on the full available public splits, while several auxiliary prompt modes remain 50-example controls.

## Summary Table

| Dataset | Published reference point | Published metric | Our current result | Positioning |
|---|---:|---:|---:|---|
| Spider | Official Spider leaderboard, MiniSeek | Test EX 91.2 | Dev EX 75.3 after repair | Below current top leaderboard systems; public dev result is not hidden-test comparable |
| Spider | Official Spider leaderboard, DAIL-SQL + GPT-4 + self-consistency | Test EX 86.6 | Dev EX 75.3 after repair | Below this published reference point |
| PAUQ | PAUQ paper, RAT-SQL trained on RU+ENG and evaluated on PAUQ | EM 0.57, EX 0.53 | Dev EM 0.144, EX 0.505 | Lower than the published PAUQ baseline on the full dev run |
| KaggleDBQA | KaggleDBQA paper, RAT-SQL zero-shot | EM 13.56% | Full metadata EM 15.1% | Slightly above zero-shot RAT-SQL by EM, but without execution because raw DB files are unavailable |
| KaggleDBQA | KaggleDBQA paper, RAT-SQL + descriptions + adaptation + fine-tuning | EM 26.77% | Full metadata EM 15.1% | Below best published adapted setting |
| BIRD Mini-Dev | BIRD Mini-Dev leaderboard, GPT-4 SQLite | EX 47.80% | Official Mini-Dev EX 52.20 after repair | Above GPT-4 baseline numerically |
| BIRD Mini-Dev | BIRD Mini-Dev leaderboard, TA + GPT-4 SQLite | EX 58.00% | Official Mini-Dev EX 52.20 after repair | Below the TA + GPT-4 Mini-Dev reference |
| BIRD full | BIRD leaderboard, AskData + GPT-4o | Dev EX 77.64%, Test EX 81.95% | Not run on full dev/test | Our current sample is below current top leaderboard systems by design |
| Spider 2.0-Lite | Spider 2.0 paper/site reports GPT-4o at 10.1% and o1-preview at 17.1% on Spider 2.0 tasks | Success rate | Not run | Needs separate workflow/agentic evaluation |

## Interpretation

- The current system is not yet a leaderboard submission, but the primary BM25+E5 RAG mode is no longer a 50-example-only pilot.
- Spider and PAUQ full-dev Execution Accuracy is below the strongest published references, which narrows the article claim.
- KaggleDBQA remains limited because raw executable databases are not bundled in the official metadata release and only Exact Match can be computed at this stage.
- BIRD Mini-Dev is the strongest external comparison so far: official post-repair EX is above GPT-4 SQLite and below TA + GPT-4.
- Spider 2.0-Lite cannot be folded into the same single-query SQL experiment; it requires workflow-level setup and should be treated as a separate stress test.

## Sources Used

- Spider official leaderboard: https://yale-lily.github.io/spider
- PAUQ paper: https://aclanthology.org/2022.findings-emnlp.175/
- KaggleDBQA paper: https://aclanthology.org/2021.acl-long.176/
- BIRD official leaderboard: https://bird-bench.github.io/
- Spider 2.0 project page: https://spider2-sql.github.io/
