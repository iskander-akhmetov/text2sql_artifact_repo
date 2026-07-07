# Public Statistical Analysis

This report adds 95% confidence intervals to cached public-result artifacts. It does not call any LLM API.

## Bootstrap 95% confidence intervals for BM25+E5 RAG

| Dataset | Metric | N | Mean | 95% CI |
| --- | ---: | ---: | ---: | ---: |
| bird | exact_match | 500 | 0.030 | [0.016, 0.046] |
| bird | valid_sql | 500 | 0.974 | [0.960, 0.986] |
| bird | execution_accuracy | 486 | 0.504 | [0.459, 0.547] |
| kaggledbqa | exact_match | 185 | 0.151 | [0.103, 0.205] |
| kaggledbqa | valid_sql | 185 | 1.000 | [1.000, 1.000] |
| kaggledbqa | execution_accuracy | 0 | N/A | N/A |
| pauq | exact_match | 1076 | 0.144 | [0.124, 0.165] |
| pauq | valid_sql | 1076 | 0.993 | [0.987, 0.997] |
| pauq | execution_accuracy | 1066 | 0.505 | [0.474, 0.536] |
| spider | exact_match | 1034 | 0.179 | [0.157, 0.202] |
| spider | valid_sql | 1034 | 0.988 | [0.982, 0.994] |
| spider | execution_accuracy | 1024 | 0.753 | [0.727, 0.779] |

## Official BIRD Mini-Dev Wilson intervals

The current official BIRD wrapper stores aggregate official execution accuracy, not per-example official decisions. For that reason this section reports Wilson binomial intervals instead of bootstrap intervals.

| Condition | N | Official EX | 95% CI |
| --- | ---: | ---: | ---: |
| after_repair | 500 | 0.522 | [0.478, 0.565] |
| before_repair | 500 | 0.506 | [0.462, 0.550] |

## Paired tests

McNemar testing is not reported for the main full-split claim because the cached artifacts do not include paired full-split Direct LLM/C1 predictions. The 50-example controls are treated as exploratory controls, not as the statistical basis for the main article claim.
