#!/usr/bin/env python
"""Statistical summaries for the public Text-to-SQL article artifacts.

This script is intentionally post-hoc: it reads cached per-example results and
does not call any model API.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPAIR_CSV = ROOT / "public_validation_repair_per_example.csv"
BIRD_OFFICIAL_JSON = ROOT / "public_bird_official_eval_results.json"
OUT_JSON = ROOT / "public_statistical_analysis_results.json"
OUT_MD = ROOT / "public_statistical_analysis_report.md"

BOOTSTRAP_ITERS = 10_000
SEED = 20260530


def as_bool(value: str) -> bool | None:
    value = (value or "").strip().lower()
    if value in {"true", "1", "yes"}:
        return True
    if value in {"false", "0", "no"}:
        return False
    return None


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def bootstrap_ci(values: list[float], alpha: float = 0.05) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    rng = random.Random(SEED)
    n = len(values)
    samples = []
    for _ in range(BOOTSTRAP_ITERS):
        samples.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    samples.sort()
    lo_idx = max(0, int((alpha / 2) * BOOTSTRAP_ITERS))
    hi_idx = min(BOOTSTRAP_ITERS - 1, int((1 - alpha / 2) * BOOTSTRAP_ITERS))
    return {"n": n, "mean": mean(values), "ci_low": samples[lo_idx], "ci_high": samples[hi_idx]}


def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> dict[str, float | int | None]:
    if n <= 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) / n) + (z * z / (4 * n * n))) / denom
    return {"n": n, "mean": p, "ci_low": max(0.0, center - margin), "ci_high": min(1.0, center + margin)}


def load_primary_rows() -> list[dict[str, str]]:
    with REPAIR_CSV.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r["mode"] == "rag_bm25_e5"]


def metric_vectors(rows: list[dict[str, str]]) -> dict[str, list[float]]:
    exact = [1.0 if as_bool(r.get("exact_match", "")) else 0.0 for r in rows]
    valid = [1.0 if as_bool(r.get("final_valid", "")) else 0.0 for r in rows]
    exec_rows = [r for r in rows if as_bool(r.get("execution_available", ""))]
    execution = [1.0 if as_bool(r.get("final_execution_match", "")) else 0.0 for r in exec_rows]
    return {"exact_match": exact, "valid_sql": valid, "execution_accuracy": execution}


def load_bird_official() -> dict[str, dict[str, float | int | None]]:
    if not BIRD_OFFICIAL_JSON.exists():
        return {}
    data = json.loads(BIRD_OFFICIAL_JSON.read_text(encoding="utf-8"))
    if isinstance(data, list):
        out = {}
        for row in data:
            label = "after_repair" if row.get("source") == "repair" else "before_repair"
            n = int(row.get("counts", {}).get("total", 0) or 0)
            acc = float(row.get("ex_percent", {}).get("total", 0.0) or 0.0) / 100.0
            out[label] = wilson_ci(round(acc * n), n)
        return out
    out = {}
    for key, label in [
        ("rag_bm25_e5_generation_pred_sql", "before_repair"),
        ("rag_bm25_e5_repair_final_sql", "after_repair"),
    ]:
        total = data.get(key, {}).get("official_execution_accuracy", {}).get("total", {})
        n = int(total.get("count", 0) or 0)
        acc = float(total.get("accuracy", 0.0) or 0.0) / 100.0
        out[label] = wilson_ci(round(acc * n), n)
    return out


def main() -> None:
    rows = load_primary_rows()
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["dataset"]].append(row)

    results: dict[str, object] = {
        "bootstrap_iterations": BOOTSTRAP_ITERS,
        "seed": SEED,
        "primary_mode": "rag_bm25_e5",
        "bootstrap_95_ci": {},
        "bird_official_wilson_95_ci": load_bird_official(),
        "mcnemar": {
            "full_primary_comparison": "not_available",
            "reason": (
                "The executable artifacts contain full-split BM25+E5 RAG but do not contain "
                "paired full-split Direct LLM/C1 predictions. McNemar is therefore not "
                "reported for the main claim."
            ),
        },
    }

    ci = {}
    for dataset, dataset_rows in sorted(grouped.items()):
        vectors = metric_vectors(dataset_rows)
        ci[dataset] = {metric: bootstrap_ci(values) for metric, values in vectors.items()}
    results["bootstrap_95_ci"] = ci

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Public Statistical Analysis",
        "",
        "This report adds 95% confidence intervals to cached public-result artifacts. It does not call any LLM API.",
        "",
        "## Bootstrap 95% confidence intervals for BM25+E5 RAG",
        "",
        "| Dataset | Metric | N | Mean | 95% CI |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for dataset, metrics in ci.items():
        for metric, stat in metrics.items():
            if stat["mean"] is None:
                val = ci_text = "N/A"
            else:
                val = f"{stat['mean']:.3f}"
                ci_text = f"[{stat['ci_low']:.3f}, {stat['ci_high']:.3f}]"
            lines.append(f"| {dataset} | {metric} | {stat['n']} | {val} | {ci_text} |")

    lines += [
        "",
        "## Official BIRD Mini-Dev Wilson intervals",
        "",
        "The current official BIRD wrapper stores aggregate official execution accuracy, not per-example official decisions. "
        "For that reason this section reports Wilson binomial intervals instead of bootstrap intervals.",
        "",
        "| Condition | N | Official EX | 95% CI |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, stat in results["bird_official_wilson_95_ci"].items():
        if stat["mean"] is None:
            lines.append(f"| {label} | 0 | N/A | N/A |")
        else:
            lines.append(f"| {label} | {stat['n']} | {stat['mean']:.3f} | [{stat['ci_low']:.3f}, {stat['ci_high']:.3f}] |")

    lines += [
        "",
        "## Paired tests",
        "",
        "McNemar testing is not reported for the main full-split claim because the cached artifacts do not include paired full-split Direct LLM/C1 predictions. The 50-example controls are treated as exploratory controls, not as the statistical basis for the main article claim.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
