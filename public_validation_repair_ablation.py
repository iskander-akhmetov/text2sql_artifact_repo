#!/usr/bin/env python
"""Apply repair ablation to generated public Text-to-SQL outputs."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import public_llm_generation_experiments as gen


ARTICLE_DIR = Path(__file__).resolve().parent
IN_CSV = ARTICLE_DIR / "public_llm_generation_per_example.csv"
OUT_JSON = ARTICLE_DIR / "public_validation_repair_results.json"
OUT_CSV = ARTICLE_DIR / "public_validation_repair_per_example.csv"
OUT_MD = ARTICLE_DIR / "public_validation_repair_report.md"


def load_rows() -> list[dict[str, Any]]:
    with IN_CSV.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def schema_lookup() -> dict[tuple[str, str], gen.Schema]:
    out: dict[tuple[str, str], gen.Schema] = {}
    for dataset, loader in [
        ("spider", lambda: gen.load_spider(10_000)),
        ("pauq", lambda: gen.load_pauq(10_000)),
        ("bird", lambda: gen.load_bird(10_000)),
        ("kaggledbqa", lambda: gen.load_kaggledbqa(10_000)),
    ]:
        _, schemas = loader()
        for db_id, schema in schemas.items():
            out[(dataset, db_id)] = schema
    return out


def schema_text(schema: gen.Schema) -> str:
    return gen.schema_text(schema, "", "full_schema", top_k=1000)


def repair_prompt(row: dict[str, Any], schema: gen.Schema) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "Repair SQLite SQL for Text-to-SQL evaluation. Return only one executable SQL query. Do not explain.",
        },
        {
            "role": "user",
            "content": (
                f"Database id: {row['db_id']}\n"
                f"Schema:\n{schema_text(schema)}\n"
                f"Question: {row['question']}\n"
                f"Gold SQL is not shown. Repair only the candidate.\n"
                f"Candidate SQL:\n{row['pred_sql']}\n"
                f"Execution error:\n{row['pred_error']}\n"
                "Repaired SQL:"
            ),
        },
    ]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    groups = sorted({(r["dataset"], r["mode"]) for r in rows})
    for dataset, mode in groups:
        part = [r for r in rows if r["dataset"] == dataset and r["mode"] == mode]
        executable = [r for r in part if r["execution_available"] == "True" or r["execution_available"] is True]
        summary[f"{dataset}:{mode}"] = {
            "dataset": dataset,
            "mode": mode,
            "n": len(part),
            "repaired_n": sum(r.get("repair_attempted") in {"True", True} for r in part),
            "valid_before": sum(r.get("pred_valid") in {"True", True} for r in part) / len(part),
            "valid_after": sum(r.get("final_valid") in {"True", True} for r in part) / len(part),
            "execution_before": (sum(r.get("execution_match") in {"True", True} for r in executable) / len(executable)) if executable else None,
            "execution_after": (sum(r.get("final_execution_match") in {"True", True} for r in executable) / len(executable)) if executable else None,
            "execution_n": len(executable),
        }
    return summary


def write_outputs(payload: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    lines = [
        "# Public Validation and Repair Ablation Report",
        "",
        f"Created at: {payload['created_at']}",
        f"Repair model: `{payload['model']}`",
        "",
        "| Dataset | Mode | N | Repaired | Valid before | Valid after | EX before | EX after | Execution N |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in payload["summary"].values():
        before_ex = "N/A" if s["execution_before"] is None else f"{s['execution_before']:.3f}"
        after_ex = "N/A" if s["execution_after"] is None else f"{s['execution_after']:.3f}"
        lines.append(
            f"| {s['dataset']} | {s['mode']} | {s['n']} | {s['repaired_n']} | "
            f"{s['valid_before']:.3f} | {s['valid_after']:.3f} | {before_ex} | {after_ex} | {s['execution_n']} |"
        )
    lines += [
        "",
        "Notes:",
        "",
        "- Repair is attempted only for rows with local execution available and invalid predicted SQL.",
        "- This ablation measures whether repair improves syntactic/execution validity; it does not repair semantically valid but wrong SQL.",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    env = gen.load_env()
    model = env.get("TOGETHER_SQL_MODEL_FAST") or env.get("TOGETHER_SQL_MODEL")
    temperature = float(env.get("TOGETHER_TEMPERATURE", "0") or 0)
    max_tokens = int(env.get("TOGETHER_MAX_TOKENS", "1024") or 1024)
    schemas = schema_lookup()
    rows = load_rows()
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        final_sql = row["pred_sql"]
        final_valid = row["pred_valid"] == "True"
        final_execution_match = row["execution_match"] == "True"
        repair_attempted = False
        repair_error = ""
        repaired_sql = ""
        if row["execution_available"] == "True" and row["pred_valid"] != "True":
            schema = schemas.get((row["dataset"], row["db_id"]))
            db = gen.db_path(row["dataset"], row["db_id"])
            if schema and db:
                repair_attempted = True
                raw, _, api_error = gen.together_chat(env, model, repair_prompt(row, schema), temperature, max_tokens)
                repair_error = api_error
                repaired_sql = gen.extract_sql(raw) if raw else ""
                if repaired_sql:
                    ok, pred_rows, pred_error = gen.execute_sql(db, repaired_sql)
                    gold_ok, gold_rows, _ = gen.execute_sql(db, row["gold_sql"])
                    final_sql = repaired_sql
                    final_valid = ok
                    final_execution_match = bool(ok and gold_ok and gen.comparable_rows(pred_rows) == gen.comparable_rows(gold_rows))
                    if pred_error:
                        repair_error = pred_error
        row = dict(row)
        row.update(
            {
                "repair_attempted": repair_attempted,
                "repaired_sql": repaired_sql,
                "repair_error": repair_error,
                "final_sql": final_sql,
                "final_valid": final_valid,
                "final_execution_match": final_execution_match,
            }
        )
        out_rows.append(row)
        payload = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "summary": summarize(out_rows)}
        write_outputs(payload, out_rows)
    payload = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "summary": summarize(out_rows)}
    write_outputs(payload, out_rows)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
