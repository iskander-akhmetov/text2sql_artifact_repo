#!/usr/bin/env python
"""Deterministic PAUQ error analysis for cached BM25+E5 RAG outputs."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPAIR_CSV = ROOT / "public_validation_repair_per_example.csv"
EMBED_CSV = ROOT / "public_embedding_retrieval_per_example.csv"
OUT_CSV = ROOT / "public_pauq_error_analysis_per_example.csv"
OUT_JSON = ROOT / "public_pauq_error_analysis_results.json"
OUT_MD = ROOT / "public_pauq_error_analysis_report.md"

SQL_KEYWORDS = {
    "select", "from", "where", "join", "on", "and", "or", "group", "by", "order",
    "having", "limit", "count", "sum", "avg", "min", "max", "as", "distinct",
    "desc", "asc", "in", "not", "like", "between", "union", "intersect", "except",
    "case", "when", "then", "else", "end", "is", "null",
}

AGG_TOKENS = {"count", "sum", "avg", "min", "max", "group by", "order by", "having", "limit"}


def as_bool(value: str) -> bool | None:
    value = (value or "").strip().lower()
    if value in {"true", "1", "yes"}:
        return True
    if value in {"false", "0", "no"}:
        return False
    return None


def normalize_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", (sql or "").lower()).strip()


def sql_identifiers(sql: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", normalize_sql(sql))
    return {t for t in tokens if t not in SQL_KEYWORDS and not t.isdigit()}


def sql_literals(sql: str) -> set[str]:
    return {m.group(1).lower() for m in re.finditer(r"'([^']*)'", sql or "")}


def table_names_from_sql(sql: str) -> set[str]:
    names = set()
    pattern = r"\b(?:from|join)\s+([a-zA-Z_][a-zA-Z0-9_]*)"
    for match in re.finditer(pattern, normalize_sql(sql)):
        names.add(match.group(1))
    return names


def agg_signature(sql: str) -> set[str]:
    s = normalize_sql(sql)
    return {token for token in AGG_TOKENS if token in s}


def load_retrieval() -> dict[str, set[str]]:
    retrieval = {}
    if not EMBED_CSV.exists():
        return retrieval
    with EMBED_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == "pauq" and row["method"] == "bm25_e5_hybrid":
                retrieval[row["id"]] = {x for x in row.get("retrieved_tables_at_10", "").split(";") if x}
    return retrieval


def classify(row: dict[str, str], retrieved_tables: set[str]) -> str:
    if not as_bool(row.get("final_valid", "")):
        return "invalid_sql"

    gold_sql = row.get("gold_sql", "")
    final_sql = row.get("final_sql", "")
    gold_tables = table_names_from_sql(gold_sql)
    final_tables = table_names_from_sql(final_sql)

    if gold_tables and retrieved_tables and not gold_tables.issubset(retrieved_tables):
        return "retrieval_miss"

    gold_ids = sql_identifiers(gold_sql)
    final_ids = sql_identifiers(final_sql)
    important_missing = (gold_tables - final_tables) or (gold_ids - final_ids)
    if important_missing:
        return "wrong_table_or_column"

    if agg_signature(gold_sql) != agg_signature(final_sql):
        return "aggregation_group_order_error"

    if sql_literals(gold_sql) != sql_literals(final_sql):
        return "value_or_language_mismatch"

    return "executable_semantic_mismatch"


def truncate(text: str, limit: int = 180) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def main() -> None:
    retrieval = load_retrieval()
    rows = []
    with REPAIR_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == "pauq" and row["mode"] == "rag_bm25_e5":
                rows.append(row)

    executable_rows = [r for r in rows if as_bool(r.get("execution_available", ""))]
    failed = []
    for row in executable_rows:
        if as_bool(row.get("final_execution_match", "")):
            continue
        category = classify(row, retrieval.get(row["id"], set()))
        failed.append({
            "id": row["id"],
            "db_id": row["db_id"],
            "category": category,
            "question": row["question"],
            "gold_sql": row["gold_sql"],
            "final_sql": row["final_sql"],
            "final_valid": row["final_valid"],
        })

    counts = Counter(r["category"] for r in failed)
    by_db = defaultdict(Counter)
    for row in failed:
        by_db[row["db_id"]][row["category"]] += 1

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "db_id", "category", "question", "gold_sql", "final_sql", "final_valid"])
        writer.writeheader()
        writer.writerows(failed)

    total = len(executable_rows)
    failed_n = len(failed)
    results = {
        "dataset": "pauq",
        "mode": "rag_bm25_e5",
        "total_examples": len(rows),
        "execution_examples": total,
        "failed_examples": failed_n,
        "execution_accuracy": (total - failed_n) / total if total else None,
        "category_counts": dict(counts),
        "category_rates_over_failures": {k: v / failed_n for k, v in counts.items()} if failed_n else {},
        "category_rates_over_all": {k: v / total for k, v in counts.items()} if total else {},
        "top_database_category_counts": {db: dict(counter) for db, counter in sorted(by_db.items())[:20]},
    }
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# PAUQ Error Analysis",
        "",
        "This deterministic analysis categorizes failed BM25+E5 RAG predictions on the PAUQ public dev split. It reads cached predictions only and does not call the model API.",
        "",
        f"Total examples: {len(rows)}. Executable examples: {total}. Failed final executions: {failed_n}. Final EX over executable examples: {results['execution_accuracy']:.3f}.",
        "",
        "| Error category | Count | Share of failures | Share of all examples |",
        "| --- | ---: | ---: | ---: |",
    ]
    for category, count in counts.most_common():
        lines.append(f"| {category} | {count} | {count / failed_n:.3f} | {count / total:.3f} |")

    lines += [
        "",
        "## Representative examples",
        "",
        "| Category | ID | DB | Gold SQL | Final SQL |",
        "| --- | --- | --- | --- | --- |",
    ]
    seen = set()
    for row in failed:
        if row["category"] in seen:
            continue
        seen.add(row["category"])
        lines.append(
            f"| {row['category']} | {row['id']} | {row['db_id']} | "
            f"`{truncate(row['gold_sql'], 120)}` | `{truncate(row['final_sql'], 120)}` |"
        )

    lines += [
        "",
        "The categories are deterministic heuristics, not manual labels. Questions are omitted from the compact Markdown report because the source PAUQ CSV cached in this workspace contains mojibake for several Cyrillic fields; full raw fields remain in the per-example CSV artifact.",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
