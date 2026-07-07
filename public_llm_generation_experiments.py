#!/usr/bin/env python
"""Run public Text-to-SQL generation experiments with a provider-hosted LLM.

The script uses only public datasets stored under docs/Article/public_data.
It evaluates SQL generation on small configurable samples by default, caches
per-example outputs, and reports Exact Match, Valid SQL Rate, and Execution
Accuracy where local SQLite databases are available.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
import urllib3
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import public_embedding_retrieval_experiments as emb


ARTICLE_DIR = Path(__file__).resolve().parent
DATA_DIR = ARTICLE_DIR / "public_data"
OUT_JSON = ARTICLE_DIR / "public_llm_generation_results.json"
OUT_CSV = ARTICLE_DIR / "public_llm_generation_per_example.csv"
OUT_MD = ARTICLE_DIR / "public_llm_generation_report.md"

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


@dataclass
class Schema:
    db_id: str
    table_names: list[str]
    column_names: list[tuple[int, str]]
    foreign_keys: list[tuple[int, int]]


@dataclass
class Example:
    dataset: str
    ex_id: str
    db_id: str
    question: str
    gold_sql: str
    evidence: str = ""


def load_env() -> dict[str, str]:
    env = dict(os.environ)
    path = ARTICLE_DIR / ".env"
    if path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_schema(raw: dict[str, Any]) -> Schema:
    tables = raw.get("table_names_original") or raw.get("table_names") or []
    columns_raw = raw.get("column_names_original") or raw.get("column_names") or []
    columns: list[tuple[int, str]] = []
    for entry in columns_raw:
        if isinstance(entry, list) and len(entry) == 2:
            columns.append((int(entry[0]), str(entry[1])))
    fks: list[tuple[int, int]] = []
    for fk in raw.get("foreign_keys", []) or []:
        if isinstance(fk, list) and len(fk) == 2:
            fks.append((int(fk[0]), int(fk[1])))
    return Schema(str(raw["db_id"]), [str(t) for t in tables], columns, fks)


def load_spider(limit: int) -> tuple[list[Example], dict[str, Schema]]:
    examples = load_json(DATA_DIR / "spider" / "dev.json")[:limit]
    schemas = {s.db_id: s for s in [parse_schema(x) for x in load_json(DATA_DIR / "spider" / "tables.json")]}
    return [
        Example("spider", f"spider-dev-{i:04d}", row["db_id"], row["question"], row["query"])
        for i, row in enumerate(examples)
    ], schemas


def load_pauq(limit: int) -> tuple[list[Example], dict[str, Schema]]:
    examples = load_json(DATA_DIR / "pauq" / "pauq_dev.json")[:limit]
    schemas = {s.db_id: s for s in [parse_schema(x) for x in load_json(DATA_DIR / "spider" / "tables.json")]}
    out = []
    for i, row in enumerate(examples):
        out.append(
            Example(
                "pauq",
                f"pauq-dev-{i:04d}",
                row["db_id"],
                row.get("question", {}).get("ru") or row.get("question", {}).get("en") or "",
                row.get("query", {}).get("en") or row.get("query", {}).get("ru") or "",
            )
        )
    return out, schemas


def load_bird(limit: int) -> tuple[list[Example], dict[str, Schema]]:
    root = DATA_DIR / "bird" / "minidev"
    examples_path = next(root.rglob("mini_dev_sqlite.json"))
    tables_path = next(root.rglob("dev_tables.json"))
    examples = load_json(examples_path)[:limit]
    schemas = {s.db_id: s for s in [parse_schema(x) for x in load_json(tables_path)]}
    out = [
        Example("bird", f"bird-{i:04d}-{row['question_id']}", row["db_id"], row["question"], row["SQL"], row.get("evidence", ""))
        for i, row in enumerate(examples)
    ]
    return out, schemas


def load_kaggledbqa(limit: int) -> tuple[list[Example], dict[str, Schema]]:
    schemas = {s.db_id: s for s in [parse_schema(x) for x in load_json(DATA_DIR / "kaggledbqa" / "KaggleDBQA_tables.json")]}
    out: list[Example] = []
    for fp in sorted((DATA_DIR / "kaggledbqa" / "examples").glob("*_test.json")):
        db_id = fp.name.replace("_test.json", "")
        for j, row in enumerate(load_json(fp)):
            out.append(Example("kaggledbqa", f"{db_id}-test-{j:03d}", db_id, row.get("question", ""), row.get("query") or ""))
    return out[:limit], schemas


def schema_chunks(schema: Schema) -> list[tuple[str, str]]:
    by_table: dict[int, list[str]] = {i: [] for i in range(len(schema.table_names))}
    for table_idx, col in schema.column_names:
        if table_idx >= 0 and table_idx < len(schema.table_names) and col != "*":
            by_table[table_idx].append(col)
    chunks = []
    for i, table in enumerate(schema.table_names):
        cols = ", ".join(by_table.get(i, []))
        chunks.append((table, f"TABLE {table}({cols})"))
    return chunks


def schema_text(
    schema: Schema,
    question: str,
    mode: str,
    top_k: int,
    env: dict[str, str] | None = None,
    embedding_model: str | None = None,
    embedding_cache: dict[str, list[float]] | None = None,
) -> str:
    chunks = schema_chunks(schema)
    if mode == "rag_tfidf" and len(chunks) > top_k:
        docs = [text for _, text in chunks]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        mat = vec.fit_transform(docs + [question])
        scores = cosine_similarity(mat[-1], mat[:-1]).ravel()
        keep = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:top_k]
        chunks = [chunks[i] for i in keep]
    elif mode in {"rag_e5", "rag_bm25_e5"} and len(chunks) > top_k:
        if env is None or embedding_model is None or embedding_cache is None:
            raise ValueError("E5 RAG mode requires env, embedding_model, and embedding_cache")
        # Ensure vectors exist; the cache usually comes from the full retrieval experiment.
        texts = [text for _, text in chunks] + [question]
        emb.embed_texts(env, embedding_model, texts, embedding_cache, batch_size=64)
        schema_as_base = Schema(schema.db_id, schema.table_names, schema.column_names, schema.foreign_keys)
        if mode == "rag_e5":
            selected = emb.dense_rank_from_vectors(question, schema_as_base, embedding_model, embedding_cache, top_k)
        else:
            selected = emb.hybrid_bm25_e5_rank(question, schema_as_base, embedding_model, embedding_cache, top_k)
        selected_set = {name.lower() for name in selected}
        chunks = [chunk for chunk in chunks if chunk[0].lower() in selected_set]
    return "\n".join(text for _, text in chunks)


def db_path(dataset: str, db_id: str) -> Path | None:
    roots = {
        "spider": DATA_DIR / "spider" / "official",
        "pauq": DATA_DIR / "pauq" / "databases",
        "bird": DATA_DIR / "bird" / "minidev",
    }
    root = roots.get(dataset)
    if not root or not root.exists():
        return None
    matches = [p for p in root.rglob(f"{db_id}.sqlite") if "__MACOSX" not in str(p)]
    return matches[0] if matches else None


def extract_sql(text: str) -> str:
    text = text.strip()
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, re.I | re.S)
    if fenced:
        text = fenced.group(1).strip()
    text = re.sub(r"^\s*SQL\s*:\s*", "", text, flags=re.I).strip()
    if ";" in text:
        text = text.split(";")[0] + ";"
    return text.strip()


def normalize_sql(sql: str) -> str:
    sql = extract_sql(sql).rstrip(";")
    sql = re.sub(r"\s+", " ", sql)
    sql = re.sub(r"\s*([(),=<>+\-*/])\s*", r"\1", sql)
    return sql.lower().strip()


def execute_sql(path: Path, sql: str, timeout_steps: int = 5_000_000) -> tuple[bool, list[tuple[Any, ...]] | None, str]:
    if not path:
        return False, None, "missing_database"
    try:
        con = sqlite3.connect(str(path), timeout=5)
        con.create_function("IIF", 3, lambda cond, a, b: a if cond else b)
        con.set_progress_handler(lambda: 1, timeout_steps)
        cur = con.execute(extract_sql(sql))
        rows = cur.fetchall()
        con.close()
        return True, rows, ""
    except Exception as exc:
        return False, None, str(exc)[:300]


def comparable_rows(rows: list[tuple[Any, ...]] | None) -> list[str]:
    return sorted(repr(tuple("" if v is None else v for v in row)) for row in (rows or []))


def together_chat(env: dict[str, str], model: str, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> tuple[str, float, str]:
    base = env.get("TOGETHER_BASE_URL", "https://api.together.xyz/v1").rstrip("/")
    key = env.get("TOGETHER_API_KEY", "")
    verify_ssl = env.get("TOGETHER_VERIFY_SSL", "false").lower() in {"1", "true", "yes"}
    started = time.time()
    try:
        resp = requests.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens},
            timeout=180,
            verify=verify_ssl,
        )
    except Exception as exc:
        return "", time.time() - started, str(exc)[:500]
    latency = time.time() - started
    if not resp.ok:
        return "", latency, f"HTTP {resp.status_code}: {resp.text[:500]}"
    data = resp.json()
    return data["choices"][0]["message"]["content"], latency, ""


def make_prompt(
    ex: Example,
    schema: Schema,
    mode: str,
    top_k: int,
    env: dict[str, str] | None = None,
    embedding_model: str | None = None,
    embedding_cache: dict[str, list[float]] | None = None,
) -> list[dict[str, str]]:
    schema_part = schema_text(schema, ex.question, mode, top_k, env, embedding_model, embedding_cache)
    evidence = f"\nEvidence: {ex.evidence}" if ex.evidence else ""
    return [
        {
            "role": "system",
            "content": "You generate SQLite SQL for Text-to-SQL benchmarks. Return only one executable SQL query. Do not explain.",
        },
        {
            "role": "user",
            "content": f"Database id: {ex.db_id}\nSchema:\n{schema_part}\nQuestion: {ex.question}{evidence}\nSQL:",
        },
    ]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    groups = sorted({(r["dataset"], r["mode"]) for r in rows})
    for dataset, mode in groups:
        part = [r for r in rows if r["dataset"] == dataset and r["mode"] == mode]
        executable = [r for r in part if r["execution_available"]]
        summary[f"{dataset}:{mode}"] = {
            "dataset": dataset,
            "mode": mode,
            "n": len(part),
            "generated_rate": sum(bool(r["pred_sql"]) for r in part) / len(part),
            "valid_sql_rate": sum(bool(r["pred_valid"]) for r in part) / len(part),
            "exact_match": sum(bool(r["exact_match"]) for r in part) / len(part),
            "execution_accuracy": (sum(bool(r["execution_match"]) for r in executable) / len(executable)) if executable else None,
            "execution_n": len(executable),
            "avg_latency_sec": sum(float(r["latency_sec"]) for r in part) / len(part),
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
        "# Public LLM Generation Experiment Report",
        "",
        f"Created at: {payload['created_at']}",
        f"Model: `{payload['model']}`",
        f"Temperature: {payload['temperature']}",
        "",
        "| Dataset | Mode | N | Valid SQL | Exact Match | Execution Accuracy | Execution N | Avg latency, sec |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in payload["summary"].values():
        ex = "N/A" if s["execution_accuracy"] is None else f"{s['execution_accuracy']:.3f}"
        lines.append(
            f"| {s['dataset']} | {s['mode']} | {s['n']} | {s['valid_sql_rate']:.3f} | "
            f"{s['exact_match']:.3f} | {ex} | {s['execution_n']} | {s['avg_latency_sec']:.2f} |"
        )
    lines += [
        "",
        "Notes:",
        "",
        "- Execution Accuracy is computed only when the corresponding local SQLite database is available.",
        "- KaggleDBQA raw databases are not bundled in the public repository, so this script reports generation and Exact Match for KaggleDBQA unless databases are added separately.",
        "- Prompts and generated SQL are saved in the CSV/JSON artifacts for audit and error analysis.",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-spider", type=int, default=10)
    parser.add_argument("--limit-pauq", type=int, default=10)
    parser.add_argument("--limit-bird", type=int, default=10)
    parser.add_argument("--limit-kaggle", type=int, default=10)
    parser.add_argument("--modes", default="full_schema,rag_tfidf")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--model-env", default="TOGETHER_SQL_MODEL_FAST")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    env = load_env()
    key = env.get("TOGETHER_API_KEY", "")
    if not key:
        raise SystemExit("TOGETHER_API_KEY is empty in docs/Article/.env or environment.")
    model = env.get(args.model_env) or env.get("TOGETHER_SQL_MODEL") or ""
    if not model:
        raise SystemExit(f"{args.model_env} and TOGETHER_SQL_MODEL are empty.")
    temperature = float(env.get("TOGETHER_TEMPERATURE", "0") or 0)
    max_tokens = int(env.get("TOGETHER_MAX_TOKENS", "1024") or 1024)
    embedding_model = env.get("TOGETHER_EMBEDDING_MODEL", "intfloat/multilingual-e5-large-instruct")
    embedding_cache = emb.load_cache()

    datasets: list[tuple[list[Example], dict[str, Schema]]] = []
    if args.limit_spider:
        datasets.append(load_spider(args.limit_spider))
    if args.limit_pauq:
        datasets.append(load_pauq(args.limit_pauq))
    if args.limit_bird:
        datasets.append(load_bird(args.limit_bird))
    if args.limit_kaggle:
        datasets.append(load_kaggledbqa(args.limit_kaggle))

    cached: dict[str, dict[str, Any]] = {}
    if args.resume and OUT_JSON.exists():
        old = load_json(OUT_JSON)
        cached = {f"{r['dataset']}|{r['id']}|{r['mode']}": r for r in old.get("rows", [])}

    rows: list[dict[str, Any]] = list(cached.values())
    active_keys: set[str] = set()
    for examples, _ in datasets:
        for ex in examples:
            for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
                active_keys.add(f"{ex.dataset}|{ex.ex_id}|{mode}")
    for examples, schemas in datasets:
        for ex in examples:
            schema = schemas.get(ex.db_id)
            if not schema:
                continue
            for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
                cache_key = f"{ex.dataset}|{ex.ex_id}|{mode}"
                if cache_key in cached:
                    continue
                messages = make_prompt(ex, schema, mode, args.top_k, env, embedding_model, embedding_cache)
                raw, latency, api_error = together_chat(env, model, messages, temperature, max_tokens)
                pred = extract_sql(raw) if raw else ""
                db = db_path(ex.dataset, ex.db_id)
                gold_ok, gold_rows, gold_error = execute_sql(db, ex.gold_sql) if db else (False, None, "missing_database")
                pred_ok, pred_rows, pred_error = execute_sql(db, pred) if db and pred else (False, None, "missing_database_or_sql")
                execution_available = bool(db and gold_ok)
                row = {
                    "dataset": ex.dataset,
                    "id": ex.ex_id,
                    "db_id": ex.db_id,
                    "mode": mode,
                    "question": ex.question,
                    "evidence": ex.evidence,
                    "gold_sql": ex.gold_sql,
                    "pred_sql": pred,
                    "exact_match": normalize_sql(pred) == normalize_sql(ex.gold_sql) if pred else False,
                    "execution_available": execution_available,
                    "pred_valid": pred_ok if db else bool(pred and pred.lower().lstrip().startswith(("select", "with"))),
                    "execution_match": comparable_rows(pred_rows) == comparable_rows(gold_rows) if execution_available and pred_ok else False,
                    "latency_sec": round(latency, 3),
                    "api_error": api_error,
                    "gold_error": gold_error,
                    "pred_error": pred_error,
                }
                rows.append(row)
                write_outputs(
                    {
                        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "model": model,
                        "temperature": temperature,
                        "args": vars(args),
                        "summary": summarize(rows),
                        "rows": rows,
                    },
                    rows,
                )

    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model,
        "temperature": temperature,
        "args": vars(args),
        "summary": summarize(rows),
        "rows": rows,
    }
    write_outputs(payload, rows)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
