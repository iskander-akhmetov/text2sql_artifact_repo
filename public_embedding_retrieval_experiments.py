#!/usr/bin/env python
"""Run E5 embedding and BM25+E5 retrieval on public Text-to-SQL datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
import urllib3

import public_benchmark_experiments as base


ARTICLE_DIR = Path(__file__).resolve().parent
CACHE_PATH = ARTICLE_DIR / "public_embedding_cache.json"
OUT_JSON = ARTICLE_DIR / "public_embedding_retrieval_results.json"
OUT_CSV = ARTICLE_DIR / "public_embedding_retrieval_per_example.csv"
OUT_MD = ARTICLE_DIR / "public_embedding_retrieval_report.md"

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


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


def cache_key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()


def load_cache() -> dict[str, list[float]]:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: dict[str, list[float]]) -> None:
    CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")


def embed_texts(env: dict[str, str], model: str, texts: list[str], cache: dict[str, list[float]], batch_size: int) -> list[list[float]]:
    base_url = env.get("TOGETHER_BASE_URL", "https://api.together.xyz/v1").rstrip("/")
    key = env.get("TOGETHER_API_KEY", "")
    verify_ssl = env.get("TOGETHER_VERIFY_SSL", "false").lower() in {"1", "true", "yes"}
    out: list[list[float] | None] = [None] * len(texts)
    missing: list[tuple[int, str, str]] = []
    for i, text in enumerate(texts):
        ck = cache_key(model, text)
        if ck in cache:
            out[i] = cache[ck]
        else:
            missing.append((i, ck, text))
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
        resp = requests.post(
            f"{base_url}/embeddings",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": model, "input": [x[2] for x in batch]},
            timeout=180,
            verify=verify_ssl,
        )
        if not resp.ok:
            raise RuntimeError(f"Embedding API error {resp.status_code}: {resp.text[:500]}")
        data = resp.json()["data"]
        for item, (idx, ck, _) in zip(data, batch):
            emb = item["embedding"]
            cache[ck] = emb
            out[idx] = emb
        save_cache(cache)
    return [x for x in out if x is not None]


def dense_rank(question: str, schema: base.Schema, env: dict[str, str], model: str, cache: dict[str, list[float]], batch_size: int, k: int) -> list[str]:
    chunks = base.schema_chunks(schema)
    docs = [c["text"] for c in chunks]
    vectors = embed_texts(env, model, docs + [question], cache, batch_size)
    return dense_rank_from_vectors(question, schema, model, cache, k)


def normalized(values: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    low = float(arr.min()) if len(arr) else 0.0
    high = float(arr.max()) if len(arr) else 0.0
    if high - low < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - low) / (high - low)


def dense_scores_from_vectors(question: str, schema: base.Schema, model: str, cache: dict[str, list[float]]) -> np.ndarray:
    chunks = base.schema_chunks(schema)
    docs = [c["text"] for c in chunks]
    vectors = [cache[cache_key(model, text)] for text in docs + [question]]
    mat = np.asarray(vectors[:-1], dtype=np.float32)
    q = np.asarray(vectors[-1], dtype=np.float32)
    mat_norm = np.linalg.norm(mat, axis=1) + 1e-12
    q_norm = np.linalg.norm(q) + 1e-12
    return (mat @ q) / (mat_norm * q_norm)


def dense_rank_from_vectors(question: str, schema: base.Schema, model: str, cache: dict[str, list[float]], k: int) -> list[str]:
    chunks = base.schema_chunks(schema)
    scores = dense_scores_from_vectors(question, schema, model, cache)
    order = np.argsort(-scores)[:k]
    return [chunks[int(i)]["table"] for i in order]


def hybrid_bm25_e5_rank(question: str, schema: base.Schema, model: str, cache: dict[str, list[float]], k: int, alpha: float = 0.5) -> list[str]:
    chunks = base.schema_chunks(schema)
    docs = [c["text"] for c in chunks]
    bm25 = normalized(base.bm25_scores(question, docs))
    dense = normalized(dense_scores_from_vectors(question, schema, model, cache))
    scores = alpha * bm25 + (1.0 - alpha) * dense
    order = np.argsort(-scores)[:k]
    return [chunks[int(i)]["table"] for i in order]


def load_bird(limit: int | None) -> tuple[list[base.Example], dict[str, base.Schema]]:
    root = base.DATA_DIR / "bird" / "minidev"
    examples_path = next(root.rglob("mini_dev_sqlite.json"))
    tables_path = next(root.rglob("dev_tables.json"))
    rows = base.load_json(examples_path)
    if limit:
        rows = rows[:limit]
    schemas = {s.db_id: s for s in [base.parse_schema(x) for x in base.load_json(tables_path)]}
    examples = [
        base.Example("bird", f"bird-{row['question_id']}", row["db_id"], row["question"], row["SQL"])
        for row in rows
    ]
    return examples, schemas


def evaluate(ex: base.Example, schema: base.Schema, retrieved: list[str], method: str) -> dict[str, Any]:
    gold_tables = base.sql_gold_tables(ex.sql, schema)
    gold_columns = base.sql_gold_columns(ex.sql, schema)
    by_table = base.table_to_columns(schema)
    row: dict[str, Any] = {
        "dataset": ex.dataset,
        "id": ex.ex_id,
        "db_id": ex.db_id,
        "method": method,
        "schema_table_count": len(schema.table_names),
        "gold_table_count": len(gold_tables),
        "gold_column_count": len(gold_columns),
        "retrieved_tables_at_10": ";".join(retrieved[:10]),
        "gold_tables": ";".join(sorted(gold_tables)),
    }
    for k in [3, 5, 10]:
        got = set(retrieved[:k])
        got_cols = set()
        for table in got:
            got_cols.update(by_table.get(table, set()))
        row[f"table_recall_at_{k}"] = len(gold_tables & got) / len(gold_tables) if gold_tables else 1.0
        row[f"table_precision_at_{k}"] = len(gold_tables & got) / len(got) if got else 0.0
        row[f"column_recall_at_{k}"] = len(gold_columns & got_cols) / len(gold_columns) if gold_columns else 1.0
    return row


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def write_outputs(payload: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    lines = [
        "# Public E5 Embedding Retrieval Report",
        "",
        f"Created at: {payload['created_at']}",
        f"Embedding model: `{payload['embedding_model']}`",
        "",
        "| Dataset | Method | Examples | Avg tables | Table R@3 | Table R@5 | Table R@10 | Table P@3 | Column R@3 | Column R@10 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, metrics in payload["summary"].items():
        lines.append(
            f"| {metrics['dataset']} | {metrics['method']} | {metrics['examples']} | {metrics['avg_schema_tables']:.1f} | "
            f"{metrics['table_recall_at_3']:.3f} | {metrics['table_recall_at_5']:.3f} | {metrics['table_recall_at_10']:.3f} | "
            f"{metrics['table_precision_at_3']:.3f} | {metrics['column_recall_at_3']:.3f} | {metrics['column_recall_at_10']:.3f} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-spider", type=int, default=None)
    parser.add_argument("--limit-pauq", type=int, default=None)
    parser.add_argument("--limit-kaggle", type=int, default=None)
    parser.add_argument("--limit-bird", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--embedding-model", default=None)
    args = parser.parse_args()

    env = load_env()
    if not env.get("TOGETHER_API_KEY"):
        raise SystemExit("TOGETHER_API_KEY is empty.")
    model = args.embedding_model or env.get("TOGETHER_EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
    cache = load_cache()
    paths = base.download_public_data()
    spider_examples, spider_schemas = base.load_spider(paths, args.limit_spider)
    pauq_examples, pauq_schemas = base.load_pauq(paths, spider_schemas, args.limit_pauq)
    kaggle_examples, kaggle_schemas = base.load_kaggledbqa(paths, args.limit_kaggle)
    bird_examples, bird_schemas = load_bird(args.limit_bird)
    datasets = [
        ("spider", spider_examples, spider_schemas),
        ("pauq", pauq_examples, pauq_schemas),
        ("kaggledbqa", kaggle_examples, kaggle_schemas),
        ("bird", bird_examples, bird_schemas),
    ]
    started = time.time()
    all_texts: list[str] = []
    seen_texts: set[str] = set()
    for _, examples, schemas in datasets:
        used_db_ids = {ex.db_id for ex in examples}
        for db_id in sorted(used_db_ids):
            schema = schemas.get(db_id)
            if not schema:
                continue
            for chunk in base.schema_chunks(schema):
                text = chunk["text"]
                if text not in seen_texts:
                    seen_texts.add(text)
                    all_texts.append(text)
        for ex in examples:
            if ex.question not in seen_texts:
                seen_texts.add(ex.question)
                all_texts.append(ex.question)
    embed_texts(env, model, all_texts, cache, args.batch_size)
    save_cache(cache)
    rows: list[dict[str, Any]] = []
    for _, examples, schemas in datasets:
        for ex in examples:
            schema = schemas.get(ex.db_id)
            if not schema:
                continue
            max_k = max(10, len(schema.table_names))
            dense_retrieved = dense_rank_from_vectors(ex.question, schema, model, cache, max_k)
            rows.append(evaluate(ex, schema, dense_retrieved, "e5_dense"))
            hybrid_retrieved = hybrid_bm25_e5_rank(ex.question, schema, model, cache, max_k)
            rows.append(evaluate(ex, schema, hybrid_retrieved, "bm25_e5_hybrid"))
    summary: dict[str, Any] = {}
    for dataset, method in sorted({(r["dataset"], r["method"]) for r in rows}):
        part = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
        summary[f"{dataset}:{method}"] = {
            "dataset": dataset,
            "method": method,
            "examples": len(part),
            "avg_schema_tables": mean([r["schema_table_count"] for r in part]),
            "table_recall_at_3": mean([r["table_recall_at_3"] for r in part]),
            "table_recall_at_5": mean([r["table_recall_at_5"] for r in part]),
            "table_recall_at_10": mean([r["table_recall_at_10"] for r in part]),
            "table_precision_at_3": mean([r["table_precision_at_3"] for r in part]),
            "column_recall_at_3": mean([r["column_recall_at_3"] for r in part]),
            "column_recall_at_10": mean([r["column_recall_at_10"] for r in part]),
        }
    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_seconds": round(time.time() - started, 2),
        "embedding_model": model,
        "args": vars(args),
        "summary": summary,
    }
    write_outputs(payload, rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
