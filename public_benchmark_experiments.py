#!/usr/bin/env python
"""Run public Text-to-SQL retrieval and schema-grounding experiments.

This script deliberately avoids private Credit Register data. It downloads or loads
Spider, PAUQ, KaggleDBQA, and BIRD metadata/examples, normalizes them to one in-memory
format, and evaluates schema retrieval against gold SQL table/column mentions.

LLM SQL generation is skipped when docs/Article/.env has no TOGETHER_API_KEY.
The retrieval results are still real public-data experiments and are useful for
the article's RQ1 and dataset/methodology sections.
"""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ARTICLE_DIR = Path(__file__).resolve().parent
DATA_DIR = ARTICLE_DIR / "public_data"
OUT_JSON = ARTICLE_DIR / "public_benchmark_retrieval_results.json"
OUT_CSV = ARTICLE_DIR / "public_benchmark_retrieval_per_example.csv"
OUT_MD = ARTICLE_DIR / "public_benchmark_experiment_report.md"


SPIDER_DEV = "https://raw.githubusercontent.com/taoyds/spider/master/evaluation_examples/examples/dev.json"
SPIDER_TABLES = "https://raw.githubusercontent.com/taoyds/spider/master/evaluation_examples/examples/tables.json"
PAUQ_DEV = "https://raw.githubusercontent.com/ai-spiderweb/pauq/main/dataset/pauq_dev.json"
KAGGLE_TABLES = "https://raw.githubusercontent.com/Chia-Hsuan-Lee/KaggleDBQA/main/KaggleDBQA_tables.json"
KAGGLE_API_EXAMPLES = "https://api.github.com/repos/Chia-Hsuan-Lee/KaggleDBQA/contents/examples"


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
    sql: str


def download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    r = requests.get(url, timeout=120, verify=False)
    r.raise_for_status()
    path.write_bytes(r.content)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def download_public_data() -> dict[str, Path]:
    paths = {
        "spider_dev": DATA_DIR / "spider" / "dev.json",
        "spider_tables": DATA_DIR / "spider" / "tables.json",
        "pauq_dev": DATA_DIR / "pauq" / "pauq_dev.json",
        "kaggle_tables": DATA_DIR / "kaggledbqa" / "KaggleDBQA_tables.json",
    }
    download(SPIDER_DEV, paths["spider_dev"])
    download(SPIDER_TABLES, paths["spider_tables"])
    download(PAUQ_DEV, paths["pauq_dev"])
    download(KAGGLE_TABLES, paths["kaggle_tables"])

    api = requests.get(KAGGLE_API_EXAMPLES, timeout=60, verify=False)
    api.raise_for_status()
    example_dir = DATA_DIR / "kaggledbqa" / "examples"
    for item in api.json():
        name = item["name"]
        if name.endswith(".json") and name.endswith("_test.json"):
            download(item["download_url"], example_dir / name)
    return paths


def parse_schema(raw: dict[str, Any]) -> Schema:
    tables = raw.get("table_names_original") or raw.get("table_names") or []
    columns_raw = raw.get("column_names_original") or raw.get("column_names") or []
    columns: list[tuple[int, str]] = []
    for entry in columns_raw:
        if isinstance(entry, list) and len(entry) == 2:
            columns.append((int(entry[0]), str(entry[1])))
    fks = []
    for fk in raw.get("foreign_keys", []) or []:
        if isinstance(fk, list) and len(fk) == 2:
            fks.append((int(fk[0]), int(fk[1])))
    return Schema(str(raw["db_id"]), [str(t) for t in tables], columns, fks)


def load_spider(paths: dict[str, Path], limit: int | None) -> tuple[list[Example], dict[str, Schema]]:
    schemas = {s.db_id: s for s in [parse_schema(x) for x in load_json(paths["spider_tables"])]}
    rows = load_json(paths["spider_dev"])
    examples = [
        Example("spider", f"spider-dev-{i:04d}", row["db_id"], row["question"], row["query"])
        for i, row in enumerate(rows[:limit] if limit else rows)
    ]
    return examples, schemas


def load_pauq(paths: dict[str, Path], spider_schemas: dict[str, Schema], limit: int | None) -> tuple[list[Example], dict[str, Schema]]:
    rows = load_json(paths["pauq_dev"])
    examples: list[Example] = []
    for i, row in enumerate(rows[:limit] if limit else rows):
        question = row.get("question", {}).get("ru") or row.get("question", {}).get("en") or ""
        query = row.get("query", {}).get("en") or row.get("query", {}).get("ru") or ""
        examples.append(Example("pauq", f"pauq-dev-{i:04d}", row["db_id"], question, query))
    return examples, spider_schemas


def load_kaggledbqa(paths: dict[str, Path], limit: int | None) -> tuple[list[Example], dict[str, Schema]]:
    schemas = {s.db_id: s for s in [parse_schema(x) for x in load_json(paths["kaggle_tables"])]}
    examples: list[Example] = []
    for fp in sorted((DATA_DIR / "kaggledbqa" / "examples").glob("*_test.json")):
        rows = load_json(fp)
        db_id = fp.name.replace("_test.json", "")
        for j, row in enumerate(rows):
            sql = row.get("query") or row.get("sql") or ""
            examples.append(Example("kaggledbqa", f"{db_id}-test-{j:03d}", db_id, row.get("question", ""), sql))
    if limit:
        examples = examples[:limit]
    return examples, schemas


def load_bird(limit: int | None) -> tuple[list[Example], dict[str, Schema]]:
    root = DATA_DIR / "bird" / "minidev"
    examples_path = next(root.rglob("mini_dev_sqlite.json"))
    tables_path = next(root.rglob("dev_tables.json"))
    rows = load_json(examples_path)
    schemas = {s.db_id: s for s in [parse_schema(x) for x in load_json(tables_path)]}
    examples = [
        Example("bird", f"bird-{i:04d}-{row['question_id']}", row["db_id"], row["question"], row["SQL"])
        for i, row in enumerate(rows[:limit] if limit else rows)
    ]
    return examples, schemas


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)
    return re.findall(r"[A-Za-zА-Яа-я0-9_]+", text.lower())


def bm25_scores(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    q_terms = tokenize(query)
    doc_terms = [tokenize(d) for d in docs]
    avgdl = statistics.mean([len(t) for t in doc_terms]) if doc_terms else 0.0
    n_docs = len(docs)
    df = Counter()
    for terms in doc_terms:
        df.update(set(terms))
    scores = []
    for terms in doc_terms:
        tf = Counter(terms)
        dl = len(terms) or 1
        score = 0.0
        for term in q_terms:
            if term not in tf:
                continue
            idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + k1 * (1 - b + b * dl / (avgdl or 1))
            score += idf * (tf[term] * (k1 + 1)) / denom
        scores.append(score)
    return scores


def table_to_columns(schema: Schema) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {t.lower(): set() for t in schema.table_names}
    for table_idx, col in schema.column_names:
        if table_idx >= 0 and table_idx < len(schema.table_names):
            out[schema.table_names[table_idx].lower()].add(col.lower())
    return out


def schema_chunks(schema: Schema) -> list[dict[str, Any]]:
    by_table = table_to_columns(schema)
    chunks = []
    for table in schema.table_names:
        columns = sorted(by_table.get(table.lower(), set()))
        text = f"table {table} columns " + " ".join(columns)
        chunks.append({"table": table.lower(), "text": text, "columns": columns})
    return chunks


def sql_gold_tables(sql: str, schema: Schema) -> set[str]:
    known = {t.lower() for t in schema.table_names}
    found: set[str] = set()
    for m in re.finditer(r"\b(?:from|join)\s+([`\"\[]?[A-Za-z_][A-Za-z0-9_\.]*[`\"\]]?)", sql, re.I):
        name = m.group(1).strip("`\"[]").split(".")[-1].lower()
        if name in known:
            found.add(name)
    # Fallback for queries with unusual formatting.
    lowered = sql.lower()
    for table in known:
        if re.search(rf"\b{re.escape(table)}\b", lowered):
            found.add(table)
    return found


def sql_gold_columns(sql: str, schema: Schema) -> set[str]:
    columns = {col.lower() for _, col in schema.column_names if col != "*"}
    lowered = sql.lower()
    return {col for col in columns if re.search(rf"\b{re.escape(col)}\b", lowered)}


def expand_graph(tables: list[str], schema: Schema, max_tables: int = 10) -> list[str]:
    if len(tables) >= max_tables:
        return tables[:max_tables]
    col_to_table = {}
    for idx, (table_idx, _) in enumerate(schema.column_names):
        if table_idx >= 0 and table_idx < len(schema.table_names):
            col_to_table[idx] = schema.table_names[table_idx].lower()
    neighbors: dict[str, set[str]] = defaultdict(set)
    for c1, c2 in schema.foreign_keys:
        t1, t2 = col_to_table.get(c1), col_to_table.get(c2)
        if t1 and t2 and t1 != t2:
            neighbors[t1].add(t2)
            neighbors[t2].add(t1)
    expanded = list(tables)
    seen = set(expanded)
    for table in tables:
        for nb in sorted(neighbors.get(table, set())):
            if nb not in seen:
                expanded.append(nb)
                seen.add(nb)
            if len(expanded) >= max_tables:
                return expanded
    return expanded


def rank_tables(question: str, schema: Schema, method: str, k: int) -> list[str]:
    chunks = schema_chunks(schema)
    docs = [c["text"] for c in chunks]
    if not chunks:
        return []
    if method == "bm25":
        scores = bm25_scores(question, docs)
    elif method == "tfidf":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        mat = vec.fit_transform(docs + [question])
        scores = cosine_similarity(mat[-1], mat[:-1]).ravel().tolist()
    elif method == "hybrid":
        bm = bm25_scores(question, docs)
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        mat = vec.fit_transform(docs + [question])
        tf = cosine_similarity(mat[-1], mat[:-1]).ravel().tolist()
        max_bm = max(bm) or 1.0
        max_tf = max(tf) or 1.0
        scores = [0.5 * (b / max_bm) + 0.5 * (t / max_tf) for b, t in zip(bm, tf)]
    else:
        raise ValueError(method)
    ordered = [chunks[i]["table"] for i in sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)]
    if method == "hybrid":
        ordered = expand_graph(ordered[: min(5, k)], schema, max_tables=k) + [t for t in ordered if t not in set(ordered[: min(5, k)])]
    return ordered[:k]


def evaluate_example(ex: Example, schema: Schema) -> list[dict[str, Any]]:
    gold_tables = sql_gold_tables(ex.sql, schema)
    gold_columns = sql_gold_columns(ex.sql, schema)
    rows = []
    for method in ["bm25", "tfidf", "hybrid"]:
        full_rank = rank_tables(ex.question, schema, method, max(10, len(schema.table_names)))
        row = {
            "dataset": ex.dataset,
            "id": ex.ex_id,
            "db_id": ex.db_id,
            "method": method,
            "schema_table_count": len(schema.table_names),
            "gold_table_count": len(gold_tables),
            "gold_column_count": len(gold_columns),
            "retrieved_tables_at_10": ";".join(full_rank[:10]),
            "gold_tables": ";".join(sorted(gold_tables)),
        }
        by_table = table_to_columns(schema)
        for k in [3, 5, 10]:
            retrieved = full_rank[:k]
            retrieved_set = set(retrieved)
            retrieved_columns = set()
            for table in retrieved:
                retrieved_columns.update(by_table.get(table, set()))
            row[f"table_recall_at_{k}"] = len(gold_tables & retrieved_set) / len(gold_tables) if gold_tables else 1.0
            row[f"table_precision_at_{k}"] = len(gold_tables & retrieved_set) / len(retrieved_set) if retrieved_set else 0.0
            row[f"column_recall_at_{k}"] = len(gold_columns & retrieved_columns) / len(gold_columns) if gold_columns else 1.0
        rows.append(row)
    return rows


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def has_together_key() -> bool:
    env_path = ARTICLE_DIR / ".env"
    if not env_path.exists():
        return bool(os.getenv("TOGETHER_API_KEY"))
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("TOGETHER_API_KEY="):
            return bool(line.split("=", 1)[1].strip())
    return bool(os.getenv("TOGETHER_API_KEY"))


def write_csv(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    OUT_CSV.write_text("", encoding="utf-8")
    import csv

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-spider", type=int, default=2000)
    parser.add_argument("--limit-pauq", type=int, default=2000)
    parser.add_argument("--limit-kaggle", type=int, default=None)
    parser.add_argument("--limit-bird", type=int, default=None)
    args = parser.parse_args()

    started = time.time()
    paths = download_public_data()
    spider_examples, spider_schemas = load_spider(paths, args.limit_spider)
    pauq_examples, pauq_schemas = load_pauq(paths, spider_schemas, args.limit_pauq)
    kaggle_examples, kaggle_schemas = load_kaggledbqa(paths, args.limit_kaggle)
    bird_examples, bird_schemas = load_bird(args.limit_bird)

    datasets = [
        ("spider", spider_examples, spider_schemas),
        ("pauq", pauq_examples, pauq_schemas),
        ("kaggledbqa", kaggle_examples, kaggle_schemas),
        ("bird", bird_examples, bird_schemas),
    ]

    rows: list[dict[str, Any]] = []
    skipped = []
    for _, examples, schemas in datasets:
        for ex in examples:
            schema = schemas.get(ex.db_id)
            if not schema:
                skipped.append({"dataset": ex.dataset, "id": ex.ex_id, "db_id": ex.db_id, "reason": "missing_schema"})
                continue
            rows.extend(evaluate_example(ex, schema))

    summary = {}
    for dataset in sorted({r["dataset"] for r in rows}):
        summary[dataset] = {}
        for method in ["bm25", "tfidf", "hybrid"]:
            mrows = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
            summary[dataset][method] = {
                "examples": len(mrows),
                "avg_schema_tables": mean([r["schema_table_count"] for r in mrows]),
                "table_recall_at_3": mean([r["table_recall_at_3"] for r in mrows]),
                "table_recall_at_5": mean([r["table_recall_at_5"] for r in mrows]),
                "table_recall_at_10": mean([r["table_recall_at_10"] for r in mrows]),
                "table_precision_at_3": mean([r["table_precision_at_3"] for r in mrows]),
                "table_precision_at_5": mean([r["table_precision_at_5"] for r in mrows]),
                "table_precision_at_10": mean([r["table_precision_at_10"] for r in mrows]),
                "column_recall_at_3": mean([r["column_recall_at_3"] for r in mrows]),
                "column_recall_at_5": mean([r["column_recall_at_5"] for r in mrows]),
                "column_recall_at_10": mean([r["column_recall_at_10"] for r in mrows]),
            }

    result = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_seconds": round(time.time() - started, 2),
        "limits": vars(args),
        "llm_generation": {
            "attempted": False,
            "reason": "TOGETHER_API_KEY is empty in docs/Article/.env" if not has_together_key() else "handled by public_llm_generation_experiments.py",
        },
        "datasets": {
            "spider": {"examples_loaded": len(spider_examples), "schemas": len(spider_schemas), "source": SPIDER_DEV},
            "pauq": {"examples_loaded": len(pauq_examples), "schemas": len(pauq_schemas), "source": PAUQ_DEV},
            "kaggledbqa": {"examples_loaded": len(kaggle_examples), "schemas": len(kaggle_schemas), "source": "https://github.com/Chia-Hsuan-Lee/KaggleDBQA"},
            "bird": {"examples_loaded": len(bird_examples), "schemas": len(bird_schemas), "source": "BIRD Mini-Dev SQLite package"},
        },
        "summary": summary,
        "skipped": skipped,
    }

    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(rows)
    write_report(result)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_MD}")


def write_report(result: dict[str, Any]) -> None:
    lines = [
        "# Public Benchmark Experiment Report",
        "",
        f"Created at: {result['created_at']}",
        f"Runtime: {result['runtime_seconds']} seconds",
        "",
        "## Scope",
        "",
        "This report contains real retrieval/schema-grounding experiments on public Text-to-SQL datasets. It does not use private Credit Register data.",
        "",
        "This retrieval run covers RQ1: whether hybrid schema retrieval improves table and column grounding. A separate `openai/gpt-oss-120b` SQL generation sample is available in `public_llm_generation_report.md`.",
        "",
        "## Public Data Loaded",
        "",
        "| Dataset | Examples | Schemas | Source |",
        "|---|---:|---:|---|",
    ]
    for name, info in result["datasets"].items():
        lines.append(f"| {name} | {info.get('examples_loaded', 0)} | {info.get('schemas', 0)} | {info.get('source', info.get('reason', ''))} |")
    lines += [
        "",
        "## Retrieval Results",
        "",
        "| Dataset | Method | Examples | Avg tables | Table R@3 | Table R@5 | Table R@10 | Table P@3 | Table P@10 | Column R@3 | Column R@10 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, methods in result["summary"].items():
        for method, metrics in methods.items():
            lines.append(
                f"| {dataset} | {method} | {metrics['examples']} | {metrics['avg_schema_tables']:.1f} | "
                f"{metrics['table_recall_at_3']:.3f} | {metrics['table_recall_at_5']:.3f} | {metrics['table_recall_at_10']:.3f} | "
                f"{metrics['table_precision_at_3']:.3f} | {metrics['table_precision_at_10']:.3f} | "
                f"{metrics['column_recall_at_3']:.3f} | {metrics['column_recall_at_10']:.3f} |"
            )
    lines += [
        "",
        "## Interpretation",
        "",
        "- BM25 is a lexical baseline and is expected to perform well when question words overlap with table or column names.",
        "- TF-IDF char n-gram retrieval is a local dense-lite baseline that captures partial lexical similarity without external embeddings.",
        "- Hybrid retrieval combines BM25, TF-IDF, and schema graph expansion. It is optimized for recall, so precision may decrease when graph expansion adds neighboring tables.",
        "- These results should be cited as retrieval-grounding experiments, not as full Text-to-SQL generation accuracy.",
        "",
        "## Follow-Up Work",
        "",
        "- BM25+E5 generation has been scaled to full Spider dev, PAUQ dev, KaggleDBQA metadata examples, and BIRD Mini-Dev in `public_llm_generation_report.md`.",
        "- Official BIRD Mini-Dev evaluation is available in `public_bird_official_eval_report.md`.",
        "- KaggleDBQA execution remains unavailable unless raw Kaggle database files are added separately.",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
