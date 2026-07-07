#!/usr/bin/env python
"""Run the official BIRD Mini-Dev EX evaluator on generated predictions.

The script converts rows from public_llm_generation_per_example.csv into the
BIRD prediction JSON format and creates matching subset gold/difficulty files.
This avoids counting examples that were not generated in a sampled run.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


ARTICLE_DIR = Path(__file__).resolve().parent
BIRD_REPO = ARTICLE_DIR / "bird_mini_dev_repo"
BIRD_DATA = ARTICLE_DIR / "public_data" / "bird" / "minidev"
GEN_CSV = ARTICLE_DIR / "public_llm_generation_per_example.csv"
REPAIR_CSV = ARTICLE_DIR / "public_validation_repair_per_example.csv"
OUT_DIR = ARTICLE_DIR / "bird_official_eval"
OUT_JSON = ARTICLE_DIR / "public_bird_official_eval_results.json"
OUT_MD = ARTICLE_DIR / "public_bird_official_eval_report.md"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_row_index(ex_id: str) -> int | None:
    match = re.match(r"bird-(\d{4})-", ex_id)
    return int(match.group(1)) if match else None


def extract_question_id(ex_id: str) -> int:
    match = re.search(r"(\d+)$", ex_id)
    if not match:
        raise ValueError(f"Cannot parse BIRD question_id from {ex_id!r}")
    return int(match.group(1))


def prepare_files(mode: str, source: str, sql_column: str) -> tuple[Path, Path, Path, int]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    examples_path = next(BIRD_DATA.rglob("mini_dev_sqlite.json"))
    examples = load_json(examples_path)
    by_question_id = {int(row["question_id"]): row for row in examples}

    rows = []
    csv_path = REPAIR_CSV if source == "repair" else GEN_CSV
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == "bird" and row["mode"] == mode:
                row_idx = extract_row_index(row["id"])
                qid = extract_question_id(row["id"])
                if row_idx is not None and 0 <= row_idx < len(examples):
                    rows.append((row_idx, row))
                elif qid in by_question_id:
                    rows.append((qid, row))
    rows.sort(key=lambda item: item[0])

    pred: dict[str, str] = {}
    gold_lines: list[str] = []
    diff_lines: list[str] = []
    for idx, (source_idx, row) in enumerate(rows):
        ex = examples[source_idx] if source_idx < len(examples) else by_question_id[extract_question_id(row["id"])]
        sql = (row.get(sql_column) or row.get("pred_sql") or "").replace("\n", " ").strip()
        pred[str(idx)] = f"{sql}\t----- bird -----\t{ex['db_id']}"
        gold_lines.append(f"{ex['SQL']}\t{ex['db_id']}")
        diff_lines.append(json.dumps({"difficulty": ex.get("difficulty", "simple")}, ensure_ascii=False))

    suffix = f"{mode}_{source}_{sql_column}"
    pred_path = OUT_DIR / f"predict_{suffix}.json"
    gold_path = OUT_DIR / f"gold_{suffix}.sql"
    diff_path = OUT_DIR / f"diff_{suffix}.jsonl"
    pred_path.write_text(json.dumps(pred, ensure_ascii=False, indent=2), encoding="utf-8")
    gold_path.write_text("\n".join(gold_lines) + "\n", encoding="utf-8")
    diff_path.write_text("\n".join(diff_lines) + "\n", encoding="utf-8")
    return pred_path, gold_path, diff_path, len(rows)


def parse_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    out: dict[str, Any] = {"raw_log": text}
    for line in lines:
        if line.startswith("count"):
            nums = [int(x) for x in re.findall(r"\d+", line)]
            if len(nums) >= 4:
                out["counts"] = {"simple": nums[0], "moderate": nums[1], "challenging": nums[2], "total": nums[3]}
        if line.startswith("EX"):
            vals = [float(x) for x in re.findall(r"\d+\.\d+", line)]
            if len(vals) >= 4:
                out["ex_percent"] = {"simple": vals[0], "moderate": vals[1], "challenging": vals[2], "total": vals[3]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="rag_bm25_e5")
    parser.add_argument("--source", choices=["generation", "repair"], default="generation")
    parser.add_argument("--sql-column", default="pred_sql")
    parser.add_argument("--num-cpus", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()

    pred_path, gold_path, diff_path, n = prepare_files(args.mode, args.source, args.sql_column)
    db_root = next(BIRD_DATA.rglob("dev_databases"))
    log_path = OUT_DIR / f"official_ex_{args.mode}_{args.source}_{args.sql_column}.txt"
    cmd = [
        sys.executable,
        str((BIRD_REPO / "evaluation" / "evaluation_ex.py").resolve()),
        "--db_root_path",
        str(db_root.resolve()) + "/",
        "--predicted_sql_path",
        str(pred_path.resolve()),
        "--ground_truth_path",
        str(gold_path.resolve()),
        "--num_cpus",
        str(args.num_cpus),
        "--output_log_path",
        str(log_path.resolve()),
        "--diff_json_path",
        str(diff_path.resolve()),
        "--meta_time_out",
        str(args.timeout),
        "--sql_dialect",
        "SQLite",
    ]
    proc = subprocess.run(cmd, cwd=str((BIRD_REPO / "evaluation").resolve()), text=True, capture_output=True)
    parsed = parse_log(log_path) if log_path.exists() else {}
    result = {
        "mode": args.mode,
        "source": args.source,
        "sql_column": args.sql_column,
        "examples": n,
        "command": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        **parsed,
    }
    suffix = f"{args.mode}_{args.source}_{args.sql_column}"
    per_run_json = ARTICLE_DIR / f"public_bird_official_eval_{suffix}.json"
    per_run_md = ARTICLE_DIR / f"public_bird_official_eval_{suffix}.md"
    per_run_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    aggregate = []
    if OUT_JSON.exists():
        old = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        aggregate = old if isinstance(old, list) else [old]
    aggregate = [r for r in aggregate if not (r.get("mode") == args.mode and r.get("source") == args.source and r.get("sql_column") == args.sql_column)]
    aggregate.append(result)
    OUT_JSON.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8")

    total = result.get("ex_percent", {}).get("total")
    total_text = "N/A" if total is None else f"{total:.2f}%"
    report_text = (
        "\n".join(
            [
                "# Official BIRD Mini-Dev Evaluation Report",
                "",
                f"Mode: `{args.mode}`",
                f"Source: `{args.source}` / `{args.sql_column}`",
                f"Examples: {n}",
                "Evaluator: `bird-bench/mini_dev/evaluation/evaluation_ex.py`",
                f"Official EX total: {total_text}",
                "",
                "The wrapper creates matched prediction, gold, and difficulty subset files from the generated SQL artifacts before invoking the official evaluator.",
            ]
        )
        + "\n"
    )
    per_run_md.write_text(report_text, encoding="utf-8")
    lines = ["# Official BIRD Mini-Dev Evaluation Summary", ""]
    for item in sorted(aggregate, key=lambda x: (x.get("mode", ""), x.get("source", ""), x.get("sql_column", ""))):
        total_item = item.get("ex_percent", {}).get("total")
        total_str = "N/A" if total_item is None else f"{total_item:.2f}%"
        lines.append(f"- `{item.get('mode')}` `{item.get('source')}` `{item.get('sql_column')}`: N={item.get('examples')}, official EX={total_str}")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result.get("ex_percent", {}), ensure_ascii=False, indent=2))
    if proc.returncode:
        print(proc.stderr, file=sys.stderr)
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
