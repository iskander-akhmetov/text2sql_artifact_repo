#!/usr/bin/env python
"""Download public Text-to-SQL datasets for article experiments.

The script stores datasets under docs/Article/public_data and writes a manifest
with files, counts, and blockers. It downloads only from public official sources.
Some corpora provide question/schema metadata publicly but keep database contents
behind Google Drive or Kaggle; those cases are recorded explicitly.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import requests


ARTICLE_DIR = Path(__file__).resolve().parent
DATA_DIR = ARTICLE_DIR / "public_data"
MANIFEST = DATA_DIR / "dataset_manifest.json"
REPORT = ARTICLE_DIR / "public_dataset_download_report.md"


SPIDER = {
    "dev": "https://raw.githubusercontent.com/taoyds/spider/master/evaluation_examples/examples/dev.json",
    "tables": "https://raw.githubusercontent.com/taoyds/spider/master/evaluation_examples/examples/tables.json",
    "official_google_drive_id": "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J",
}

PAUQ = {
    "train": "https://raw.githubusercontent.com/ai-spiderweb/pauq/main/dataset/pauq_train.json",
    "dev": "https://raw.githubusercontent.com/ai-spiderweb/pauq/main/dataset/pauq_dev.json",
    "database_google_drive_id": "1Xjbp207zfCaBxhPgt-STB_RxwNo2TIW2",
}

KAGGLE = {
    "tables": "https://raw.githubusercontent.com/Chia-Hsuan-Lee/KaggleDBQA/main/KaggleDBQA_tables.json",
    "examples_api": "https://api.github.com/repos/Chia-Hsuan-Lee/KaggleDBQA/contents/examples",
    "datasets_md": "https://raw.githubusercontent.com/Chia-Hsuan-Lee/KaggleDBQA/main/DATASETS.md",
}

BIRD = {
    "minidev_zip": "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip",
    "hf_dataset": "https://huggingface.co/datasets/birdsql/bird_mini_dev",
}

SPIDER2 = {
    "lite_jsonl": "https://huggingface.co/datasets/xlangai/spider2-lite/resolve/main/spider2-lite.jsonl",
    "github_api": "https://api.github.com/repos/xlang-ai/Spider2/contents/spider2-lite",
    "github_raw_readme": "https://raw.githubusercontent.com/xlang-ai/Spider2/main/spider2-lite/README.md",
}


def get(url: str, path: Path, binary: bool = True) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return {"path": str(path), "status": "exists", "bytes": path.stat().st_size}
    with requests.get(url, stream=True, timeout=120, verify=False) as r:
        r.raise_for_status()
        mode = "wb" if binary else "w"
        if binary:
            with path.open(mode) as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        else:
            path.write_text(r.text, encoding="utf-8")
    return {"path": str(path), "status": "downloaded", "bytes": path.stat().st_size}


def gdrive(file_id: str, output: Path) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.stat().st_size > 0:
        return {"path": str(output), "status": "exists", "bytes": output.stat().st_size}
    try:
        import gdown

        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, str(output), quiet=False, fuzzy=True, verify=False)
        if output.exists() and output.stat().st_size > 0:
            return {"path": str(output), "status": "downloaded", "bytes": output.stat().st_size}
        return {"path": str(output), "status": "failed", "reason": "gdown returned no file"}
    except Exception as exc:
        return {"path": str(output), "status": "failed", "reason": str(exc)}


def unzip(zip_path: Path, out_dir: Path) -> dict[str, Any]:
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        return {"status": "skipped", "reason": f"{zip_path} missing"}
    marker = out_dir / ".extracted"
    if marker.exists():
        return {"status": "exists", "path": str(out_dir)}
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    marker.write_text("ok", encoding="utf-8")
    return {"status": "extracted", "path": str(out_dir)}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def spider(manifest: dict[str, Any]) -> None:
    root = DATA_DIR / "spider"
    files = {
        "dev": get(SPIDER["dev"], root / "dev.json"),
        "tables": get(SPIDER["tables"], root / "tables.json"),
    }
    official_zip = root / "spider_official.zip"
    official = gdrive(SPIDER["official_google_drive_id"], official_zip)
    files["official_zip"] = official
    files["official_extract"] = unzip(official_zip, root / "official") if official.get("status") in {"downloaded", "exists"} else {"status": "skipped", "reason": official.get("reason")}
    dev_count = len(load_json(root / "dev.json")) if (root / "dev.json").exists() else 0
    table_count = len(load_json(root / "tables.json")) if (root / "tables.json").exists() else 0
    sqlite_count = len(list((root / "official").rglob("*.sqlite"))) if (root / "official").exists() else 0
    status = "ready_with_databases" if sqlite_count else "ready_metadata"
    manifest["spider"] = {"status": status, "files": files, "examples_dev": dev_count, "schemas": table_count, "sqlite_files": sqlite_count}


def pauq(manifest: dict[str, Any]) -> None:
    root = DATA_DIR / "pauq"
    files = {
        "train": get(PAUQ["train"], root / "pauq_train.json"),
        "dev": get(PAUQ["dev"], root / "pauq_dev.json"),
    }
    db_zip = root / "pauq_databases.zip"
    db = gdrive(PAUQ["database_google_drive_id"], db_zip)
    files["database_zip"] = db
    files["database_extract"] = unzip(db_zip, root / "databases") if db.get("status") in {"downloaded", "exists"} else {"status": "skipped", "reason": db.get("reason")}
    train_count = len(load_json(root / "pauq_train.json")) if (root / "pauq_train.json").exists() else 0
    dev_count = len(load_json(root / "pauq_dev.json")) if (root / "pauq_dev.json").exists() else 0
    sqlite_count = len(list((root / "databases").rglob("*.sqlite"))) if (root / "databases").exists() else 0
    status = "ready_with_databases" if sqlite_count else "ready_metadata"
    manifest["pauq"] = {"status": status, "files": files, "examples_train": train_count, "examples_dev": dev_count, "sqlite_files": sqlite_count}


def kaggledbqa(manifest: dict[str, Any]) -> None:
    root = DATA_DIR / "kaggledbqa"
    files: dict[str, Any] = {
        "tables": get(KAGGLE["tables"], root / "KaggleDBQA_tables.json"),
        "datasets_md": get(KAGGLE["datasets_md"], root / "DATASETS.md", binary=False),
    }
    api = requests.get(KAGGLE["examples_api"], timeout=60, verify=False)
    api.raise_for_status()
    examples_dir = root / "examples"
    examples = {}
    for item in api.json():
        if item["name"].endswith(".json"):
            examples[item["name"]] = get(item["download_url"], examples_dir / item["name"])
    files["examples"] = examples
    counts = {}
    for fp in examples_dir.glob("*.json"):
        try:
            counts[fp.name] = len(load_json(fp))
        except Exception:
            counts[fp.name] = None
    manifest["kaggledbqa"] = {
        "status": "ready_metadata",
        "files": files,
        "example_file_counts": counts,
        "examples_total": sum(v for v in counts.values() if isinstance(v, int) and not str(v).endswith("None")),
        "note": "Repository contains examples and schema/documentation metadata. Raw DB contents are referenced via Kaggle links in DATASETS.md and may require Kaggle access.",
    }


def bird(manifest: dict[str, Any]) -> None:
    root = DATA_DIR / "bird"
    zip_path = root / "minidev.zip"
    files = {"minidev_zip": get(BIRD["minidev_zip"], zip_path)}
    files["minidev_extract"] = unzip(zip_path, root / "minidev") if zip_path.exists() else {"status": "skipped", "reason": "zip missing"}
    extract_root = root / "minidev"
    sqlite_count = len(list(extract_root.rglob("*.sqlite"))) if extract_root.exists() else 0
    dev_tables = next(extract_root.rglob("dev_tables.json"), None) if extract_root.exists() else None
    sqlite_examples = next(extract_root.rglob("mini_dev_sqlite.json"), None) if extract_root.exists() else None
    schema_count = len(load_json(dev_tables)) if dev_tables and dev_tables.exists() else 0
    example_count = len(load_json(sqlite_examples)) if sqlite_examples and sqlite_examples.exists() else 0
    manifest["bird"] = {
        "status": "ready_minidev" if (extract_root / ".extracted").exists() else "partial",
        "files": files,
        "source": BIRD["minidev_zip"],
        "hf_dataset": BIRD["hf_dataset"],
        "examples": example_count,
        "schemas": schema_count,
        "sqlite_files": sqlite_count,
        "note": "BIRD Mini-Dev includes SQLite, PostgreSQL, and MySQL question files; the SQLite file is counted for local execution.",
    }


def spider2_lite(manifest: dict[str, Any]) -> None:
    root = DATA_DIR / "spider2_lite"
    files = {
        "spider2_lite_jsonl": get(SPIDER2["lite_jsonl"], root / "spider2-lite.jsonl"),
        "readme": get(SPIDER2["github_raw_readme"], root / "README.md", binary=False),
    }
    api = requests.get(SPIDER2["github_api"], timeout=60, verify=False)
    if api.ok:
        files["github_listing"] = {"status": "downloaded", "items": [x["name"] for x in api.json()]}
    count = 0
    fp = root / "spider2-lite.jsonl"
    if fp.exists():
        count = sum(1 for line in fp.read_text(encoding="utf-8").splitlines() if line.strip())
    manifest["spider2_lite"] = {"status": "ready_metadata", "files": files, "examples": count, "note": "Full execution may require external BigQuery/Snowflake/SQLite resources described by Spider 2.0."}


def write_report(manifest: dict[str, Any]) -> None:
    rows = []
    for name, info in manifest["datasets"].items():
        rows.append(f"| {name} | {info.get('status')} | {info.get('examples_dev', info.get('examples_total', info.get('examples', '')))} | {info.get('schemas', '')} | {info.get('sqlite_files', '')} |")
    text = "\n".join(
        [
            "# Public Dataset Download Report",
            "",
            "All files are stored under `docs/Article/public_data/`.",
            "",
            "| Dataset | Status | Dev/examples | Schemas | SQLite files |",
            "|---|---|---:|---:|---:|",
            *rows,
            "",
            "Notes:",
            "",
            "- `ready_metadata` means question/schema metadata is downloaded and usable for retrieval experiments.",
            "- `ready_with_databases` means metadata plus SQLite database files are available.",
            "- `ready_minidev` means the BIRD Mini-Dev package was downloaded and extracted.",
            "- KaggleDBQA raw databases are not bundled in the GitHub repository; source Kaggle links are saved in `DATASETS.md`.",
            "- Spider 2.0-Lite metadata is downloaded; full execution can require external warehouse resources.",
        ]
    )
    REPORT.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"datasets": {}}
    spider(manifest["datasets"])
    pauq(manifest["datasets"])
    kaggledbqa(manifest["datasets"])
    bird(manifest["datasets"])
    spider2_lite(manifest["datasets"])
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Wrote {MANIFEST}")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
