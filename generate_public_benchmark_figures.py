#!/usr/bin/env python
"""Generate article figures from public benchmark experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ARTICLE_DIR = Path(__file__).resolve().parent
RESULTS = ARTICLE_DIR / "public_benchmark_retrieval_results.json"
LLM_RESULTS = ARTICLE_DIR / "public_llm_generation_results.json"
EMBEDDING_RESULTS = ARTICLE_DIR / "public_embedding_retrieval_results.json"
FIG_DIR = ARTICLE_DIR / "figures"


def load_rows() -> pd.DataFrame:
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = []
    labels = {"spider": "Spider", "pauq": "PAUQ", "kaggledbqa": "KaggleDBQA"}
    methods = {"bm25": "BM25", "tfidf": "TF-IDF", "hybrid": "Hybrid"}
    for dataset, by_method in data["summary"].items():
        for method, metrics in by_method.items():
            row = {"dataset": labels.get(dataset, dataset), "method": methods.get(method, method)}
            row.update(metrics)
            rows.append(row)
    return pd.DataFrame(rows)


def load_combined_retrieval_rows() -> pd.DataFrame:
    df = load_rows()
    if not EMBEDDING_RESULTS.exists():
        return df
    data = json.loads(EMBEDDING_RESULTS.read_text(encoding="utf-8"))
    labels = {"spider": "Spider", "pauq": "PAUQ", "kaggledbqa": "KaggleDBQA", "bird": "BIRD"}
    methods = {"e5_dense": "E5 dense", "bm25_e5_hybrid": "BM25+E5"}
    rows = []
    for metrics in data.get("summary", {}).values():
        row = {
            "dataset": labels.get(metrics["dataset"], metrics["dataset"]),
            "method": methods.get(metrics["method"], metrics["method"]),
        }
        row.update(metrics)
        rows.append(row)
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def setup() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["savefig.dpi"] = 240


def save_table_recall(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    sns.barplot(data=df, x="dataset", y="table_recall_at_3", hue="method", ax=ax, palette="Set2")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_ylabel("Table Recall@3")
    ax.set_title("Schema table retrieval quality on public Text-to-SQL datasets")
    ax.legend(title="Retrieval method", loc="lower right", frameon=True, fontsize=8)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "table_recall_at_3.png", bbox_inches="tight")
    plt.close(fig)


def save_column_recall(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    sns.barplot(data=df, x="dataset", y="column_recall_at_3", hue="method", ax=ax, palette="Set3")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_ylabel("Column Recall@3")
    ax.set_title("Schema column coverage from top-3 retrieved tables")
    ax.legend(title="Retrieval method", loc="lower right", frameon=True, fontsize=8)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "column_recall_at_3.png", bbox_inches="tight")
    plt.close(fig)


def save_recall_precision(df: pd.DataFrame) -> None:
    hybrid = df[df["method"] == "Hybrid"].copy()
    melted = hybrid.melt(
        id_vars=["dataset"],
        value_vars=["table_recall_at_3", "table_precision_at_3", "column_recall_at_3"],
        var_name="metric",
        value_name="value",
    )
    metric_labels = {
        "table_recall_at_3": "Table R@3",
        "table_precision_at_3": "Table P@3",
        "column_recall_at_3": "Column R@3",
    }
    melted["metric"] = melted["metric"].map(metric_labels)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    sns.barplot(data=melted, x="dataset", y="value", hue="metric", ax=ax, palette="muted")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_ylabel("Metric value")
    ax.set_title("Hybrid retrieval recall/precision trade-off")
    ax.legend(title="Metric", loc="lower right", frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "hybrid_recall_precision_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def save_dataset_scale(df: pd.DataFrame) -> None:
    scale = df[df["method"] == "Hybrid"][["dataset", "examples", "avg_schema_tables"]].copy()
    fig, ax1 = plt.subplots(figsize=(8.2, 4.6))
    colors = sns.color_palette("Set2", n_colors=len(scale))
    ax1.bar(scale["dataset"], scale["examples"], color=colors)
    ax1.set_ylabel("Examples")
    ax1.set_xlabel("")
    ax1.set_title("Public evaluation scope and average schema size")
    ax2 = ax1.twinx()
    ax2.plot(scale["dataset"], scale["avg_schema_tables"], color="#333333", marker="o", linewidth=2)
    ax2.set_ylabel("Average tables per schema")
    for x, y in zip(scale["dataset"], scale["avg_schema_tables"]):
        ax2.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "dataset_scope_and_schema_size.png", bbox_inches="tight")
    plt.close(fig)


def save_llm_generation_metrics() -> None:
    if not LLM_RESULTS.exists():
        return
    data = json.loads(LLM_RESULTS.read_text(encoding="utf-8"))
    rows = []
    labels = {"spider": "Spider", "pauq": "PAUQ", "kaggledbqa": "KaggleDBQA", "bird": "BIRD"}
    modes = {"full_schema": "Full schema", "rag_tfidf": "RAG TF-IDF", "rag_e5": "RAG E5", "rag_bm25_e5": "RAG BM25+E5"}
    for item in data.get("summary", {}).values():
        rows.append(
            {
                "dataset": labels.get(item["dataset"], item["dataset"]),
                "mode": modes.get(item["mode"], item["mode"]),
                "Valid SQL": item["valid_sql_rate"],
                "Exact Match": item["exact_match"],
                "Execution Accuracy": item["execution_accuracy"],
            }
        )
    if not rows:
        return
    df = pd.DataFrame(rows)
    melted = df.melt(id_vars=["dataset", "mode"], var_name="metric", value_name="value")
    melted = melted[melted["value"].notna()]
    order = ["Full schema", "RAG TF-IDF", "RAG E5", "RAG BM25+E5"]
    datasets = ["BIRD", "KaggleDBQA", "PAUQ", "Spider"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.2), sharey=True)
    for ax, dataset in zip(axes.ravel(), datasets):
        part = melted[melted["dataset"] == dataset]
        sns.barplot(data=part, x="mode", y="value", hue="metric", order=order, ax=ax, palette="Set2")
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("")
        ax.set_ylabel("Metric value" if dataset in {"BIRD", "PAUQ"} else "")
        ax.set_title(dataset)
        ax.tick_params(axis="x", rotation=25)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=7, padding=1)
        if dataset != "Spider":
            ax.get_legend().remove()
    axes.ravel()[-1].legend(title="Metric", loc="lower right", frameon=True)
    fig.suptitle("LLM SQL generation quality by prompt mode", y=0.995, fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "llm_generation_metrics.png", bbox_inches="tight")
    plt.close(fig)


def save_embedding_retrieval_comparison(df: pd.DataFrame) -> None:
    if not EMBEDDING_RESULTS.exists():
        return
    data = json.loads(EMBEDDING_RESULTS.read_text(encoding="utf-8"))
    labels = {"spider": "Spider", "pauq": "PAUQ", "kaggledbqa": "KaggleDBQA", "bird": "BIRD"}
    rows = []
    for _, row in df.iterrows():
        rows.append(
            {
                "dataset": row["dataset"],
                "method": row["method"],
                "table_recall_at_3": row["table_recall_at_3"],
                "column_recall_at_3": row["column_recall_at_3"],
            }
        )
    for metrics in data.get("summary", {}).values():
        rows.append(
            {
                "dataset": labels.get(metrics["dataset"], metrics["dataset"]),
                "method": {"e5_dense": "E5 dense", "bm25_e5_hybrid": "BM25+E5"}.get(metrics["method"], metrics["method"]),
                "table_recall_at_3": metrics["table_recall_at_3"],
                "column_recall_at_3": metrics["column_recall_at_3"],
            }
        )
    comp = pd.DataFrame(rows)
    melted = comp.melt(id_vars=["dataset", "method"], value_vars=["table_recall_at_3", "column_recall_at_3"], var_name="metric", value_name="value")
    metric_labels = {"table_recall_at_3": "Table R@3", "column_recall_at_3": "Column R@3"}
    melted["metric"] = melted["metric"].map(metric_labels)
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    sns.barplot(data=melted[melted["metric"] == "Table R@3"], x="dataset", y="value", hue="method", ax=ax, palette="Set2")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_ylabel("Table Recall@3")
    ax.set_title("Lexical, hybrid, and E5 embedding retrieval")
    ax.legend(title="Retrieval method", loc="lower right", frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7, padding=1)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "embedding_retrieval_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup()
    df = load_rows()
    combined_df = load_combined_retrieval_rows()
    save_table_recall(combined_df)
    save_column_recall(combined_df)
    save_recall_precision(df)
    save_dataset_scale(df)
    save_llm_generation_metrics()
    save_embedding_retrieval_comparison(df)
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
