"""Tổng hợp metric trên tập dev hoặc test từ các file kết quả đã lưu."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "eval" / "results"

RETRIEVAL_NAMES = [
    "bm25_article",
    "bm25_clause",
    "dense_e5_small",
    "hybrid_rrf",
    "hybrid_rerank",
]

# Gói Groq miễn phí: đơn giá bằng 0. Retrieval chạy trên máy, tính là 0 đồng.
PRICE_PER_MILLION_INPUT_USD = 0.0
PRICE_PER_MILLION_OUTPUT_USD = 0.0


def parse_split() -> str:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    return parser.parse_args().split


def load(name: str, split: str) -> dict:
    path = RESULTS / name
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("split") != split:
        raise SystemExit(f"{name} không phải kết quả của tập {split}.")
    return data


def ndcg_at_10(ranked: list[str], gold: list[str]) -> float:
    gold_set = set(gold)
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked[:10], start=1)
        if doc_id in gold_set
    )
    ideal_hits = min(len(gold_set), 10)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def retrieval_metrics(data: dict) -> dict:
    rows = data["details"]
    missing = [row["id"] for row in rows if "top10" not in row]
    if missing:
        raise SystemExit(f"{data['config']}: thiếu top10 cho {missing}")

    hits = sum(bool(set(row["gold_ids"]) & set(row["top10"][:5])) for row in rows)
    ndcg = [ndcg_at_10(row["top10"], row["gold_ids"]) for row in rows]
    return {
        "level": data.get("level", "clause"),
        "n_answerable": len(rows),
        "recall@5": hits / len(rows),
        "ndcg@10": sum(ndcg) / len(ndcg),
    }


def generation_metrics(data: dict) -> dict:
    rows = data["details"]
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]

    # Câu abstain không vào mẫu số của citation precision.
    cited = [row for row in rows if not row["abstain"]]
    n_cited = sum(len(row["citations"]) for row in cited)
    n_correct = sum(len(set(row["citations"]) & set(row["gold_ids"])) for row in cited)

    n_gold = sum(len(set(row["gold_ids"])) for row in answerable)
    n_gold_cited = sum(len(set(row["citations"]) & set(row["gold_ids"])) for row in answerable)

    refused_unanswerable = sum(row["abstain"] for row in unanswerable)
    refused_answerable = sum(row["abstain"] for row in answerable)

    return {
        "n_questions": len(rows),
        "citation_precision": n_correct / n_cited if n_cited else None,
        "citation_precision_counts": {"correct_cited_ids": n_correct, "cited_ids": n_cited},
        "citation_recall": n_gold_cited / n_gold if n_gold else None,
        "citation_recall_counts": {"gold_ids_cited": n_gold_cited, "gold_ids": n_gold},
        "abstain_accuracy": refused_unanswerable / len(unanswerable) if unanswerable else None,
        "abstain_counts": {"refused": refused_unanswerable, "unanswerable": len(unanswerable)},
        "false_refusal_rate": refused_answerable / len(answerable) if answerable else None,
        "false_refusal_counts": {"refused": refused_answerable, "answerable": len(answerable)},
        "citations_outside_retrieved": [
            row["id"] for row in rows if row.get("citations_outside_retrieved")
        ],
    }


def percentiles(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "p50": round(float(np.percentile(array, 50)), 4),
        "p95": round(float(np.percentile(array, 95)), 4),
    }


def latency_metrics(retrieval: dict, generation: dict) -> dict:
    retrieval_by_id = {row["id"]: row for row in retrieval["details"]}
    generation_rows = generation["details"]
    missing = [row["id"] for row in generation_rows if row["id"] not in retrieval_by_id]
    if missing:
        raise SystemExit(f"Thiếu thời gian truy xuất cho {missing}")

    retrieval_times = [retrieval_by_id[row["id"]]["retrieval_seconds"] for row in generation_rows]
    generation_times = [row["generation_latency_seconds"] for row in generation_rows]
    end_to_end = [r + g for r, g in zip(retrieval_times, generation_times)]

    return {
        "n_questions": len(generation_rows),
        "retrieval_seconds": percentiles(retrieval_times),
        "rerank_seconds": percentiles(
            [retrieval_by_id[row["id"]]["rerank_seconds"] for row in generation_rows]
        ),
        "generation_seconds": percentiles(generation_times),
        "end_to_end_seconds": percentiles(end_to_end),
        "setup_seconds": retrieval["setup_seconds"],
        "note": (
            "Đầu-cuối = truy xuất (BM25 + dense + RRF + rerank) + gọi Groq. "
            "Không gồm thời gian tải model và thời gian chờ giữa các request."
        ),
    }


def cost_metrics(generation: dict) -> dict:
    rows = generation["details"]
    prompt = sum(row["prompt_tokens"] for row in rows)
    completion = sum(row["completion_tokens"] for row in rows)
    total_cost = (
        prompt * PRICE_PER_MILLION_INPUT_USD + completion * PRICE_PER_MILLION_OUTPUT_USD
    ) / 1_000_000
    return {
        "model": generation["model"],
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "avg_prompt_tokens": round(prompt / len(rows), 1),
        "avg_completion_tokens": round(completion / len(rows), 1),
        "price_per_million_input_usd": PRICE_PER_MILLION_INPUT_USD,
        "price_per_million_output_usd": PRICE_PER_MILLION_OUTPUT_USD,
        "estimated_cost_per_query_usd": total_cost / len(rows),
        "note": "Gói Groq miễn phí có đơn giá 0. Retrieval local tính là 0 đồng.",
    }


def main() -> None:
    split = parse_split()
    out = RESULTS / f"summary_{split}.json"
    retrieval = {
        name: retrieval_metrics(load(f"{name}_{split}.json", split)) for name in RETRIEVAL_NAMES
    }
    generation = load(f"generate_{split}.json", split)
    latency = load(f"latency_retrieval_{split}.json", split)

    summary = {
        "split": split,
        "retrieval": retrieval,
        "generation": generation_metrics(generation),
        "latency": latency_metrics(latency, generation),
        "cost": cost_metrics(generation),
    }
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Retrieval trên {split}")
    for name, metric in retrieval.items():
        print(
            f"  {name:15s} level={metric['level']:7s} "
            f"Recall@5={metric['recall@5']:.4f} nDCG@10={metric['ndcg@10']:.4f}"
        )
    gen = summary["generation"]
    print(f"Generation trên {split}")
    print(f"  citation precision={gen['citation_precision']:.4f} {gen['citation_precision_counts']}")
    print(f"  citation recall={gen['citation_recall']:.4f} {gen['citation_recall_counts']}")
    print(f"  abstain accuracy={gen['abstain_accuracy']:.4f} {gen['abstain_counts']}")
    print(f"  false refusal rate={gen['false_refusal_rate']:.4f} {gen['false_refusal_counts']}")
    lat = summary["latency"]
    print("Latency, giây")
    for key in ["retrieval_seconds", "rerank_seconds", "generation_seconds", "end_to_end_seconds"]:
        print(f"  {key:22s} p50={lat[key]['p50']:.4f} p95={lat[key]['p95']:.4f}")
    cost = summary["cost"]
    print(
        f"Cost/query={cost['estimated_cost_per_query_usd']:.4f} USD, "
        f"avg tokens in={cost['avg_prompt_tokens']} out={cost['avg_completion_tokens']}"
    )
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
