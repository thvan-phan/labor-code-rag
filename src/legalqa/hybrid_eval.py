"""Trộn BM25 theo khoản và dense e5-small bằng RRF, đo trên tập dev."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from bm25_eval import EVAL_DIR, RESULTS, parse_split, read_jsonl, tokenize

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
MODEL_NAME = "intfloat/multilingual-e5-small"
CANDIDATES = 20
RRF_K = 60


def top_ids(scores: np.ndarray, ids: list[str], n: int) -> list[str]:
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), ids[i]))
    return [ids[i] for i in order[:n]]


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def main() -> None:
    split = parse_split()
    out = RESULTS / f"hybrid_rrf_{split}.json"
    chunks = read_jsonl(CHUNKS)
    questions = [q for q in read_jsonl(EVAL_DIR / f"{split}.jsonl") if q["answerable"]]
    ids = [chunk["id"] for chunk in chunks]

    bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in chunks])

    model = SentenceTransformer(MODEL_NAME)
    passage_vectors = np.asarray(
        model.encode(
            [f"passage: {chunk['text']}" for chunk in chunks],
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype="float32",
    )
    dense_index = faiss.IndexFlatIP(passage_vectors.shape[1])
    dense_index.add(passage_vectors)

    hits = 0
    details = []
    for question in questions:
        bm25_top = top_ids(bm25.get_scores(tokenize(question["question"])), ids, CANDIDATES)

        query_vector = np.asarray(
            model.encode([f"query: {question['question']}"], normalize_embeddings=True),
            dtype="float32",
        )
        _, neighbors = dense_index.search(query_vector, CANDIDATES)
        dense_top = [ids[i] for i in neighbors[0] if i >= 0]

        fused = rrf([bm25_top, dense_top])
        top10 = fused[:10]
        top5 = top10[:5]
        hit = bool(set(question["gold_ids"]) & set(top5))
        hits += int(hit)
        details.append(
            {
                "id": question["id"],
                "question": question["question"],
                "gold_ids": question["gold_ids"],
                "bm25_top20": bm25_top,
                "dense_top20": dense_top,
                "top5": top5,
                "top10": top10,
                "hit": hit,
            }
        )

    recall = hits / len(questions)
    result = {
        "config": "hybrid_rrf",
        "rrf_k": RRF_K,
        "candidates_per_retriever": CANDIDATES,
        "split": split,
        "level": "clause",
        "n_answerable": len(questions),
        "hits": hits,
        "recall@5": recall,
        "misses": [row for row in details if not row["hit"]],
        "details": details,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"answerable={len(questions)} hits={hits} Recall@5={recall:.4f}")
    for row in result["misses"]:
        print(f"miss {row['id']} gold={row['gold_ids']} top5={row['top5']}")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
