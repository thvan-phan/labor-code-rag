"""Chấm lại ứng viên hybrid RRF bằng bge-reranker-v2-m3 trên tập dev."""

from __future__ import annotations

import json
import time
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from bm25_eval import EVAL_DIR, RESULTS, parse_split, read_jsonl, tokenize
from hybrid_eval import CANDIDATES, RRF_K, rrf, top_ids

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_POOL = 20


def main() -> None:
    split = parse_split()
    out = RESULTS / f"hybrid_rerank_{split}.json"
    latency_out = RESULTS / f"latency_retrieval_{split}.json"
    setup_started = time.perf_counter()
    chunks = read_jsonl(CHUNKS)
    all_questions = read_jsonl(EVAL_DIR / f"{split}.jsonl")
    questions = [q for q in all_questions if q["answerable"]]
    ids = [chunk["id"] for chunk in chunks]
    text_by_id = {chunk["id"]: chunk["text"] for chunk in chunks}

    bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in chunks])

    embedder = SentenceTransformer(EMBED_MODEL)
    passage_vectors = np.asarray(
        embedder.encode(
            [f"passage: {chunk['text']}" for chunk in chunks],
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype="float32",
    )
    dense_index = faiss.IndexFlatIP(passage_vectors.shape[1])
    dense_index.add(passage_vectors)

    reranker = CrossEncoder(RERANK_MODEL, max_length=512)
    setup_seconds = time.perf_counter() - setup_started

    hits = 0
    details = []
    latency_rows = []
    # Đo thời gian truy xuất cho cả câu không trả lời được, vì độ trễ đầu-cuối tính trên mọi câu.
    for question in all_questions:
        started = time.perf_counter()
        bm25_top = top_ids(bm25.get_scores(tokenize(question["question"])), ids, CANDIDATES)
        bm25_done = time.perf_counter()
        query_vector = np.asarray(
            embedder.encode([f"query: {question['question']}"], normalize_embeddings=True),
            dtype="float32",
        )
        _, neighbors = dense_index.search(query_vector, CANDIDATES)
        dense_top = [ids[i] for i in neighbors[0] if i >= 0]
        dense_done = time.perf_counter()

        # Reranker chỉ đọc nhóm đầu sau khi trộn, để giảm bộ nhớ và thời gian.
        pool = rrf([bm25_top, dense_top], k=RRF_K)[:RERANK_POOL]
        fused_done = time.perf_counter()
        pairs = [(question["question"], text_by_id[doc_id]) for doc_id in pool]
        scores = reranker.predict(pairs, batch_size=4, show_progress_bar=False)
        ranked = [
            doc_id
            for doc_id, _ in sorted(
                zip(pool, scores),
                key=lambda item: (-float(item[1]), item[0]),
            )
        ]
        finished = time.perf_counter()
        latency_rows.append(
            {
                "id": question["id"],
                "answerable": question["answerable"],
                "bm25_seconds": round(bm25_done - started, 4),
                "dense_seconds": round(dense_done - bm25_done, 4),
                "rrf_seconds": round(fused_done - dense_done, 4),
                "rerank_seconds": round(finished - fused_done, 4),
                "retrieval_seconds": round(finished - started, 4),
            }
        )

        if not question["answerable"]:
            continue

        top10 = ranked[:10]
        top5 = top10[:5]
        hit = bool(set(question["gold_ids"]) & set(top5))
        hits += int(hit)
        details.append(
            {
                "id": question["id"],
                "question": question["question"],
                "gold_ids": question["gold_ids"],
                "rrf_pool": pool,
                "top5": top5,
                "top10": top10,
                "hit": hit,
            }
        )

    recall = hits / len(questions)
    result = {
        "config": "hybrid_rerank",
        "reranker": RERANK_MODEL,
        "rrf_k": RRF_K,
        "rerank_pool": RERANK_POOL,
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

    latency_result = {
        "config": "hybrid_rerank",
        "split": split,
        "n_questions": len(latency_rows),
        "setup_seconds": round(setup_seconds, 3),
        "setup_note": "Thời gian tải model và dựng chỉ mục, không tính vào độ trễ từng câu.",
        "details": latency_rows,
    }
    latency_out.write_text(
        json.dumps(latency_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"answerable={len(questions)} hits={hits} Recall@5={recall:.4f}")
    for row in result["misses"]:
        print(f"miss {row['id']} gold={row['gold_ids']} top5={row['top5']}")
    print(f"wrote {out.relative_to(ROOT)}")
    print(f"wrote {latency_out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
