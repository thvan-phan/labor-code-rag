"""Đo dense retrieval với multilingual-e5-small trên chunk theo khoản."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from bm25_eval import EVAL_DIR, RESULTS, parse_split, read_jsonl

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
MODEL_NAME = "intfloat/multilingual-e5-small"


def main() -> None:
    split = parse_split()
    out = RESULTS / f"dense_e5_small_{split}.json"
    chunks = read_jsonl(CHUNKS)
    questions = [q for q in read_jsonl(EVAL_DIR / f"{split}.jsonl") if q["answerable"]]
    ids = [chunk["id"] for chunk in chunks]

    model = SentenceTransformer(MODEL_NAME)

    # e5 yêu cầu tiền tố passage cho tài liệu và query cho câu hỏi.
    passages = [f"passage: {chunk['text']}" for chunk in chunks]
    passage_vectors = model.encode(
        passages,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    passage_vectors = np.asarray(passage_vectors, dtype="float32")

    # Vector đã chuẩn hóa, nên tích vô hướng bằng độ tương đồng cosine.
    index = faiss.IndexFlatIP(passage_vectors.shape[1])
    index.add(passage_vectors)

    queries = [f"query: {q['question']}" for q in questions]
    query_vectors = np.asarray(
        model.encode(queries, normalize_embeddings=True),
        dtype="float32",
    )
    _, neighbors = index.search(query_vectors, 10)

    hits = 0
    details = []
    for question, row in zip(questions, neighbors):
        top10 = [ids[i] for i in row if i >= 0]
        top5 = top10[:5]
        hit = bool(set(question["gold_ids"]) & set(top5))
        hits += int(hit)
        details.append(
            {
                "id": question["id"],
                "question": question["question"],
                "gold_ids": question["gold_ids"],
                "top5": top5,
                "top10": top10,
                "hit": hit,
            }
        )

    recall = hits / len(questions)
    result = {
        "config": "dense_e5_small",
        "model": MODEL_NAME,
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
