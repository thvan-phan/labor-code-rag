"""Sinh JSON bằng Groq cho câu dev d25, câu không có đáp án trong luật."""

from __future__ import annotations

import json
import time
from pathlib import Path

import faiss
import numpy as np
from dotenv import dotenv_values
from groq import Groq
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from bm25_eval import read_jsonl, tokenize
from generate_one import MODEL, SCHEMA, SYSTEM
from hybrid_eval import CANDIDATES, RRF_K, rrf, top_ids
from rerank_eval import EMBED_MODEL, RERANK_MODEL, RERANK_POOL

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
DEV = ROOT / "data" / "eval" / "dev.jsonl"
OUT = ROOT / "eval" / "results" / "generate_abstain_dev.json"
QUESTION_ID = "d25"


def retrieve_top5(question: str, chunks: list[dict]) -> list[str]:
    ids = [chunk["id"] for chunk in chunks]
    text_by_id = {chunk["id"]: chunk["text"] for chunk in chunks}

    bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in chunks])
    bm25_top = top_ids(bm25.get_scores(tokenize(question)), ids, CANDIDATES)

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
    query_vector = np.asarray(
        embedder.encode([f"query: {question}"], normalize_embeddings=True),
        dtype="float32",
    )
    _, neighbors = dense_index.search(query_vector, CANDIDATES)
    dense_top = [ids[i] for i in neighbors[0] if i >= 0]

    pool = rrf([bm25_top, dense_top], k=RRF_K)[:RERANK_POOL]
    reranker = CrossEncoder(RERANK_MODEL, max_length=512)
    scores = reranker.predict(
        [(question, text_by_id[doc_id]) for doc_id in pool],
        batch_size=4,
        show_progress_bar=False,
    )
    ranked = [
        doc_id
        for doc_id, _ in sorted(zip(pool, scores), key=lambda item: (-float(item[1]), item[0]))
    ]
    return ranked[:5]


def main() -> None:
    api_key = (dotenv_values(ROOT / ".env").get("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise SystemExit("Thiếu GROQ_API_KEY trong .env")

    question = next(row for row in read_jsonl(DEV) if row["id"] == QUESTION_ID)
    chunks = read_jsonl(CHUNKS)
    text_by_id = {row["id"]: row["text"] for row in chunks}
    retrieved = retrieve_top5(question["question"], chunks)

    context = "\n\n".join(f"[{doc_id}]\n{text_by_id[doc_id]}" for doc_id in retrieved)
    user = f"Các khoản:\n{context}\n\nCâu hỏi: {question['question']}"

    client = Groq(api_key=api_key)
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "legal_answer", "strict": True, "schema": SCHEMA},
        },
    )
    latency = time.perf_counter() - started

    output = json.loads(response.choices[0].message.content)
    outside = [doc_id for doc_id in output["citations"] if doc_id not in retrieved]
    usage = response.usage

    result = {
        "id": question["id"],
        "question": question["question"],
        "answerable": question["answerable"],
        "split": "dev",
        "model": MODEL,
        "gold_ids": question["gold_ids"],
        "answer": output["answer"],
        "citations": output["citations"],
        "abstain": output["abstain"],
        "retrieved": retrieved,
        "citations_outside_retrieved": outside,
        "generation_latency_seconds": round(latency, 3),
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
