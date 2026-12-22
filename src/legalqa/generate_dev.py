"""Sinh JSON bằng Groq cho cả 30 câu dev, sau hybrid RRF và reranker."""

from __future__ import annotations

import json
import time
from pathlib import Path

import faiss
import numpy as np
from dotenv import dotenv_values
from groq import Groq, RateLimitError
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from bm25_eval import read_jsonl, tokenize
from hybrid_eval import CANDIDATES, RRF_K, rrf, top_ids
from rerank_eval import EMBED_MODEL, RERANK_MODEL, RERANK_POOL

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
DEV = ROOT / "data" / "eval" / "dev.jsonl"
OUT = ROOT / "eval" / "results" / "generate_dev.json"
# Giãn các lần gọi để nằm dưới giới hạn request và token mỗi phút.
REQUEST_INTERVAL = 10.0
MODEL = "openai/gpt-oss-120b"

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
        "abstain": {"type": "boolean"},
    },
    "required": ["answer", "citations", "abstain"],
    "additionalProperties": False,
}

SYSTEM = """Bạn trả lời câu hỏi về Bộ luật Lao động Việt Nam.
Chỉ dùng nội dung các khoản được cung cấp.
citations chỉ được chứa id của các khoản được cung cấp và thực sự là căn cứ cho câu trả lời.
Nếu các khoản được cung cấp không đủ để trả lời, đặt abstain = true, citations = [] và answer nói rằng không đủ căn cứ.
Trả lời ngắn gọn bằng tiếng Việt."""


def apply_citation_guard(output: dict, retrieved: list[str]) -> dict:
    """Chỉ giữ citation nằm trong top-5, và bỏ citation khi model từ chối trả lời."""
    guarded = dict(output)
    if guarded["abstain"]:
        guarded["citations"] = []
    else:
        guarded["citations"] = [doc_id for doc_id in guarded["citations"] if doc_id in retrieved]
    return guarded


def retrieve_all(questions: list[dict], chunks: list[dict]) -> dict[str, list[str]]:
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

    retrieved = {}
    for question in questions:
        text = question["question"]
        bm25_top = top_ids(bm25.get_scores(tokenize(text)), ids, CANDIDATES)
        query_vector = np.asarray(
            embedder.encode([f"query: {text}"], normalize_embeddings=True),
            dtype="float32",
        )
        _, neighbors = dense_index.search(query_vector, CANDIDATES)
        dense_top = [ids[i] for i in neighbors[0] if i >= 0]

        pool = rrf([bm25_top, dense_top], k=RRF_K)[:RERANK_POOL]
        scores = reranker.predict(
            [(text, text_by_id[doc_id]) for doc_id in pool],
            batch_size=4,
            show_progress_bar=False,
        )
        ranked = [
            doc_id
            for doc_id, _ in sorted(zip(pool, scores), key=lambda item: (-float(item[1]), item[0]))
        ]
        retrieved[question["id"]] = ranked[:5]
        print(f"retrieved {question['id']}: {ranked[:5]}", flush=True)
    return retrieved


def generate(client: Groq, question: str, retrieved: list[str], text_by_id: dict[str, str]):
    context = "\n\n".join(f"[{doc_id}]\n{text_by_id[doc_id]}" for doc_id in retrieved)
    user = f"Các khoản:\n{context}\n\nCâu hỏi: {question}"
    started = time.perf_counter()
    for attempt in range(2):
        try:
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
            break
        except RateLimitError:
            if attempt == 1:
                raise
            print("rate limit, chờ 60 giây rồi thử lại", flush=True)
            time.sleep(60)
    return response, time.perf_counter() - started


def save(rows: list[dict]) -> None:
    result = {"split": "dev", "model": MODEL, "n_questions": len(rows), "details": rows}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    api_key = (dotenv_values(ROOT / ".env").get("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise SystemExit("Thiếu GROQ_API_KEY trong .env")

    questions = read_jsonl(DEV)
    chunks = read_jsonl(CHUNKS)
    text_by_id = {row["id"]: row["text"] for row in chunks}
    retrieved_by_id = retrieve_all(questions, chunks)

    client = Groq(api_key=api_key)
    rows = []
    OUT.parent.mkdir(parents=True, exist_ok=True)
    last_call = 0.0
    for question in questions:
        wait = REQUEST_INTERVAL - (time.perf_counter() - last_call)
        if wait > 0:
            time.sleep(wait)
        last_call = time.perf_counter()

        retrieved = retrieved_by_id[question["id"]]
        response, latency = generate(client, question["question"], retrieved, text_by_id)
        raw_output = json.loads(response.choices[0].message.content)
        output = apply_citation_guard(raw_output, retrieved)
        usage = response.usage
        row = {
            "id": question["id"],
            "question": question["question"],
            "answerable": question["answerable"],
            "gold_ids": question["gold_ids"],
            "answer": output["answer"],
            "citations": output["citations"],
            "abstain": output["abstain"],
            "retrieved": retrieved,
            # Ghi citation gốc nằm ngoài top-5 để còn thấy model đã vi phạm.
            "citations_outside_retrieved": [
                doc_id for doc_id in raw_output["citations"] if doc_id not in retrieved
            ],
            "generation_latency_seconds": round(latency, 3),
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
        }
        rows.append(row)
        save(rows)
        print(
            f"{row['id']} answerable={row['answerable']} abstain={row['abstain']} "
            f"citations={row['citations']} | {row['answer']}",
            flush=True,
        )

    print(f"questions={len(rows)} wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
