"""API demo: POST /ask trả về answer, citations, abstain và retrieved."""

from __future__ import annotations

import json
import threading
from contextlib import asynccontextmanager

import faiss
import numpy as np
from dotenv import dotenv_values
from fastapi import FastAPI, HTTPException
from groq import APIError, Groq
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from bm25_eval import read_jsonl, tokenize
from generate_dev import MODEL, SCHEMA, SYSTEM, apply_citation_guard
from hybrid_eval import CANDIDATES, RRF_K, rrf, top_ids
from rerank_eval import EMBED_MODEL, RERANK_MODEL, RERANK_POOL, CHUNKS, ROOT


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    abstain: bool
    retrieved: list[str]


class Pipeline:
    """Giữ model và chỉ mục đã tải để dùng lại cho mọi câu hỏi."""

    def __init__(self) -> None:
        api_key = (dotenv_values(ROOT / ".env").get("GROQ_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("Thiếu GROQ_API_KEY trong .env")
        self.client = Groq(api_key=api_key)

        chunks = read_jsonl(CHUNKS)
        self.ids = [chunk["id"] for chunk in chunks]
        self.text_by_id = {chunk["id"]: chunk["text"] for chunk in chunks}
        self.bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in chunks])

        self.embedder = SentenceTransformer(EMBED_MODEL)
        passage_vectors = np.asarray(
            self.embedder.encode(
                [f"passage: {chunk['text']}" for chunk in chunks],
                batch_size=16,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype="float32",
        )
        self.dense_index = faiss.IndexFlatIP(passage_vectors.shape[1])
        self.dense_index.add(passage_vectors)
        self.reranker = CrossEncoder(RERANK_MODEL, max_length=512)
        self.lock = threading.Lock()

    def retrieve(self, question: str) -> list[str]:
        with self.lock:
            bm25_top = top_ids(self.bm25.get_scores(tokenize(question)), self.ids, CANDIDATES)
            query_vector = np.asarray(
                self.embedder.encode([f"query: {question}"], normalize_embeddings=True),
                dtype="float32",
            )
            _, neighbors = self.dense_index.search(query_vector, CANDIDATES)
            dense_top = [self.ids[i] for i in neighbors[0] if i >= 0]

            pool = rrf([bm25_top, dense_top], k=RRF_K)[:RERANK_POOL]
            scores = self.reranker.predict(
                [(question, self.text_by_id[doc_id]) for doc_id in pool],
                batch_size=4,
                show_progress_bar=False,
            )
        ranked = [
            doc_id
            for doc_id, _ in sorted(zip(pool, scores), key=lambda item: (-float(item[1]), item[0]))
        ]
        # Groq chỉ nhận top-5 sau reranker.
        return ranked[:5]

    def answer(self, question: str) -> AskResponse:
        retrieved = self.retrieve(question)
        context = "\n\n".join(f"[{doc_id}]\n{self.text_by_id[doc_id]}" for doc_id in retrieved)
        response = self.client.chat.completions.create(
            model=MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Các khoản:\n{context}\n\nCâu hỏi: {question}"},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "legal_answer", "strict": True, "schema": SCHEMA},
            },
        )
        raw_output = json.loads(response.choices[0].message.content)
        output = apply_citation_guard(raw_output, retrieved)
        return AskResponse(
            answer=output["answer"],
            citations=output["citations"],
            abstain=output["abstain"],
            retrieved=retrieved,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tải model một lần khi API khởi động.
    app.state.pipeline = Pipeline()
    yield


app = FastAPI(title="labor-rag-eval", lifespan=lifespan)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Câu hỏi không được để trống.")
    try:
        return app.state.pipeline.answer(question)
    except APIError as exc:
        raise HTTPException(status_code=502, detail="Không gọi được dịch vụ sinh câu trả lời.") from exc
