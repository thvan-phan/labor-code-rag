"""Sinh JSON bằng Groq cho một câu dev, dùng top-5 đã lưu sau reranker."""

from __future__ import annotations

import json
import time
from pathlib import Path

from dotenv import dotenv_values
from groq import Groq

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
DEV = ROOT / "data" / "eval" / "dev.jsonl"
RERANK = ROOT / "eval" / "results" / "hybrid_rerank_dev.json"
OUT = ROOT / "eval" / "results" / "generate_one_dev.json"
QUESTION_ID = "d04"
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


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    api_key = (dotenv_values(ROOT / ".env").get("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise SystemExit("Thiếu GROQ_API_KEY trong .env")

    question = next(row for row in read_jsonl(DEV) if row["id"] == QUESTION_ID)
    rerank = json.loads(RERANK.read_text(encoding="utf-8"))
    retrieved = next(row for row in rerank["details"] if row["id"] == QUESTION_ID)["top5"]
    text_by_id = {row["id"]: row["text"] for row in read_jsonl(CHUNKS)}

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
        "split": "dev",
        "model": MODEL,
        "gold_ids": question["gold_ids"],
        "answer": output["answer"],
        "citations": output["citations"],
        "abstain": output["abstain"],
        "retrieved": retrieved,
        "citations_outside_retrieved": outside,
        "latency_seconds": round(latency, 3),
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
