"""Đo BM25 trên chunk theo khoản bằng tập dev."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from rank_bm25 import BM25Okapi
from underthesea import word_tokenize

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
DEV = ROOT / "data" / "eval" / "dev.jsonl"
OUT = ROOT / "eval" / "results" / "bm25_clause_dev.json"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower()
    # Tách từ ghép: "cao đẳng" thành "cao_đẳng".
    tokens = word_tokenize(text, format="text").split()
    return [token for token in tokens if re.search(r"\w", token)]


def main() -> None:
    chunks = read_jsonl(CHUNKS)
    questions = [q for q in read_jsonl(DEV) if q["answerable"]]

    ids = [chunk["id"] for chunk in chunks]
    index = BM25Okapi([tokenize(chunk["text"]) for chunk in chunks])

    hits = 0
    details = []
    for question in questions:
        scores = index.get_scores(tokenize(question["question"]))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], ids[i]))
        top10 = [ids[i] for i in order[:10]]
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
        "config": "bm25_clause",
        "split": "dev",
        "n_answerable": len(questions),
        "hits": hits,
        "recall@5": recall,
        "misses": [row for row in details if not row["hit"]],
        "details": details,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"answerable={len(questions)} hits={hits} Recall@5={recall:.4f}")
    for row in result["misses"]:
        print(f"miss {row['id']} gold={row['gold_ids']} top5={row['top5']}")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
