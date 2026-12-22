"""Đo BM25 trên chunk theo khoản bằng tập dev hoặc test."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

from rank_bm25 import BM25Okapi
from underthesea import word_tokenize

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
EVAL_DIR = ROOT / "data" / "eval"
RESULTS = ROOT / "eval" / "results"


def parse_split() -> str:
    parser = argparse.ArgumentParser()
    # Mặc định là dev để lệnh cũ vẫn chấm tập dev.
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    return parser.parse_args().split


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower()
    # Tách từ ghép: "cao đẳng" thành "cao_đẳng".
    tokens = word_tokenize(text, format="text").split()
    return [token for token in tokens if re.search(r"\w", token)]


def main() -> None:
    split = parse_split()
    out = RESULTS / f"bm25_clause_{split}.json"
    chunks = read_jsonl(CHUNKS)
    questions = [q for q in read_jsonl(EVAL_DIR / f"{split}.jsonl") if q["answerable"]]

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
        "split": split,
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
