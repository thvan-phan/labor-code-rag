"""Đo BM25 trên cả điều bằng tập dev hoặc test, chấm ở mức điều."""

from __future__ import annotations

import json
from pathlib import Path

from rank_bm25 import BM25Okapi

from ingest import parse_articles
from bm25_eval import EVAL_DIR, RESULTS, parse_split, read_jsonl, tokenize

ROOT = Path(__file__).resolve().parents[2]
ARTICLES = ROOT / "data" / "processed" / "articles.jsonl"


def write_articles() -> list[dict]:
    rows = [
        {
            "id": f"Đ{article.number}",
            "chapter": article.chapter,
            "article": article.number,
            "clause": None,
            "text": article.full_text(),
        }
        for article in parse_articles()
    ]
    if [row["article"] for row in rows] != list(range(1, 221)):
        raise SystemExit("Cần đủ Điều 1 đến Điều 220.")
    ARTICLES.parent.mkdir(parents=True, exist_ok=True)
    with ARTICLES.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def article_id(chunk_id: str) -> str:
    # Đ25.K2 -> Đ25, để chấm ở mức điều.
    return chunk_id.split(".K", 1)[0]


def main() -> None:
    split = parse_split()
    out = RESULTS / f"bm25_article_{split}.json"
    articles = write_articles()
    questions = [q for q in read_jsonl(EVAL_DIR / f"{split}.jsonl") if q["answerable"]]

    ids = [row["id"] for row in articles]
    index = BM25Okapi([tokenize(row["text"]) for row in articles])

    hits = 0
    details = []
    for question in questions:
        scores = index.get_scores(tokenize(question["question"]))
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], ids[i]))
        top10 = [ids[i] for i in order[:10]]
        top5 = top10[:5]
        gold = sorted({article_id(item) for item in question["gold_ids"]})
        hit = bool(set(gold) & set(top5))
        hits += int(hit)
        details.append(
            {
                "id": question["id"],
                "question": question["question"],
                "gold_ids": gold,
                "top5": top5,
                "top10": top10,
                "hit": hit,
            }
        )

    recall = hits / len(questions)
    result = {
        "config": "bm25_article",
        "split": split,
        "level": "article",
        "n_answerable": len(questions),
        "hits": hits,
        "recall@5": recall,
        "misses": [row for row in details if not row["hit"]],
        "details": details,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"articles={len(articles)}")
    print(f"answerable={len(questions)} hits={hits} Recall@5={recall:.4f}")
    for row in result["misses"]:
        print(f"miss {row['id']} gold={row['gold_ids']} top5={row['top5']}")
    print(f"wrote {ARTICLES.relative_to(ROOT)}")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
