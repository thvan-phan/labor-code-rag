import json
from pathlib import Path

import pytest

from ingest import build_chunks, parse_articles

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def articles():
    return parse_articles()


@pytest.fixture(scope="module")
def chunks():
    return read_jsonl(CHUNKS)


def test_articles_cover_1_to_220(articles):
    assert [article.number for article in articles] == list(range(1, 221))


def test_chunks_cover_articles_1_to_220(chunks):
    assert sorted({chunk["article"] for chunk in chunks}) == list(range(1, 221))


def test_chunk_ids_are_unique(chunks, articles):
    saved_ids = [chunk["id"] for chunk in chunks]
    built_ids = [chunk["id"] for chunk in build_chunks(articles)]
    assert len(saved_ids) == len(set(saved_ids))
    assert len(built_ids) == len(set(built_ids))


def test_chunks_are_not_empty(chunks, articles):
    assert all(chunk["text"].strip() for chunk in chunks)
    assert all(chunk["text"].strip() for chunk in build_chunks(articles))


@pytest.mark.parametrize("filename", ["dev.jsonl", "test.jsonl"])
def test_gold_ids_exist_in_chunks(chunks, filename):
    chunk_ids = {chunk["id"] for chunk in chunks}
    questions = read_jsonl(ROOT / "data" / "eval" / filename)
    missing = [
        (question["id"], gold_id)
        for question in questions
        for gold_id in question["gold_ids"]
        if gold_id not in chunk_ids
    ]
    assert missing == []
