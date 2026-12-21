"""Cắt văn bản hợp nhất Bộ luật Lao động thành một chunk cho mỗi khoản."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from docx import Document

ROOT = Path(__file__).resolve().parents[2]
DOCX = ROOT / "data" / "raw" / "18-vbhn-vpqh.docx"
OUT = ROOT / "data" / "processed" / "chunks.jsonl"

CHAPTER_RE = re.compile(r"^Chương\s+([IVXLC]+)$", re.IGNORECASE)
ARTICLE_RE = re.compile(r"^Điều\s+(\d+)\.\s*(.*)$")
CLAUSE_RE = re.compile(r"^(\d+[a-z]?)\.\s+(.*)$")


def nfc(text: str) -> str:
    """Đưa chữ có dấu về một dạng Unicode để tìm kiếm khớp được."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ")
    return re.sub(r"[ \t]+", " ", text).strip()


@dataclass
class Clause:
    label: str
    parts: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return nfc(" ".join(self.parts))


@dataclass
class Article:
    chapter: str
    number: int
    title: str
    intro: list[str] = field(default_factory=list)
    clauses: list[Clause] = field(default_factory=list)

    def full_text(self) -> str:
        bits = [f"Điều {self.number}. {self.title}".strip()]
        bits.extend(self.intro)
        for clause in self.clauses:
            bits.append(f"{clause.label}. {clause.text}")
        return nfc(" ".join(bits))


def read_paragraphs(path: Path) -> list[str]:
    doc = Document(path)
    lines = []
    for para in doc.paragraphs:
        # Số chú thích được lưu dạng chữ trên đầu, ví dụ "1.4" thực ra là khoản 1.
        text = "".join(run.text for run in para.runs if not run.font.superscript)
        text = nfc(text)
        if text:
            lines.append(text)
    return lines


def parse_articles(path: Path = DOCX) -> list[Article]:
    articles: list[Article] = []
    chapter = ""
    current: Article | None = None
    clause: Clause | None = None
    in_quote = False
    started = False

    def close_clause() -> None:
        nonlocal clause
        if current is not None and clause is not None:
            current.clauses.append(clause)
        clause = None

    def close_article() -> None:
        nonlocal current
        close_clause()
        if current is not None:
            articles.append(current)
        current = None

    for line in read_paragraphs(path):
        if not started:
            if CHAPTER_RE.match(line):
                started = True
            else:
                continue

        chapter_match = CHAPTER_RE.match(line)
        if chapter_match and not in_quote:
            close_article()
            chapter = chapter_match.group(1).upper()
            continue

        if line.startswith("Mục ") and not in_quote:
            close_article()
            continue

        # Dòng tên chương nằm sau "Chương I" và trước điều đầu tiên.
        if current is None and not ARTICLE_RE.match(line):
            continue

        article_match = ARTICLE_RE.match(line)
        # Điều 219 trích nguyên điều của luật khác trong dấu ngoặc kép.
        # Những dòng đó vẫn thuộc Điều 219.
        if article_match and not in_quote:
            close_article()
            current = Article(chapter=chapter, number=int(article_match.group(1)), title=article_match.group(2))
            continue

        if current is None:
            continue

        if line.startswith("“"):
            in_quote = True

        clause_match = None if in_quote else CLAUSE_RE.match(line)
        if clause_match:
            close_clause()
            clause = Clause(label=clause_match.group(1), parts=[clause_match.group(2)])
        elif clause is not None:
            clause.parts.append(line)
        else:
            current.intro.append(line)

        if in_quote and ("”" in line):
            in_quote = False

    close_article()
    return articles


def build_chunks(articles: list[Article]) -> list[dict]:
    chunks = []
    for article in articles:
        if not article.clauses:
            chunks.append(
                {
                    "id": f"Đ{article.number}",
                    "chapter": article.chapter,
                    "article": article.number,
                    "clause": None,
                    "text": article.full_text(),
                }
            )
            continue

        intro = nfc(" ".join(article.intro))
        for clause in article.clauses:
            # Gắn tên điều để khoản ngắn vẫn có ngữ cảnh.
            prefix = f"Điều {article.number}. {article.title}."
            if intro:
                prefix = f"{prefix} {intro}"
            label = clause.label
            chunks.append(
                {
                    "id": f"Đ{article.number}.K{label}",
                    "chapter": article.chapter,
                    "article": article.number,
                    "clause": int(label) if label.isdigit() else label,
                    "text": nfc(f"{prefix} Khoản {label}. {clause.text}"),
                }
            )
    return chunks


def main() -> None:
    articles = parse_articles()
    numbers = [article.number for article in articles]
    if numbers != list(range(1, 221)):
        raise SystemExit(f"Cần đủ Điều 1 đến Điều 220, đang có {len(numbers)} điều.")

    chunks = build_chunks(articles)
    ids = [chunk["id"] for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise SystemExit("Có id chunk bị trùng.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"articles={len(articles)} chunks={len(chunks)}")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
