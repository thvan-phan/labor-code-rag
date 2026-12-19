# labor-rag-eval

Hỏi đáp có căn cứ trên Bộ luật Lao động. Với một câu hỏi tiếng Việt, hệ thống tìm đúng điều/khoản, trả lời dựa trên đoạn đó, hoặc từ chối khi văn bản không có đáp án.

Kết quả là benchmark trên một bản luật đã ghim, không phải tư vấn pháp lý. Thiết kế đã khóa nằm ở [docs/thiet-ke.md].

## Bài toán

Người dùng hỏi bằng lời đời thường, ví dụ thời gian thử việc tối đa là bao lâu. Đáp án đúng nằm trong một khoản cụ thể của Bộ luật Lao động. Hệ thống phải đưa ra câu trả lời và id của khoản đó, chẳng hạn `Đ25.K2`.

Một số câu trông liên quan đến lao động nhưng luật này không trả lời, ví dụ thuế suất trên lương thử việc. Khi đó hệ thống phải từ chối, không bịa một con số.

Ba lỗi cần đo là: tìm sai khoản, trích dẫn sai id, và trả lời khi lẽ ra phải từ chối.

## Hệ thống làm gì

Luồng đã chốt trong spec:

1. Chuẩn hóa văn bản về Unicode NFC và cắt thành chunk. Đơn vị chính là khoản.
2. Tìm chunk bằng hai chỉ mục song song: BM25 theo chữ trùng, và vector theo nghĩa.
3. Mỗi chỉ mục lấy top-20, trộn bằng RRF, rồi reranker chọn top-5.
4. Model sinh JSON gồm `answer`, `citations` và `abstain`. Chỉ được trích id nằm trong top-5.
5. Harness chấm trên tập test đã khóa: tìm có trúng khoản vàng không, citation có đúng không, có từ chối đúng lúc không.

Sản phẩm là bảng thí nghiệm trên tập test, API demo. 

## Không làm

- Tư vấn pháp lý cho một vụ việc cụ thể.
- Hỏi đáp trên nhiều bộ luật.
- Hội thoại nhiều lượt.
- Fine-tune LLM.
- Giao diện chat.
- Docker.

## Trạng thái

Repo có khung project: Python 3.11, `uv`, và các thư mục `data/`, `src/`, `eval/`, `tests/`.

## Cài đặt

Cần [uv](https://docs.astral.sh/uv/) và Python 3.11.

```bash
uv sync
```

Lệnh này đọc `pyproject.toml` và `uv.lock`, rồi tạo `.venv` khớp với lock file.
