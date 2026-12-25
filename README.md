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

## Corpus

Bản đã ghim là văn bản hợp nhất **18/VBHN-VPQH** ngày 12/02/2026 của Bộ luật Lao động 45/2019/QH14.

- File: `data/raw/18-vbhn-vpqh.docx`
- Ngày tải: 2026-12-19
- SHA-256: `1386441b1f513defdd55186d7e65b8432dcac87c2e0d78676de25facb9c5e6ff`
- Nguồn và lý do chọn file DOCX: [data/raw/SOURCE.md](data/raw/SOURCE.md)

## Trạng thái

Corpus đã được cắt thành chunk theo khoản. Retrieval, generation và `POST /ask` đã chạy. Bảng dưới đây đo trên 100 câu test đã khóa.

## Kết quả trên tập test

Tập test có 100 câu: 80 câu có đáp án và 20 câu không có đáp án. BM25 trên điều được chấm ở mức điều. Các dòng còn lại được chấm ở mức khoản. Số liệu lấy từ `eval/results/summary_test.json`.

| Cấu hình | Recall@5 | nDCG@10 | Citation precision | Citation recall | Abstain accuracy | p95 đầu-cuối | Chi phí/câu |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 trên điều | 0.9875 | 0.9587 | | | | | |
| BM25 trên khoản | 0.9875 | 0.9409 | | | | | |
| Dense e5-small | 0.9875 | 0.9582 | | | | | |
| Hybrid RRF | 0.9875 | 0.9670 | | | | | |
| Hybrid + reranker | 1.0000 | 0.9891 | 0.8977 | 0.9875 | 1.0000 | 10.1587 giây | 0 USD |

False refusal rate của hybrid + reranker là 0.0000. Citation recall còn 79/80 vì t016 trả lời đúng “30 ngày”, nhưng citation bị loại khi id được ghi kèm dấu ngoặc vuông.

Câu dùng cho CV: trên 100 câu test, hybrid + reranker đạt Recall@5 1.0000 và citation precision 0.8977, p95 đầu-cuối 10.1587 giây, chi phí 0 USD mỗi câu. BM25 trên khoản đạt Recall@5 0.9875.

## Cài đặt

Cần [uv](https://docs.astral.sh/uv/) và Python 3.11.

```bash
uv sync
```

Lệnh này đọc `pyproject.toml` và `uv.lock`, rồi tạo `.venv` khớp với lock file.

Sao chép `.env.example` thành `.env` và điền `GROQ_API_KEY`.

## Chạy API

```bash
cd src/legalqa
uv run uvicorn api:app --host 127.0.0.1 --port 8000
```

Gửi câu hỏi:

```bash
curl -sS -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  --data '{"question":"Làm việc cần trình độ từ cao đẳng trở lên thì thử việc tối đa bao lâu?"}'
```

API trả về `answer`, `citations`, `abstain` và `retrieved`. Trang tài liệu nằm ở `http://127.0.0.1:8000/docs`.

## Chấm lại kết quả đã lưu

```bash
uv run python src/legalqa/summarize.py --split test
```

Lệnh này đọc các file kết quả test trong `eval/results/` và ghi lại `eval/results/summary_test.json`.
