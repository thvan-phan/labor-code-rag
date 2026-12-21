# Hỏi đáp có căn cứ trên Bộ luật Lao động

Spec đã chốt cho đồ án CV. Tài liệu này khóa phạm vi, kiến trúc, stack và định nghĩa “xong”. Chưa mô tả implementation.

Đối tượng nộp: một bảng thí nghiệm trên tập test đã khóa, cộng một API demo. Sản phẩm chính là bộ đo, không phải giao diện chat.

## 1. Phạm vi

Corpus là **văn bản hợp nhất 18/VBHN-VPQH** ngày 12/02/2026 của Bộ luật Lao động 45/2019/QH14: 17 chương, 220 điều.

- Nguồn chính thức: [vanban.chinhphu.vn](https://vanban.chinhphu.vn/?docid=217002&pageid=27160). Bản ghim là file DOCX trên Công báo, vì PDF đính kèm là bản scan.
- Số hiệu, ngày tải và mã băm ghi trong `data/raw/SOURCE.md` và README.
- Kết quả là benchmark trên bản đã ghim, không phải tư vấn pháp lý.

Đơn vị truy xuất là **khoản**.

- Mỗi khoản là một chunk riêng, kể cả khoản ngắn, để citation giữ được id cấp khoản. Nội dung chunk có kèm tên điều.
- Điều không tách được khoản thì cả điều là một chunk. (chunk : đoạn luật gốc - khoản)
- Corpus kỳ vọng dưới 2.000 đoạn. Tìm chính xác, không dùng vector database chạy server.

Bộ câu hỏi tự viết, khóa trước khi chỉnh hệ thống:

| Tập | Số câu | Dùng để |
|---|---|---|
| Dev | 30 | Chỉnh cách cắt chunk và prompt |
| Test | 100 | Chấm một lần lúc kết thúc: 80 câu có đáp án trong luật, 20 câu cố tình không có |

Câu có đáp án tập trung vào chỗ luật nói rõ con số hoặc điều kiện: thử việc, loại hợp đồng, giờ làm, nghỉ phép, lương, kỷ luật sa thải, lao động nữ.

Câu không có đáp án là câu người dùng vẫn hay hỏi nhưng luật này không trả lời: thuế suất, mức đóng bảo hiểm cụ thể, quy định nội bộ một công ty, luật khác.

## 2. Luồng

```
Văn bản luật
  → chuẩn hóa Unicode NFC, cắt theo khoản
  → hai chỉ mục song song: BM25 và vector
  → truy xuất top-20, trộn bằng RRF (k = 60)
  → reranker chọn top-5
  → model sinh JSON: answer, citations, abstain
  → harness chấm trên tập test đã khóa
```

Ràng buộc sinh câu trả lời:

- Model chỉ được trích các id nằm trong top-5 đã đưa vào prompt.
- Không có id phù hợp thì `abstain: true` và `citations` rỗng.

## 3. Stack

| Lớp | Chọn | Lý do |
|---|---|---|
| Ngôn ngữ | Python 3.11 | Ingest, đo và API |
| Tách từ BM25 | underthesea | Luật tiếng Việt có từ ghép |
| BM25 | rank-bm25 | Không cần server |
| Embedding mặc định | `intfloat/multilingual-e5-small` | Chạy CPU. Prefix bắt buộc: `query:` cho câu hỏi, `passage:` cho đoạn |
| Embedding so sánh | `AITeamVN/Vietnamese_Embedding` | Một dòng đối chứng. Chỉ chạy nếu máy từ 16GB RAM |
| Vector | FAISS `IndexFlatIP` | Corpus nhỏ, kết quả chính xác |
| Reranker | `BAAI/bge-reranker-v2-m3` | Chấm lại top-20 xuống top-5 trên CPU |
| Trộn | RRF, k = 60 | |
| Sinh câu trả lời | Groq, model `openai/gpt-oss-120b`, temperature 0, output JSON | Gói miễn phí, hỗ trợ JSON theo schema. Khóa đọc từ `GROQ_API_KEY`. Phương án không dùng API: Ollama + Qwen2.5-7B-Instruct |
| API demo | FastAPI, `POST /ask` | Chưa làm giao diện chat |

Máy 8GB thì bỏ dòng `Vietnamese_Embedding`. Các dòng còn lại vẫn chạy.

Quên prefix `query:` / `passage:` của e5-small làm retrieval tụt mà không báo lỗi. Ingest và truy xuất phải gắn prefix trước khi embed.

## 4. Schema

### Chunk

Một dòng trong `chunks.jsonl`:

```json
{
  "id": "Đ105.K2",
  "chapter": "VII",
  "article": 105,
  "clause": 2,
  "text": "Nội dung khoản sau khi đã chuẩn hóa NFC."
}
```

`clause` bằng `null` khi cả điều là một chunk. Khi đó `id` có dạng `Đ105`.

### Câu hỏi

Một dòng trong `dev.jsonl` hoặc `test.jsonl`:

```json
{
  "id": "q001",
  "question": "Thời gian thử việc của hợp đồng từ đủ 12 tháng trở lên là bao lâu?",
  "answerable": true,
  "gold_ids": ["Đ25.K1"],
  "note": "Đủ một khoản."
}
```

Câu không trả lời được:

```json
{
  "id": "q081",
  "question": "Thuế thu nhập cá nhân trên lương thử việc là bao nhiêu phần trăm?",
  "answerable": false,
  "gold_ids": [],
  "note": "Thuế không nằm trong Bộ luật Lao động."
}
```

`gold_ids` là id khoản (hoặc id điều nếu chunk cả điều). Một câu có thể có nhiều id.

### Output của `POST /ask`

```json
{
  "answer": "Câu trả lời ngắn.",
  "citations": ["Đ105.K2"],
  "abstain": false,
  "retrieved": ["Đ105.K2", "Đ105.K1"]
}
```

`retrieved` là top-5 sau reranker, để harness tách lỗi retrieval khỏi lỗi sinh câu.

## 5. Bảng thí nghiệm

Năm dòng này là sản phẩm nộp. Cùng tập test, cùng cách chấm.

| Cấu hình | Retrieval | Cả pipeline |
|---|---|---|
| BM25 trên điều | Recall@5, nDCG@10 | |
| BM25 trên khoản | Recall@5, nDCG@10 | |
| Dense e5-small | Recall@5, nDCG@10 | |
| Hybrid RRF | Recall@5, nDCG@10 | |
| Hybrid + reranker | Recall@5, nDCG@10 | citation precision, citation recall, abstain accuracy, p95, chi phí/câu |

Nếu máy từ 16GB, thêm một hàng dense `Vietnamese_Embedding` và một hàng hybrid của model đó, cùng tập test.

Không dùng ROUGE. Câu trả lời được tính qua id điều/khoản và việc biết từ chối.

### Cách tính

- **Recall@5:** tỷ lệ câu có đáp án mà top-5 chứa ít nhất một `gold_id`.
- **nDCG@10:** xếp hạng các `gold_id` trong top-10.
- **Citation precision:** số id model trích mà nằm trong `gold_ids`, chia cho số id model đã trích. Câu `abstain` không đưa vào mẫu số của precision.
- **Citation recall:** số `gold_id` được model trích, chia cho số `gold_id`. Chỉ tính trên câu `answerable`.
- **Abstain accuracy:** trên 20 câu không có đáp án, tỷ lệ `abstain: true`.
- **p95:** độ trễ đầu-cuối của cấu hình Hybrid + reranker.
- **Chi phí/câu:** token vào + token ra của bước sinh, nhân đơn giá model đang dùng. Bước retrieval local tính là 0 đồng, vẫn ghi latency.

BM25 trên điều dùng chỉ mục riêng, chunk là cả điều, `gold` khi chấm dòng đó là số điều (bỏ phần khoản). Các dòng còn lại chấm ở mức khoản.

## 6. Xong khi nào

- README có bảng mục 5, đo trên 100 câu test chưa dùng để chỉnh chunk hay prompt.
- `POST /ask` trả về `answer`, `citations`, `abstain`, `retrieved`.
- Một câu CV đọc được theo dạng: Recall@5 và citation precision của hybrid + reranker, kèm p95 và chi phí mỗi câu, đặt cạnh BM25.

## 7. Ngoài vòng này

Nhiều luật, hội thoại nhiều lượt, fine-tune LLM, giao diện chat, Docker.

## 8. Thứ tự làm

1. Cắt khoản ra `chunks.jsonl` và viết 30 câu dev.
2. Chạy BM25 và dense, lấy Recall@5 trên dev.
3. Khóa 100 câu test. Thêm RRF và reranker.
4. Gắn model sinh JSON, harness, rồi API.

Chưa viết model trước khi có `chunks.jsonl` và 30 câu dev.
