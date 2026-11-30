# Hướng dẫn chung cho agent

## Quy tắc toàn repo

- Đọc hướng dẫn theo bảng bên dưới trước khi thực hiện task. Với task liên quan nhiều nhóm, đọc tất cả hướng dẫn tương ứng.
- Giữ thay đổi trong phạm vi yêu cầu, tái sử dụng cấu trúc, cấu hình và điểm vào hiện có. Kiểm tra các hành vi liên quan và báo rõ kết quả thực tế cùng các bước chưa thể kiểm chứng.
- Ứng dụng là nguyên mẫu nghiên cứu hỗ trợ nhân viên y tế. Giữ đúng giới hạn này trong giao diện, tài liệu và kết quả.
- Bảo vệ thông tin nhận dạng bệnh nhân và khóa API. Tuân theo `.gitignore` đối với `.env`, `.venv/`, `runtime/` và `model_store/`.
- Tham khảo README và tài liệu hiện hành trước khi thay đổi quy trình. Các báo cáo acceptance ghi lại bằng chứng tại thời điểm thực hiện.

## Bảng chỉ dẫn công việc

| Công việc | Hướng dẫn |
| --- | --- |
| CV, phiên ảnh, SegFormer, detection inference, registry, trực quan hóa và xuất PNG | [Computer Vision](docs/agents/computer-vision.md) |
| Dữ liệu huấn luyện, fine-tune detection, so sánh E1/E2/E3 và xuất checkpoint | [Detection training](docs/agents/detection-training.md) |
| Corpus, chunking, citation, BM25, Dense, Hybrid và giao diện retrieval | [RAG retrieval](docs/agents/rag-retrieval.md) |
| OpenRouter, embedding, reranking, generation và quyền outbound | [RAG OpenRouter](docs/agents/rag-openrouter.md) |
| Đánh giá retrieval, RAGAS và human review | [RAG evaluation](docs/agents/rag-evaluation.md) |
| Khởi động, giao diện chung, demo, smoke test và nghiệm thu | [Demo và acceptance](docs/agents/demo-acceptance.md) |
