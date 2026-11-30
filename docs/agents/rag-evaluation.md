# RAG evaluation

Áp dụng cho bộ câu hỏi WP6E, RAGAS, metric retrieval, human review và báo cáo đánh giá.

- Chỉ tính metric cần nhãn liên quan trên câu hỏi đã được con người duyệt. Ghi `N/A` khi thiếu nhãn hợp lệ và giữ trạng thái review của dữ liệu.
- Giữ chế độ đọc index trong pipeline đánh giá hiện hành. Ghi lại cấu hình, dữ liệu, số lần lặp và giới hạn khi báo cáo kết quả.
- Kiểm thử evaluator và đối chiếu đầu ra với báo cáo. Dùng dependency đánh giá riêng theo hướng dẫn WP6E.

Tham khảo [WP6E](../WP6E_RAG_EVALUATION.md), [human review](../WP6E_HUMAN_REVIEW_GUIDE.md) và [báo cáo RAGAS](../RAGAS_EVALUATION_REPORT.md).
