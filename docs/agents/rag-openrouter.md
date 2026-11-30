# RAG OpenRouter

Áp dụng cho client OpenRouter, embedding, reranking, generation, quyền outbound và chẩn đoán kết nối.

- Giữ khóa API trong cấu hình môi trường cục bộ, tránh đưa khóa vào log, tài liệu hoặc giao diện. Kiểm tra quyền outbound của dữ liệu trước mỗi luồng gửi ra ngoài.
- Dùng dữ liệu synthetic phù hợp khi kiểm chứng tích hợp. Ghi nhận các yêu cầu thực tế và chi phí phát sinh khi chạy kiểm chứng dịch vụ.
- Chạy kiểm thử cloud và diagnostics liên quan. Khi điều tra HTTP 401, theo quy trình và bằng chứng trong tài liệu chẩn đoán.

Tham khảo [WP6B Cloud](../WP6B_CLOUD_OPENROUTER.md) và [chẩn đoán HTTP 401](../WP6B_1_OPENROUTER_401_DIAGNOSTIC.md).
