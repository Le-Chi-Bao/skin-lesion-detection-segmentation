# Detection training

Áp dụng cho chuẩn bị dữ liệu, huấn luyện, đánh giá, so sánh E1/E2/E3 và xuất Faster R-CNN trong `finetune_detection/`.

- Theo dõi nguồn dữ liệu, cấu hình, checkpoint và kết quả từng lần chạy. Chọn mô hình và ngưỡng bằng Validation, giữ Official Test cho đánh giá.
- Kiểm chứng artifact xuất và khả năng nạp trước khi đăng ký cho inference. Bảo toàn artifact và cấu hình hiện có khi thực hiện thử nghiệm.
- Chạy các kiểm thử phù hợp trong `finetune_detection/tests/` và ghi rõ điều kiện của các lần huấn luyện hoặc đánh giá thực tế.

Tham khảo [hướng dẫn huấn luyện](../../finetune_detection/README.md) và [tích hợp E1/E2/E3](../WP_CV4_E123_INTEGRATION.md).
