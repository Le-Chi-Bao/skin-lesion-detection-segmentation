# Computer Vision

Áp dụng cho WP1–WP3 và WP-CV4, bao gồm luồng ảnh, phiên, segmentation, detection inference, registry, trực quan hóa và xuất PNG.

- Giữ hợp đồng `CVResult`, vòng đời phiên và khả năng xử lý độc lập của từng mô hình khi sửa luồng phân tích.
- Kiểm tra registry, metadata và checksum khi làm việc với artifact. Dùng Validation để chọn mô hình và ngưỡng. Thực hiện rollback theo hướng dẫn WP-CV4.
- Chạy các kiểm thử liên quan trong `tests/`. Khi cần kiểm chứng mô hình thật, ghi rõ artifact, môi trường và kết quả thực tế.

Tham khảo [nền tảng CV](../CV_MVP_FOUNDATION.md), [SegFormer](../WP2_SEGFORMER_INTEGRATION.md), [trực quan hóa](../WP3_CLINICAL_VISUALIZATION.md) và [WP-CV4](../WP_CV4_E123_INTEGRATION.md).
