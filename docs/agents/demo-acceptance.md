# Demo và acceptance

Áp dụng cho khởi động ứng dụng, giao diện Gradio dùng chung, tích hợp module, smoke test, demo và nghiệm thu.

- Dùng README làm điểm bắt đầu cho cấu hình và lệnh hiện hành. Đối chiếu runbook với môi trường và artifact thực tế trước khi chạy demo.
- Kiểm thử điểm vào thông thường và các luồng liên quan đến thay đổi. Dùng thư mục `--basetemp` dành riêng vì pytest dọn thư mục đó khi chạy lại.
- Báo chính xác kiểm thử đã chạy, điều kiện môi trường, kết quả và phần còn thiếu bằng chứng. Các báo cáo acceptance phản ánh thời điểm được ghi nhận.

Tham khảo [README](../../README.md), [demo runbook](../DEMO_RUNBOOK.md), [demo acceptance](../DEMO_RELEASE_ACCEPTANCE.md) và [Main System v1.1 acceptance](../MAIN_SYSTEM_V1_1_FINAL_ACCEPTANCE.md).
