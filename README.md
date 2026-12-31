# An Nhiên trên điện thoại

Nhánh triển khai giao diện An Nhiên và API cho buổi trình bày của Vũ Xuân Sang. Máy chủ HTTPS gửi các tác vụ đã định nghĩa trong `jobs.py` đến một tiến trình Docker xác thực qua WebSocket. Mô hình TimeXer, nhận dạng lời nói, tổng hợp tiếng nói và Qwen3.5 4B chạy trên máy trình bày.

Chạy một tiến trình Uvicorn với `server:app`. Biến môi trường `WORKER_SHA256` lưu dấu xác minh của khóa kết nối. Trang `/ready` phân biệt dịch vụ web và trạng thái kết nối của máy xử lý AI.

Dùng tình huống giả định khi trình bày. Người dùng tự chọn có gửi nhóm tuổi vào hội thoại hay không. Hệ thống hỗ trợ trò chuyện ban đầu và có thể đưa ra thông tin sai.
