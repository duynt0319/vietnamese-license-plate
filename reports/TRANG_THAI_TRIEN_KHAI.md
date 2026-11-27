# Trạng thái triển khai ngày 27 tháng 11 năm 2026

**Cập nhật 28/11/2026:** chỉ dùng wirqhuy-ocr, bỏ nguồn ảnh xe cũ khỏi workspace; model pilot được giữ nguyên, UI thực nghiệm chỉ crop Recognition. Xem README gốc/docs hiện hành; các mục phía dưới là lịch sử prototype, không phải trạng thái nguồn/model hiện tại.

**Ghi nhận lịch sử prototype:** các lần chạy bên dưới thuộc lượt trước. Lượt thiết kế hiện tại không sửa mã hoặc train/test mới; xem [thiết kế đang chờ duyệt](../docs/README.md). Data gate và kế hoạch hiện hành nằm trong docs, chưa có số liệu biển số thật.

## Đã thực hiện

- Đọc lại yêu cầu chung và Đề tài 9 trong hướng dẫn; tra công thức Otsu bài 11 và HOG bài 13.
- Tạo đề cương nháp theo Phụ lục A; thông tin nhóm, lịch và phạm vi chưa xác nhận được giữ rõ.
- Khảo sát nguồn công khai: Roboflow box biển/ký tự, VNLP và các repository có liên kết dữ liệu. Chưa tải hoặc tuyên bố đủ nhãn.
- Tạo môi trường `.venv` Python 3.13, cài thư viện và lưu phiên bản trong `requirements-lock.txt`.
- Cài baseline Sobel, closing, contour/lọc hình dạng, nắn tứ giác, Otsu tự cài, liên thông, sắp dòng, HOG/SVM hoặc k-NN.
- CLI có train, demo, score-characters và evaluate; biến thể CLAHE/adaptive và no_morphology phục vụ ablation.
- Có JSON kết quả, ảnh trung gian và quy ước không báo accuracy khi thiếu model.

## Bằng chứng kiểm tra phần mềm

Lệnh `./.venv/Scripts/python.exe -m unittest discover -s tests -v`: 9 kiểm thử qua. Trong đó Otsu so cả ngưỡng và mask với OpenCV trên 34 ảnh kiểm tra gồm ảnh hằng, hai mức, gradient và ảnh ngẫu nhiên có seed. Có kiểm tra dữ liệu đầu vào không hợp lệ, thứ tự hai dòng, rectification, scene rỗng, lỗi thiếu/thừa ký tự và ghép theo vị trí.

Lệnh `./.venv/Scripts/python.exe scripts/smoke_test.py`: đã chạy thành công train model toy, demo và evaluate cho 5 biến thể; trường hợp không có model trả `null` cho exact-match/CER. Dữ liệu sinh bằng chữ OpenCV chỉ là fixture phần mềm. Model toy dùng 28 crop giả lập và ảnh giả lập dùng cùng họ font nên không phải đánh giá tổng quát hóa.

Đã chạy riêng CLI train và score-characters trên fixture để kiểm tra ghi accuracy, F1 và ma trận nhầm lẫn. Việc dùng lại fixture train cho kiểm tra giao diện lệnh không phải phép đánh giá test của dự án. Đầu ra phần mềm ở `results/smoke/`, không đưa các chỉ số này vào bảng chất lượng nhận dạng thực tế.

Đã xem ảnh demo: detector tìm được vùng chữ nhưng sinh cả ứng viên là từng cụm ký tự; NMS theo IoU chưa loại được tất cả vùng lồng nhau. Đây là hạn chế đã quan sát trên fixture, cần xem dữ liệu thật trước khi đổi quy tắc lọc.

## Chưa thực hiện và việc tiếp theo

1. Lấy bản export dữ liệu, kiểm tra giấy phép và schema nhãn thực tế; nguồn metadata không đảm bảo đã có chuỗi và box ký tự.
2. Kiểm kê nhãn, lớp, ảnh trùng và group; chuẩn bị train/validation/test cùng manifest, bổ sung nhãn chuỗi nếu thiếu.
3. Huấn luyện HOG/SVM thật, đánh giá từng khối và end-to-end; hiệu chỉnh detector, tách dòng và ký tự trên validation.
4. Chốt baseline/cải tiến và chạy ablation trên dữ liệu thật; chưa kết luận biến thể nào tốt hơn.
5. Xác nhận thành viên, phạm vi, ngày công bố; hoàn thiện đề cương nộp; sau đó mới hoàn thành báo cáo PDF, slide và video demo.

Chưa có kết quả nhận dạng biển số Việt Nam thật và chưa hoàn thành toàn bộ dự án.
