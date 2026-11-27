# Đề cương nhận dạng biển số Việt Nam từ ảnh

Cập nhật 28/11/2026 theo phương án đã triển khai sau review plate-reader. Đây là bản làm việc, chưa xác nhận nộp/duyệt giảng viên. Thành viên, MSHV và ngày công bố chưa được cung cấp; khi nộp dàn 1–2 trang theo Phụ lục A.

## Bài toán và dữ liệu

Import JPG/PNG, đầu ra bbox ảnh gốc, chuỗi biển, thời gian và các ảnh trung gian; biển một/hai dòng. Streamlit một trang, không webcam/video input/tracking/dashboard. Video quay thao tác sử dụng vẫn là sản phẩm cần nộp.

Chỉ dùng wirqhuy-ocr local (nguồn 6.643 crop/chuỗi, không box ký tự hoặc ảnh xe), chia lại theo biển vì split gốc trùng 166 chuỗi. Nguồn cũ và kết quả liên quan đã chuyển ra ngoài workspace. Manifest chia train/validation/test theo biển, seed 42; glyph/crop/augmentation kế thừa split. Nhãn glyph SVM tự sinh verified=false chỉ ở train, không coi là GT glyph chuẩn. Không tải thêm nguồn trong lượt này. Quyền nguồn và near-duplicate cần tiếp tục rà trước công bố.

## Phương pháp

Baseline: Gaussian → nhánh Sobel/black-hat → Otsu NumPy → closing nhiều kích thước → contour/kiểm cụm chữ/chỉnh khung/NMS → crop/nắn nếu góc hợp lệ → phân đoạn/sắp ký tự → HOG/SVM. Dùng checkpoint pilot hiện có, không train lại trong lượt bổ sung nghiên cứu.

Proposed: YOLOv9-t ONNX local → crop → PP-OCRv6 small qua RapidOCR. Đọc ảnh màu và ảnh Y → cân bằng histogram → Otsu NumPy → closing 3×3; chọn nhánh bằng quy tắc confidence/định dạng cố định, không dùng GT. Cả hai sắp hàng trên trước, trái sang phải. Proposed bbox crop không được mô tả là homography. Model pretrained lấy từ project plate-reader người dùng cung cấp, ghi nguồn Open Image Models/RapidOCR/PaddleOCR, không nhận là nhóm tự train.

Kỹ thuật đối chiếu thực: Gaussian/histogram/homography bài 3; YCrCb bài 6; closing/components bài 9; Sobel/contour bài 10; Otsu bài 11; HOG bài 13. Mapping/trang/file thực ở docs/REQUIREMENTS.md. Không đếm kiến trúc YOLO/OCR như bài học đã có nếu chưa kiểm tài liệu.

Otsu NumPy có histogram/tổng tích lũy/tối đa phương sai giữa lớp, tie chọn ngưỡng đầu tiên; so ngưỡng/mask/thời gian với OpenCV, cùng đầu vào/quy ước, warm-up và median/IQR. Mã AI hỗ trợ cần nhóm tự rà, thực hiện và giải thích phần nhận là tự cài, khai báo công cụ.

## Thực nghiệm và ablation

So Baseline cổ điển với Proposed trên cùng selected manifest và GT. Đây là so sánh cả pipeline khác model, không quy toàn bộ lợi ích cho tiền xử lý. Ablation giữ checkpoint YOLO/OCR: ảnh màu; đủ khối; bỏ histogram; bỏ closing; thay Otsu bằng ngưỡng 128. Các mask CLAHE/Adaptive SVM cũ giữ làm thí nghiệm phụ.

Hiện chưa đo IoU/P/R hoặc chất lượng end-to-end do thiếu ảnh xe có nhãn; Character Accuracy qua căn chỉnh chuỗi, CER, Full Plate Accuracy và mean/median/p95 ms/ảnh. Kết quả đang có chỉ là Recognition crop; thiết kế end-to-end chỉ áp dụng khi có dữ liệu phù hợp, bỏ sót tính chuỗi rỗng; confidence thấp vẫn giữ dự đoán. Chưa có glyph GT để đánh giá classifier độc lập. Khóa ảnh/nhãn/hash trước inference, loại trùng danh tính/hash train đã biết từ checkpoint provenance; báo overlap pretrain/near-duplicate chưa xác minh. Lưu prediction/GT/config/checksum/môi trường/seed và CSV/JSON để chạy lại.

Đang giữ lượt chạy thử rất nhỏ 5 crop validation để kiểm luồng; không phải benchmark/test cuối. Chưa có bằng chứng tiền xử lý giúp tăng accuracy. Cần cố định protocol trên validation, khóa phương pháp rồi mới chạy test và phân tích lỗi.

## Kế hoạch và trách nhiệm

21 ngày tính từ ngày công bố: 1–4 nguồn/nhãn/split/đề cương; 5–8 baseline/model/Otsu; 9–11 tích hợp và checkpoint; 12–14 khóa protocol và so sánh/ablation; 15–17 UI/kiểm tái lập/phân tích lỗi; 18–20 báo cáo PDF/slide/video, nộp cuối; 21 bảo vệ 12–15 phút, hỏi đáp 5–8 phút. Matrix chi tiết ở docs/REQUIREMENTS.md, không tự quy đổi ngày lịch.

Phân công dự kiến nhóm 4 người: P1 dữ liệu/QA; P2 detector/Otsu; P3 recognition/model; P4 evaluation/UI/tích hợp. Nhóm 5 người tách P5 UI/video. Tất cả đọc, giải thích, review và commit đóng góp thật sau khi có yêu cầu; không gán tên/tỷ lệ đóng góp giả.

Rủi ro: nhãn thiếu/giấy phép/overlap pretrain chưa biết; phân đoạn SVM yếu, sai hai dòng, bbox/góc sai, OCR nhầm ký tự. Báo số thật dù Proposed kém hơn, không bỏ ca khó hoặc tune test. Hồ sơ khoa học, video, khai báo AI và phần nhóm tự cài vẫn phải được nhóm hoàn thiện; có code chưa đồng nghĩa nghiệm thu toàn bộ yêu cầu.
