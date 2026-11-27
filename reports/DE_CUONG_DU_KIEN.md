# Đề cương dự kiến nhận dạng biển số xe Việt Nam

**Bản lịch sử:** đề cương hiện hành là [docs/PROJECT_PROPOSAL.md](../docs/PROJECT_PROPOSAL.md), theo phạm vi ảnh import và hai phương pháp đã được người dùng chỉ định ngày 27/11/2026. Các lựa chọn khác bên dưới chưa phải thiết kế cuối.

Bản nháp ngày 27/11/2026 theo Phụ lục A của hướng dẫn dự án. Chưa phải bản đã nộp hoặc đã được giảng viên duyệt.

**Thành viên và vai trò:** chưa cung cấp tên/MSHV; phân công sau khi xác nhận nhóm. **Ngày công bố:** chưa cung cấp, giữ kế hoạch theo ngày tương đối.

## Bài toán và mục tiêu

Xây dựng pipeline xử lý ảnh cổ điển định vị biển số, nắn phẳng, phân đoạn ký tự và nhận dạng chuỗi biển số Việt Nam. Đầu vào dự kiến là ảnh tĩnh; đầu ra gồm bbox biển, crop đã xử lý, các ký tự theo thứ tự, chuỗi đọc được và thời gian xử lý. Hỗ trợ thử nghiệm bố cục một và hai dòng; phạm vi xe/điều kiện chụp chốt sau kiểm tra dữ liệu. Video là phần cần quyết định sau, chưa cam kết.

Ứng dụng dự kiến là đọc biển trong ảnh bãi xe. Mục tiêu học thuật là đánh giá cả pipeline và xác định lỗi phát sinh tại định vị, tách ký tự hay phân loại, phù hợp Đề tài 9 trang 4. Chưa đặt mục tiêu accuracy hoặc fps khi chưa có dữ liệu.

## Dữ liệu

Người dùng xác nhận chưa có dữ liệu. Đã khảo sát các nguồn công khai, chi tiết tại `docs/KHAO_SAT_DU_LIEU.md`. Ưu tiên kiểm tra bộ box biển và bộ box ký tự có giấy phép công bố; sau đó bổ sung nhãn chuỗi trên ảnh đánh giá. Chưa cam kết số mẫu. Chia theo xe/biển/cảnh để tránh rò rỉ; quyết định tỷ lệ chia sau thống kê lớp và nhóm. Giữ tập test ngoài quá trình chọn tham số.

## Baseline và phương án so sánh

Baseline: Gaussian → Sobel → closing → contour/lọc tỷ lệ → nắn nếu có tứ giác hợp lệ → Otsu tự cài → thành phần liên thông và sắp dòng → HOG + SVM.

Phương án dự kiến: thêm CLAHE và/hoặc thay Otsu bằng adaptive Gaussian threshold. Giữ bộ phân loại và tập đánh giá để đo tác động tiền xử lý. Có thể so SVM với k-NN khi đủ nhãn. Cải tiến chỉ được kết luận sau thực nghiệm.

| Kỹ thuật | Bài | Vai trò | Mã hiện tại |
|---|---|---|---|
| Gaussian, CLAHE, homography | 3 | Tiền xử lý và nắn phối cảnh | `src/pipeline.py` |
| Sobel, contour | 10 | Tìm ứng viên | `src/pipeline.py` |
| Closing và thành phần liên thông | 9 | Nối vùng, tạo crop ký tự | `src/pipeline.py` |
| Otsu | 11 | Thuật toán cốt lõi tự cài và kiểm chứng OpenCV | `src/otsu.py` |
| HOG | 13 | Mô tả ký tự | `src/recognition.py` |
| SVM/k-NN | Gợi ý của Đề tài 9 | Phân loại ký tự | `src/recognition.py` |

Đã có mã khởi đầu; chưa chứng minh hiệu quả trên biển số thật. Chỉ mục trang cụ thể nằm trong tài liệu Agent.

## Đánh giá

Định vị: recall theo biển ground truth và precision, ghép một-một theo IoU; ngưỡng 0,5 là cấu hình tạm, không phải yêu cầu của thầy. Nhận dạng: accuracy trên crop ký tự riêng; CER có căn chỉnh cho chuỗi; exact-match toàn biển trên tổng ground truth, tính cả biển bỏ sót là sai. Báo ms/ảnh kèm thiết bị, kích thước và phạm vi đo. Chuẩn hóa chữ hoa, bỏ dấu phân cách; không sửa nội dung chữ/số theo nhãn test.

Ablation: baseline; chỉ CLAHE; chỉ adaptive; cả hai; bỏ morphology để phân tích vai trò khối nối vùng. Phân tích ảnh nghiêng, phản sáng, ký tự dính/vỡ, sai thứ tự hai dòng và thiếu lớp huấn luyện.

## Kế hoạch và rủi ro

Ngày 1–4: xác nhận phạm vi/nhóm, kiểm tra export và nhãn, hoàn thiện đề cương. Ngày 5–11: dữ liệu train/validation, baseline, kiểm chứng thuật toán và demo checkpoint. Ngày 12–17: cải tiến, ablation và phân tích lỗi. Ngày 18–20: báo cáo PDF, slide, README, video demo. Ngày 21: bảo vệ và hỏi đáp.

Rủi ro chính là dữ liệu thiếu nhãn chuỗi/ký tự và mất lớp trong train. Dự phòng: bổ sung nhãn trên tập chọn có kiểm soát hoặc chuyển nguồn; báo rõ giới hạn phạm vi. Pipeline cổ điển có thể yếu trên ảnh mờ/nghiêng; giữ ví dụ lỗi và định lượng thay vì bỏ mẫu khó khỏi test. Nếu cần thu hẹp phạm vi, cập nhật đề cương và xác nhận với nhóm/giảng viên.
