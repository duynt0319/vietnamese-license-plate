# Yêu cầu mapping bài học và kế hoạch nghiệm thu

Cập nhật 27/11/2026: đã triển khai so sánh Baseline cổ điển với Proposed YOLO/OCR, ablation từng khối tiền xử lý và kiểm chứng Otsu NumPy qua CLI/Streamlit. Dùng lại checkpoint/local data; không train lại hoặc Git commit. Chỉ dùng crop wirqhuy-ocr từ 28/11/2026, không còn nguồn ảnh xe có nhãn trong workspace. Có chạy thử nhỏ trên validation, chưa nghiệm thu chất lượng/test cuối. Đây là quyết định triển khai của người dùng, không phải quy định thêm của giảng viên.

## 1. Phạm vi chức năng

| ID | Yêu cầu | Tiêu chí chấp nhận |
|---|---|---|
| U01 | Import JPG/PNG, một trang Streamlit | Chọn ảnh, bấm Nhận diện; không cần dịch vụ ngoài |
| U02 | Detection và Recognition riêng | Có contract bbox/crop/text và đường chạy crop biển GT riêng để đánh giá |
| U03 | Biển một/hai dòng, nhiều biển trong một ảnh | Test có nhãn từng bố cục; hàng trên trước, trái sang phải; không chỉ lấy biển dễ nhất |
| U04 | Perspective khi có góc hợp lệ | Kiểm tứ giác và fallback có lý do; không dùng góc GT trong inference chính |
| U05 | Baseline và Proposed | Baseline Sobel/contour/HOG-SVM; Proposed YOLO/OCR local; so sánh cùng ảnh/GT, ablation giữ checkpoint Proposed |
| U06 | Ảnh gốc/kết quả/chuỗi/thời gian/chi tiết | Hiển thị đúng run và đúng các bước đã dùng, không confidence giả |
| U07 | Lỗi đầu vào, không biển, thiếu model | Thông báo chính xác và không dùng model toy như model thật |
| U08 | Chỉ thực hiện phạm vi đã duyệt | Đã duyệt code và thực nghiệm nhỏ; không tự train lại hoặc Git commit |

Không làm video input, webcam, tracking, temporal voting hoặc dashboard. Proposed dùng Deep Learning pretrained đã có local, không fine-tune trong ứng dụng. Video minh họa thao tác import ảnh vẫn phải có theo hướng dẫn. Không cam kết ảnh mờ nặng/che khuất/thiếu sáng đều đọc được; báo phạm vi đã kiểm chứng.

## 2. Mapping đã tra PDF thật

Trang PDF đếm từ 1. Tại thời điểm kiểm tra vẫn có 11 bài 1–6, 9–13; chưa có 7, 8, 14–17. Không tự bổ sung số bài còn thiếu. Đã đọc các trang ở bảng dưới trong lượt thiết kế.

| Kỹ thuật | File trong Bài học | Trang và nội dung thực | Vai trò | Bằng chứng đánh giá dự kiến |
|---|---|---|---|---|
| Gaussian | Bai 03 - Các phép biến đổi ảnh.pdf | 31 bộ lọc Gaussian, 32 ví dụ | Detection: giảm nhiễu trước gradient | Lỗi biên/định vị, ms/ảnh |
| Sobel | Bai 10 - Phát hiện đường biên.pdf | 10 gradient và kernel Sobel; 11 ví dụ so sánh | Detection: biên dọc ký tự | IoU/P/R chung |
| Otsu | Bai 11 - Phân đoạn ảnh.pdf | 10 phương sai giữa lớp; 11 ví dụ tự cài | Detection/Recognition Baseline và nhánh tiền xử lý Proposed | Ngưỡng/mask/thời gian vs OpenCV; CER/FPA |
| Closing và morphology | Bai 09 - Xử lý ảnh hình thái học.pdf | 13 công thức mở/đóng | Detection: nối cấu trúc ứng viên | Ảnh mask/contour, FP/FN |
| Contour/đa giác | Bai 10 - Phát hiện đường biên.pdf | 42 findContours; 44 xấp xỉ đa giác | Detection: hình học vùng, gợi ý góc | Bbox và góc đúng/sai/fallback |
| Homography | Bai 03 - Các phép biến đổi ảnh.pdf | 49 H 3×3, 4 cặp điểm; 50 ví dụ nắn | Recognition: nắn khi góc hợp lệ | Crop trước/sau, tỷ lệ fallback, lỗi đọc |
| Thành phần liên thông | Bai 09 - Xử lý ảnh hình thái học.pdf | 27 liên thông/gán nhãn | Recognition: box ký tự | GT glyph, thiếu/thừa/dính/vỡ |
| HOG | Bai 13 - Trích xuất đặc trưng.pdf | 42 hướng gradient, cell/block và SVM; 43 ví dụ | Recognition: mô tả glyph | Character Accuracy, confusion matrix |
| SVM | Hướng dẫn Dự án nhóm.pdf | 4 Đề tài 9 đề xuất HOG + SVM/k-NN; bài 13 trang 42 có kết hợp HOG/SVM | Recognition: phân loại | Crop accuracy/macro F1; không tự gán bài 14 khi chưa có PDF |
| CLAHE | Bai 03 - Các phép biến đổi ảnh.pdf | 22 histogram cục bộ và clip limit; 23 ví dụ | Các mask CLAHE SVM cũ, thí nghiệm phụ | Ablation phụ các mask SVM |
| Adaptive Gaussian threshold | Bai 11 - Phân đoạn ảnh.pdf | 17 ngưỡng trung bình/Gauss T=m-C; 18 ví dụ | Các mask Adaptive SVM cũ, thí nghiệm phụ | Ablation phụ các mask SVM |

Chỉ Gaussian (bài 3), Sobel (bài 10), Closing (bài 9) và Otsu (bài 11) đã là 4 kỹ thuật thuộc 4 bài nếu được sử dụng thật. Không đếm Otsu hai lần ở Detection/Recognition, không đếm cùng Sobel ở nhiều bài. Sắp thứ tự hai dòng là quy tắc triển khai đề xuất từ hình học glyph, không gán cho bài giảng chưa xác minh.

| Kỹ thuật bổ sung | File trong Bài học | Trang thực | Vai trò | Đánh giá |
|---|---|---|---|---|
| Kênh Y trong YCrCb | Bai 06 - Xử lý ảnh màu.pdf | 15–16 YCbCr và tách độ chói | Proposed: ảnh độ sáng crop | Ảnh Y thực ở UI; không đếm như YOLO |
| Cân bằng histogram | Bai 03 - Các phép biến đổi ảnh.pdf | 18–19 CDF và ví dụ cân bằng | Proposed: tăng tương phản kênh Y | pretrained_full so pretrained_no_equalize |

YOLO/PP-OCR là model pretrained bổ sung, không tự gán vào bài chưa có. File thực: src/pipeline.py (Baseline), src/pretrained.py (Proposed), src/otsu.py (NumPy), src/recognition.py (HOG/SVM), src/experiments.py (ablation/kiểm chứng), src/evaluation.py (độ đo). Proposed dùng Y, histogram, Otsu, closing thuộc 4 bài 6/3/11/9; Baseline vẫn giữ tổ hợp kỹ thuật đã mapping. Các dòng CLAHE/Adaptive là thí nghiệm SVM cũ, không phải Proposed hiện hành.

Chi tiết nguyên lý/công thức/quy tắc triển khai trong [thiết kế](README.md), dữ liệu/huấn luyện trong [khảo sát](KHAO_SAT_DU_LIEU.md).

## 3. Ma trận đối chiếu hướng dẫn giảng viên

Nguồn đã đọc lại: Hướng dẫn Dự án nhóm.pdf, trang 2, 4–8. Các trạng thái phân biệt code/kiểm phần mềm/chạy thử/benchmark đại diện. Có code và pilot chưa đồng nghĩa đáp ứng toàn bộ hồ sơ học phần.

| ID | Yêu cầu và nguồn | Triển khai/bằng chứng dự kiến | Kiểm tra nghiệm thu | Trạng thái hiện tại |
|---|---|---|---|---|
| R01 | ≥4 kỹ thuật/≥3 bài, trang 2 | Baseline và Proposed; bảng mục 2 và ảnh trung gian | Đối chiếu code/bài/trang, giải thích được kỹ thuật | Đã có code và ảnh bước thực, nhóm cần review bảo vệ |
| R02 | Baseline + cải tiến/so sánh, trang 2 | research: classical so pretrained_full/raw | Cùng selected.json/GT; không quy chênh lệch cả pipeline cho tiền xử lý | Đang giữ kết quả 5 crop validation; chưa test cuối hoặc benchmark ảnh xe |
| R03 | Tự cài lõi/kiểm chứng, trang 2, 6 | src/otsu.py NumPy; verify-otsu, JSON/CSV | So ngưỡng/mask/median-IQR, ca hằng/tie và crop thật | Phần mềm khớp 5/5 crop; AI hỗ trợ, phần nhóm tự viết chưa xác nhận |
| R04 | Định lượng có ground truth, trang 2 | Manifest bbox/text, selected hash, study predictions | Loại train overlap đã biết; giữ lỗi bỏ sót; phân biệt crop và end-to-end | Có code/kết quả crop; thiếu dữ liệu đo Detection/end-to-end, QA nguồn/near-duplicate/pretrain overlap chưa đủ |
| R05 | Ablation, trang 2 | raw/full/no_equalize/no_closing/fixed128; cùng YOLO/OCR | So từng khối với full trên cùng ảnh; dự đoán lỗi vẫn tính | Có CLI/UI và kết quả pilot; chưa chứng minh lợi ích các khối |
| R06 | Định vị, tách/đọc biển 1 hoặc 2 dòng, trang 4 | Baseline components/nắn fallback; Proposed OCR box dòng/sắp hàng | Nhãn hai layout, crop và end-to-end, ảnh khó/góc | Có logic/test và chẩn đoán định vị trên 1 ảnh người dùng; chưa có benchmark định vị độc lập hoặc đủ audit theo layout |
| R07 | Định vị đúng, ký tự, cả biển, tốc độ, trang 4 | IoU/P/R; aligned Character Accuracy, CER/FPA; ms | Ghi C/S/D/I/mẫu số; glyph classifier accuracy phải có GT riêng | Có pilot chuỗi crop; chưa có glyph GT, bộ GT ảnh xe độc lập hoặc benchmark đại diện |
| R08 | Demo chạy và video minh họa, trang 2, 5 | Streamlit import ảnh, chi tiết, thực nghiệm/training report | AppTest; ảnh hỏng/missing model/đổi phương pháp; video ẩn danh | Code/UI đã kiểm; video chưa thực hiện |
| R09 | Git riêng/mời thầy/mọi thành viên commit, trang 2 | Repo nhóm khi được yêu cầu, lịch sử thật | Kiểm quyền và đóng góp; không tạo commit giả | Chưa xác nhận repo/thành viên; không commit lúc này |
| R10 | Đề cương ngày 4, checkpoint ngày 11, trang 5 | PROJECT_PROPOSAL; demo 5 phút và kết quả sơ bộ | 1–2 trang, đủ Phụ lục A; baseline và kế hoạch tuần 3 | Bản nháp cần nhóm/lịch/dữ liệu |
| R11 | Cuối ngày 20/bảo vệ ngày 21, trang 5 | Code/PDF/slide/video; trình bày/hỏi đáp | 12–15 phút + 5–8 phút; mọi người giải thích được | Chưa thực hiện |
| R12 | Báo cáo khoa học Phụ lục B, trang 7 | Lý thuyết, ≥5 tài liệu liên quan, IEEE, bảng/hình thật | Đủ mục/độ dài, số liệu tái lập, phân tích lỗi | Chưa có báo cáo cuối |
| R13 | Nguồn, AI, tự cài do nhóm, trang 6 | KHAI_BAO_AI, nguồn code/thư viện/data | Không gán code AI là nhóm tự viết độc lập; nguồn thật | Đã có khai báo ban đầu, cần cập nhật xuyên suốt |
| R14 | Ẩn danh khi công bố, trang 6 | Bản ảnh/video/báo cáo công khai che định danh | Kiểm cả ảnh, chuỗi text và file kết quả; raw không đẩy Git | Quy trình đề xuất |
| R15 | Nhóm 4–5, 21 ngày, giới hạn đề tài/nộp trễ, trang 2 | Phân công, lịch tương đối và xác nhận đăng ký | Mỗi đề tài tối đa 2 nhóm khác tiếp cận; trễ trừ 10% điểm mốc/ngày | Chưa có tên/ngày công bố/xác nhận đăng ký |
| R16 | Đánh giá chéo, hệ số cá nhân, trang 5, 7–8 | Phiếu Phụ lục C, lịch sử commit/câu hỏi | 1–5 tự đánh giá và đánh giá thành viên; hệ số 0,7–1,1 | Chưa thực hiện |

Thầy gợi ý Python ≥3.9/OpenCV/scikit-image/NumPy/SciPy/scikit-learn; PyTorch tùy chọn. Không bắt dùng tất cả thư viện. Đề tài 9 không ghi số ảnh tối thiểu, mức accuracy/fps phải đạt hoặc bắt buộc deep learning. Chọn ảnh tĩnh nằm trong mô tả ảnh/video; nhóm vẫn cần xác nhận đăng ký/phạm vi với giảng viên, không coi cập nhật thiết kế là đã được thầy duyệt. Tỷ trọng 30% học phần trên bìa được ghi là gợi ý.

## 4. Hồ sơ khoa học và tiêu chí chấm

| Tiêu chí | Điểm | Bằng chứng cần có |
|---|---|---|
| Kỹ thuật | 3,0 | Phương pháp đúng, Otsu nhóm tự cài và kiểm chứng, mapping thật |
| Thực nghiệm | 2,0 | Dữ liệu GT, baseline/so sánh, ablation, phân tích lỗi |
| Demo | 1,5 | Chạy ổn định trên dữ liệu thật trong phạm vi, UI rõ |
| Báo cáo | 1,5 | Mục đầy đủ, hình/bảng rõ, trích dẫn thật |
| Thuyết trình | 1,0 | Đúng giờ, giải thích và trả lời được |
| Làm việc nhóm | 1,0 | Phân công/đóng góp/commit thực |

Phân biệt thang 10 điểm này với trọng số mốc: đề cương 10%, checkpoint 10%, cuối kỳ 60%, bảo vệ 20%. Điểm cá nhân = điểm nhóm × hệ số 0,7–1,1 theo đóng góp.

Báo cáo Phụ lục B: tóm tắt 150–250 từ (½ trang); giới thiệu 1–2 trang; tổng quan 1–2 trang với ≥5 tài liệu liên quan; phương pháp 3–5 trang có sơ đồ/công thức/lý do chọn; thực nghiệm 4–6 trang; thảo luận 1–2 trang; kết luận ½ trang; tham khảo IEEE; phụ lục phân công, hướng dẫn chạy, AI. Không tạo báo cáo kết quả cuối kỳ trước khi có số liệu. Các nguồn web khảo sát dataset không tự động thay thế đủ 5 tài liệu nghiên cứu liên quan.

## 5. Kế hoạch 21 ngày và thứ tự ưu tiên

Ngày là mốc tương đối từ ngày công bố, không tự đặt ngày lịch. Đã được người dùng duyệt triển khai; nếu đã qua mốc học phần, nhóm phải xác nhận lịch thực tế thay vì giả định còn đủ 21 ngày.

| Ngày | Công việc ưu tiên | Đầu ra và gate |
|---|---|---|
| 1–2 | Xác minh quyền dữ liệu/export; kiểm sample ảnh/box/text/glyph; thống kê sơ bộ | Chọn nguồn có quyền dùng và schema thật; nếu thiếu text/glyph lập khối lượng gán nhãn |
| 3–4 | Dedupe/group split; phân công gán/soát nhãn, chốt scope/config/evaluation | Manifest thô và pilot nhãn hai bố cục; đề cương 1–2 trang ngày 4 (10%) |
| 5–6 | Hoàn thiện nhãn/split; nhóm tự cài Otsu, kiểm ngưỡng/mask/thời gian | Data gate: nhãn val/test được soát, không leakage đã biết, class map và thiếu lớp được báo |
| 7–8 | Chuẩn bị glyph train; đồng bộ HOG/polarity/preprocess; train/val SVM chung | Counts, lineage, scaler/model/log; chưa tính model toy là hoàn thành |
| 9–11 | Tích hợp Detection/Recognition, crop-only evaluation; sửa lỗi hai dòng/góc trên val | Baseline định lượng, kiểm chứng Otsu và checkpoint 5 phút ngày 11 (10%) |
| 12–14 | Chốt Baseline/Proposed và các khối histogram/Otsu/closing trên validation; khóa protocol rồi chạy so sánh/ablation trên test | CSV/JSON thật; ablation YOLO/OCR giữ checkpoint, tách crop/end-to-end, phân tích lỗi |
| 15–16 | Hoàn thiện Streamlit một trang trên pipeline đã kiểm | Ảnh gốc/kết quả/chi tiết; kiểm invalid/no plate/multiple/Unicode/missing model |
| 17 | Kiểm tái lập và báo cáo bảng/biểu đồ thật; xử lý lỗi tích hợp | Freeze phương pháp, không tiếp tục tune trên test |
| 18–20 | Viết PDF, slide, README và quay video import ảnh đã ẩn danh | Kiểm matrix R01–R16; nộp sản phẩm cuối ngày 20 (60%) |
| 21 | Bảo vệ, hỏi đáp, giải thích đóng góp và hạn chế | Trình bày 12–15 phút, hỏi đáp 5–8 phút (20%) |

Test chưa hoàn toàn gán nhãn ở ngày 4 không cho phép nhìn dự đoán test để chỉnh phương pháp. Nếu data gate ngày 6 chưa đạt, báo số nhãn thực và điều chỉnh kế hoạch với nhóm; chuyển nguồn/bổ sung nhãn có quyền dùng, không ưu tiên UI để bỏ qua dữ liệu.

## 6. Phân công tạm và rủi ro

Nhóm 4 người: P1 nguồn/split/nhãn và QA; P2 Detection/Otsu/nắn; P3 glyph/HOG/SVM và Recognition; P4 evaluation/ablation/UI/tích hợp. P1 hỗ trợ P4 test và biểu bảng; tất cả viết báo cáo phần mình và review chéo nhãn/thuật toán. Nhóm 5 người: P5 nhận UI/tích hợp/hướng dẫn/video để P4 tập trung thực nghiệm. P1–P5 không phải tên thật hoặc tỷ lệ đóng góp đã xác nhận.

| Rủi ro | Biện pháp và điều kiện ra quyết định |
|---|---|
| Chỉ có bbox, chưa có text/glyph hoặc license chưa rõ | Hoàn thiện annotation/nguồn trước train; không coi metadata là dữ liệu đủ |
| Ký tự thiếu lớp hoặc lệch miền | Audit theo lớp, bổ sung train độc lập; báo unseen class/giới hạn, không xóa test khó |
| Detector bắt cụm chữ thay vì cả biển | Xem overlay trên val, điều chỉnh rule/crop; giữ cố định trong ablation |
| Hai dòng bị gom sai, nắn sai góc | GT box/text/row để chẩn đoán, fallback rõ; không ép thứ tự từ đáp án |
| Proposed kém Baseline | Báo kết quả và nguyên nhân; không buộc phải thắng để hoàn thành nghiên cứu |
| Gán nhãn tốn quá nhiều so với 21 ngày | Chốt tập có kiểm soát đủ cả hai layout; quy mô giảm phải báo độ bao phủ/độ bất định, không đổi scope âm thầm |
| UI và hồ sơ làm muộn | UI tối giản sau data/model gate; viết phương pháp/nguồn từ sớm, kết quả chỉ điền khi có thật |

## 7. Duyệt cuối

Đã bổ sung bốn phần sau review plate-reader: so sánh cổ điển/pretrained, Otsu NumPy/kiểm chứng, định lượng tái lập và ablation trên UI/CLI. Có pilot crop thật nhỏ trên validation, chưa test cuối. Bỏ nguồn ảnh xe có nhãn theo quyết định người dùng; tiêu chí định lượng Detection/end-to-end còn thiếu bằng chứng, không coi là đã nghiệm thu. Nhóm vẫn cần QA dữ liệu/quyền công bố, review phần tự cài, thực nghiệm đại diện và hoàn thiện báo cáo/slide/video/đóng góp. Không Git commit nếu chưa được yêu cầu.
