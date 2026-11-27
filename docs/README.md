# Thiết kế hiện hành: nhận dạng biển số từ ảnh

Cập nhật nguồn 28/11/2026: chỉ dùng wirqhuy-ocr; dữ liệu/kết quả nguồn cũ đã chuyển ra ngoài workspace. Demo ảnh xe vẫn có thể thử bằng ảnh tự import, nhưng chưa có benchmark Detection/end-to-end.

Cập nhật triển khai 27/11/2026: đã triển khai theo yêu cầu bổ sung baseline, Otsu NumPy/kiểm chứng, định lượng và ablation sau khi kiểm tra project plate-reader. Chạy trong workspace môn học, không sửa project Downloads. Phạm vi ảnh import/Streamlit một trang; không webcam/video input/tracking/dashboard. Không train lại hoặc Git commit trong lượt này.

## Hai giai đoạn và hai phương pháp

| Phương pháp | Detection | Recognition |
|---|---|---|
| Baseline | src/pipeline.py: Gaussian, nhánh Sobel/black-hat, Otsu NumPy, closing nhiều kích thước, contour/kiểm cụm chữ/chỉnh khung/NMS | Crop/nắn nếu góc hợp lệ, Otsu/polarity, components, sắp hàng, HOG/SVM |
| Proposed | src/pretrained.py: YOLOv9-t local ONNX, letterbox 640, bbox quy về ảnh gốc | PP-OCRv6 small local, đọc ảnh màu và ảnh tiền xử lý: resize, Y, equalizeHist, Otsu NumPy, polarity, closing 3×3 |

Baseline giữ SVM pilot sẵn có, Proposed dùng trọng số pretrained từ plate-reader được người dùng cung cấp, không fine-tune. So sánh hai pipeline khác cả detector và recognizer; không diễn giải chênh lệch thành tác dụng riêng của tiền xử lý. Nguồn/checksum/license và cách bố trí file ở README gốc.

Detection trả danh sách bbox xyxy pixel ảnh gốc và thời gian; Recognition trả chuỗi hoặc trạng thái không đọc được, thứ tự hàng, thông tin bước thực tế. Xử lý mọi ứng viên, không chọn bằng GT. Chế độ crop bỏ detector, bbox dùng trong phép tính crop chỉ là vùng tham chiếu, không phải kết quả định vị.

Baseline tìm tứ giác lồi, không suy biến và hợp lệ trước homography; không đủ góc thì giữ crop và ghi fallback. Proposed hiện chỉ bbox crop, không tự coi bốn đỉnh bbox là góc biển thật. HOG/components là chi tiết Baseline; OCR dùng box dòng và sắp theo tâm y/chiều cao dòng, trái sang phải trong dòng. Cả hai giữ thứ tự hàng trên trước, không dùng nhãn đáp án để sắp.

## Cập nhật Detection Baseline 28/11/2026

Detector có hai nhánh Sobel và black-hat, Otsu và closing theo nhiều kích thước, contour nội/ngoại. Chỉ giữ vùng có cấu trúc component ký tự phù hợp một/hai hàng, căn hàng/khoảng cách và độ bão hòa của chữ sáng; chỉnh bbox theo cụm chữ và xếp hạng bằng hình học. Không dùng classifier, GT bbox/text hoặc nhận dạng pretrained trong Baseline Detection. Các mask trung gian hiển thị trên UI là đại diện từ các phép chạy thật; số vùng sơ bộ, qua kiểm cấu trúc và sau NMS được ghi riêng.

Trên một ảnh ngoài workspace do người dùng chỉ định: 8 vùng sai/best IoU 0,055 trước sửa → 1 vùng đúng/IoU 0,932 sau sửa; SVM sẵn có đọc đúng chuỗi trên ảnh đó. Bốn biến thể độ sáng/resize của chính ảnh cũng giữ được vùng tại IoU ≥0,5. Đây là chẩn đoán phát triển đã dùng khi chỉnh phương pháp, không phải tập đánh giá độc lập. Tọa độ trong tên file chỉ dùng chấm đầu ra, không tham gia inference. Trọng số/dữ liệu train/Recognition/Proposed không đổi; chưa nhập lại dataset cũ. Artifacts results/baseline_detection giữ source snapshot/hash và đầu ra. Heuristic màu/độ phân giải và nền phức tạp còn cần kiểm trên nhiều ảnh xe có nhãn.

## Cập nhật phân đoạn Baseline 28/11/2026

prepare_mask giữ mask ban đầu khi có ít nhất 6 vùng ký tự hợp lệ; trường hợp ít vùng thử hai chiều sáng/tối và Otsu toàn crop/vùng trong crop, loại nét viền dài gần mép. segments_from_mask lọc sai chiều cao/hàng và dùng phép chiếu để hỗ trợ cụm dính khi ít component. Không dùng classifier confidence, GT text hoặc độ dài đáp án để chọn mask. Các hằng hình học nằm trong src/pipeline.py, snapshot trước sửa và checksum mã được giữ trong results/baseline_segmentation. Các biến thể CLAHE/Adaptive của SVM cùng đi qua helper này, Proposed YOLO/OCR không thay đổi.

Không retrain: cùng checkpoint và 200 crop validation đã khóa, Character Accuracy 42,93% → 52,19%, CER 58,31% → 49,72%, FPA 37/200 → 40/200. Đây là validation đã dùng trong phát triển, chưa test cuối; nhãn ký tự train vẫn tự sinh chưa xác nhận. Bản sửa giảm mất ký tự nhưng lỗi thay thế/chèn tăng, cần tiếp tục QA phân đoạn và classifier. UI hiện mask trước/sau xử lý viền khi có thay đổi và lý do chọn mask; bảng trước/sau ở mục Thực nghiệm. Chi tiết giới hạn và artifacts trong README gốc.

## Chính sách OCR và ablation

RapidOCR nhận ảnh màu và một biến thể tiền xử lý. Chọn biến thể xử lý khi raw chưa đạt kiểm tra confidence/định dạng mà biến thể đạt; hoặc cùng chuỗi nhưng confidence biến thể cao hơn. Ký tự Đ được giữ, không thay ký tự theo đáp án. Dự đoán không đạt kiểm tra vẫn được ghi và tính điểm, không bị loại khỏi mẫu số.

Sáu cấu hình trong src/experiments.py:

| ID | Thay đổi |
|---|---|
| classical | Baseline cổ điển |
| pretrained_raw | YOLO/OCR ảnh màu, cùng resize |
| pretrained_full | Proposed đầy đủ |
| pretrained_no_equalize | Bỏ histogram equalization ở nhánh xử lý |
| pretrained_no_closing | Bỏ closing ở nhánh xử lý |
| pretrained_fixed128 | Thay Otsu bằng ngưỡng 128 |

Ablation giữ YOLO/OCR, ngưỡng detector 0,35, OCR text score 0,3, chính sách chọn nhánh và tập ảnh/GT giống nhau. So full/raw để thấy tác dụng tổng nhánh; so từng biến thể với full để kiểm khối. Nếu raw được chọn thì loại một khối có thể không đổi chuỗi. Không ép kết luận cải thiện.

Thiết kế CLAHE/Adaptive trước đây vẫn được giữ trong config_for và CLI evaluate --all-methods để kiểm các mask SVM. Đó là ablation phụ của Baseline; mã proposed cũ trong CLI này không chỉ Proposed pretrained hiện hành.

## Otsu NumPy và tính trung thực học thuật

src/otsu.py tính histogram 256 bins, số lượng/tổng trọng số tích lũy và phương sai giữa hai lớp; chọn ngưỡng cực đại đầu tiên, ảnh hằng dùng 0, foreground sáng dùng pixel > threshold. Đầu vào uint8 hai chiều. Độ phức tạp O(N+256). Không gọi cv2.threshold để tìm ngưỡng trong bản NumPy.

src/experiments.py benchmark_otsu so với cv2.THRESH_BINARY | cv2.THRESH_OTSU trên cùng crop/kênh Y, ghi ngưỡng tuyệt đối và số pixel khác. Cả hai cùng tính ngưỡng và tạo mask; không tính đọc file/UI. Warm-up 5, lặp mặc định 50, báo median/IQR và môi trường. Không ép kết quả thư viện khớp nếu tie/rounding khác. Test có ảnh hằng, hai mức và ảnh ngẫu nhiên; kiểm thực trên 5 crop đã khớp cả ngưỡng/mask.

Mã được AI hỗ trợ. Có thuật toán và kiểm chứng phần mềm chưa tự động chứng minh yêu cầu phần nhóm tự viết; nhóm phải rà, thực hiện/điều chỉnh và giải thích đúng, khai báo công cụ trong báo cáo.

## Dữ liệu và ngăn leakage

Nguồn duy nhất hiện hành là wirqhuy-ocr tại data/raw/wirqhuy-ocr/lp_ocr_dataset_vi; manifest ở data/ocr. Bộ này chỉ chứa crop biển và chuỗi, chưa có ảnh xe/GT Detection. Chuỗi biển là GT nguồn, không phải nhãn glyph tự sinh. Model SVM học glyph train tự động verified=false; không lấy glyph tự sinh làm GT validation/test. Giữ split theo biển và seed từ importer, augmentation/crop theo split nguồn.

Trước inference, research đọc provenance chỉ khi checksum metadata khớp checkpoint SVM; loại danh tính biển/hash train đã biết khỏi ứng viên đánh giá và ghi danh sách loại. Nếu không có provenance thì cảnh báo rõ. Khóa selected.json chứa đường dẫn, bbox, text, group và hash ảnh trước dự đoán, dùng chung cho mọi phương pháp, không bỏ ca khó sau khi biết kết quả. Chọn tối đa một ảnh/group bằng seed 42 trong nguồn đầu vào. Chưa xác minh near-duplicate, cùng cảnh khác biển hoặc overlap của dữ liệu pretrain bên thứ ba.

Tọa độ full-image trong manifest crop chỉ xác định crop tham chiếu, không chứng minh detector tìm được biển. IoU/P/R và chất lượng end-to-end hiện chưa đánh giá; không ghép số đo Recognition crop với dự đoán trên ảnh xe tự import thành benchmark.

## Định nghĩa đánh giá

- Detection: ghép bbox một-một, tối đa số cặp IoU ≥0,5 rồi tổng IoU, không dùng text. Precision=TP/(TP+FP), Recall=TP/(TP+FN). Mean matched IoU trên các cặp, mean best GT IoU trên mọi biển GT là hai số khác nhau. Mẫu số rỗng là N/A.
- Crop Recognition: dùng bbox GT để cắt, không dùng góc GT để nắn; detector P/R/IoU là null. Tất cả crop, kể cả không đọc được, tham gia CER/FPA.
- End-to-end: toàn ảnh, bao gồm bỏ sót/đọc sai; biển GT không ghép được dự đoán có chuỗi rỗng (deletion toàn bộ).
- Character Accuracy trong nghiên cứu = số ký tự tham chiếu khớp sau căn chỉnh Levenshtein / tổng ký tự tham chiếu. Tie ưu tiên diagonal, deletion, insertion; xuất riêng C/S/D/I. Không phải 1−CER hoặc accuracy classifier trên glyph GT.
- CER=(S+D+I)/tổng ký tự GT, có thể >1. Full Plate Accuracy=chuỗi chuẩn hóa đúng hoàn toàn/tổng biển GT. Chuẩn hóa chữ hoa, bỏ khoảng trắng/chấm/gạch ngang/gạch chéo, giữ Đ; không sửa O/0 bằng GT.

FP ảnh hưởng Precision, không trực tiếp phạt CER theo GT, nên đọc cùng counts. Chưa có bộ crop glyph GT đã xác nhận để báo accuracy classifier độc lập. Các cờ accepted/confidence không thay mẫu số hoặc bỏ dự đoán khỏi đánh giá.

Mỗi phương pháp chạy độc lập, warm-up 1 trước đo, bao gồm detector và mọi ứng viên khi end-to-end, bỏ đọc file/nạp model/UI. Mean/median/p95 ms/ảnh (crop là ms/crop); số nhỏ chỉ để xác nhận luồng, không xếp hạng tốc độ. CPU ONNX intra-op 2/inter-op 1; phiên bản, mã nguồn, cấu hình và checksum model trong JSON. Thứ tự phương pháp cố định, cần các lượt lặp/đảo thứ tự nếu viết kết luận tốc độ chính thức.

## Giao diện, kết quả và bàn giao

Streamlit hiển thị ảnh gốc/kết quả, chuỗi, thời gian, ảnh trung gian thực của phương pháp đã chọn; đổi ảnh/method/model làm kết quả cũ hết hiệu lực. Proposed có thể chạy khi thiếu SVM, thực nghiệm so sánh cần đủ cả hai. Cập nhật 28/11/2026: trang demo bỏ ba mục thiết lập model local, xem kết quả huấn luyện và huấn luyện Baseline. Baseline nạp checkpoint mặc định; train và đọc metadata/validation thực hiện qua CLI/file kết quả. Phần thực nghiệm/ablation/Otsu vẫn giữ trên trang; không gọi pretrained là model nhóm train.

Expander thực nghiệm chỉ dùng crop wirqhuy-ocr validation, chọn số ảnh, nút chạy so sánh/ablation và nút Otsu riêng; tải bảng CSV/summary JSON. CLI research và verify-otsu cho chạy lại, xem README gốc. Output gồm selected.json, study.json, summary.json/csv, otsu.json/csv. Chạy lại cùng thư mục thay kết quả trước đó; dùng output khác nếu cần lưu nhiều lượt.

Kết quả hiện giữ trong dự án là lượt kiểm luồng thật trên 5 crop validation, không phải test cuối hoặc benchmark đại diện. Chưa kết luận cải thiện của tiền xử lý. Còn phải chốt tập đánh giá đủ lớn/QA nhãn, chạy test sau khóa phương pháp, phân tích lỗi một/hai dòng và ảnh khó, viết báo cáo/slide/video, review phần tự cài và hoàn thiện đóng góp Git thật. [Matrix/mapping](REQUIREMENTS.md), [đề cương](PROJECT_PROPOSAL.md), [nguồn dữ liệu](KHAO_SAT_DU_LIEU.md).
