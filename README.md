# Nhận dạng biển số Việt Nam từ ảnh

Streamlit một trang: import JPG/PNG → chọn phương pháp → nhận diện → xem ảnh khoanh vùng, chuỗi, thời gian và từng bước xử lý. Chỉ ảnh tĩnh, chạy local.

## Chạy và test nhanh

PowerShell tại thư mục dự án:

~~~powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./run.ps1
~~~

Mở http://127.0.0.1:8502 và refresh nếu đang mở bản cũ. Có thể đặt VN_ALPR_PORT để đổi cổng. requirements-lock.txt ghi phiên bản đã cài. run.ps1 giới hạn BLAS/OMP; YOLO/OCR chạy CPU với intra-op 2, inter-op 1.

1. Chọn **Proposed**, chọn **Biển đã cắt — đọc trực tiếp**, import ảnh từ wirqhuy-ocr và bấm **Nhận diện**. Model pretrained local đã được chuẩn bị trong workspace này, không cần train để thử.
2. Chế độ crop bỏ Detection. Vẫn có thể chọn **Ảnh xe — tìm biển rồi đọc** cho ảnh tự import; ảnh xe này không thuộc dataset đánh giá hiện hành.
3. Mở **Từng bước xử lý ảnh** để xem đúng các ảnh trung gian của đường chạy hiện tại. Nhánh Proposed hiển thị ảnh đầu vào detector và ảnh gốc khoanh vùng biển kèm điểm YOLO cạnh nhau, crop, kênh Y, histogram, mask Otsu, closing, dòng OCR và kết quả ảnh gốc/ảnh xử lý được chọn.
4. Mở **Thực nghiệm · so sánh, ablation và kiểm chứng Otsu**, chọn số ảnh validation, bấm **Chạy so sánh và ablation**. Nút kiểm chứng Otsu chạy riêng. Bảng và CSV/JSON xuất từ kết quả thực, không phải số liệu minh họa.

Nạp model lần đầu có thể lâu hơn. Chạy thực nghiệm nhiều ảnh thực hiện tất cả cấu hình độc lập, tốn thời gian hơn nhận diện một ảnh. Không train lại khi bấm hai nút thực nghiệm.

## Phương pháp hiện hành

| Nhánh | License Plate Detection | License Plate Recognition |
|---|---|---|
| Baseline | Gaussian → nhánh Sobel/black-hat → Otsu NumPy → closing nhiều kích thước → contour/kiểm cấu trúc chữ/chỉnh khung/NMS | Nắn khi góc hợp lệ, fallback crop → phân đoạn Otsu → sắp ký tự một/hai dòng → HOG → SVM |
| Proposed | YOLOv9-t ONNX 640 từ project plate-reader người dùng cung cấp | PP-OCRv6 small qua RapidOCR; đọc ảnh màu và ảnh Y → cân bằng histogram → Otsu NumPy → closing 3×3 |

Proposed chọn ảnh xử lý nếu ảnh màu chưa đạt kiểm tra định dạng/confidence nhưng ảnh xử lý đạt; hoặc hai nhánh đọc cùng chuỗi và ảnh xử lý có confidence cao hơn. Không dùng đáp án để chọn nhánh, không thay O/0 theo GT. Đọc hàng trên trước, trong hàng từ trái sang phải. Chuỗi confidence thấp vẫn được giữ khi tính độ đo. Confidence là điểm mô hình, không phải accuracy đo trên dataset.

Đây là so sánh hai pipeline khác detector và recognizer, không quy toàn bộ chênh lệch cho tiền xử lý. Proposed không dùng homography hoặc HOG/SVM; các bước này chỉ hiển thị cho Baseline khi thực chạy. YOLO bbox không được mô tả là bốn góc đã nắn.

### Ablation chính

Cùng checkpoint YOLO/OCR, cùng ảnh, nhãn và chính sách chọn nhánh:

| ID trong báo cáo | Cấu hình |
|---|---|
| classical | Baseline cổ điển với SVM hiện có |
| pretrained_raw | YOLO/OCR chỉ ảnh màu, có cùng resize |
| pretrained_full | Proposed đủ histogram + Otsu + closing |
| pretrained_no_equalize | Proposed bỏ cân bằng histogram |
| pretrained_no_closing | Proposed bỏ closing |
| pretrained_fixed128 | Proposed thay Otsu bằng ngưỡng cố định 128 |

So từng biến thể loại một khối với pretrained_full; so raw/full để đo cả nhánh tiền xử lý. Nếu raw được chọn ở cả hai cấu hình thì có thể không thay đổi accuracy; đó là kết quả hợp lệ. Không tuyên bố tiền xử lý có ích khi số liệu không hỗ trợ.

Bốn mask SVM cũ baseline/clahe/adaptive/proposed vẫn phục vụ train và CLI evaluate --all-methods. Tên proposed trong CLI cũ nghĩa là **SVM + CLAHE + Adaptive**, không phải Proposed YOLO/OCR ở giao diện và lệnh research hiện hành.

## Dữ liệu, độ đo và kết quả

- data/ocr/{train,validation,test}.json: wirqhuy-ocr, nguồn 6.643 crop/chuỗi, không box ký tự; chia lại theo biển vì split nguồn trùng 166 chuỗi. Giữ ký tự Đ. Crop này chỉ đánh giá Recognition.
- Manifest train/validation/test tách theo biển, seed 42. research loại danh tính/hash trùng train đã biết từ provenance của đúng SVM checkpoint trước dự đoán. Chưa xác minh near-duplicate hoặc overlap với dữ liệu pretrain bên thứ ba.

**Chỉ dùng wirqhuy-ocr từ 28/11/2026.** Đây là bộ crop, nên hiện chưa có dữ liệu để đánh giá Detection/end-to-end: P/R/IoU detector là chưa đo. Mã đánh giá generic vẫn giữ cho trường hợp có ảnh xe và nhãn phù hợp sau này. Crop scope không báo P/R/IoU detector. End-to-end chạy toàn ảnh, ghép bbox một-một tại IoU ≥0,5, ưu tiên số cặp hợp lệ rồi IoU, không dùng text. P=TP/(TP+FP), R=TP/(TP+FN); xuất mean matched IoU và mean best IoU trên mọi GT. Full Plate Accuracy = số chuỗi đúng hoàn toàn/tổng biển GT, kể cả bỏ sót. CER=(S+D+I)/số ký tự GT, có thể >100%. Character Accuracy trong bảng = số ký tự GT khớp sau căn chỉnh Levenshtein/tổng ký tự GT, không phải accuracy phân loại crop ký tự chuẩn và không phải 1−CER. Hiện chưa có glyph GT đã xác nhận để đánh giá classifier độc lập.

Chuỗi chuẩn hóa chữ hoa, bỏ khoảng trắng/chấm/gạch ngang/gạch chéo; giữ Đ. Bỏ sót đọc thành chuỗi rỗng. FP bị phạt qua Precision; đọc CER/FPA cùng FP. Thời gian từng phương pháp gồm toàn pipeline và mọi ứng viên, bỏ đọc file/nạp model/render UI; có warm-up và mean/median/p95. Crop timing là ms/crop.

Mỗi lượt ghi selected.json (ảnh/nhãn/hash được khóa trước inference), study.json (dự đoán từng ảnh), summary.json và summary.csv; kèm seed, checksum checkpoint/config/mã nguồn, môi trường và danh sách ảnh loại do trùng train. Giao diện hiển thị bảng Baseline/Proposed, mục Chi tiết ablation và kiểm chứng Otsu; giữ tải CSV, bỏ bảng phát triển trước/sau và các ghi chú dài. Thông tin phương pháp, giới hạn và khai báo AI nằm trong tài liệu/báo cáo.

Đang giữ lượt chạy thử nhỏ trên **5 crop validation** tại results/research/crop để kiểm luồng. Dữ liệu và kết quả của nguồn cũ đã chuyển ra ngoài dự án. Chưa chạy test cuối; không dùng mẫu này kết luận chất lượng tổng quát hoặc xếp hạng tốc độ. Otsu NumPy khớp ngưỡng và mask OpenCV trên 5/5 crop đã thử; JSON/CSV chứa thời gian median/IQR thực đo. Chưa có bằng chứng cải thiện accuracy do từng khối ở mẫu nhỏ này.

## Sửa Detection Baseline ngày 28/11/2026

Bổ sung nhánh black-hat để tạo ứng viên nét chữ tối, closing theo nhiều kích thước ảnh và contour bên trong vùng; giữ nhánh Sobel để hỗ trợ các chiều tương phản khác. Trước NMS, kiểm các vùng có nhiều component giống ký tự, sự đồng đều chiều cao, căn hàng/khoảng cách, một/hai dòng và màu chữ sáng. Khung được chỉnh theo cụm chữ và padding theo chiều cao ký tự; xếp hạng theo cấu trúc chữ thay cho ưu tiên diện tích lớn. Các quy tắc này không dùng SVM, YOLO, tọa độ hoặc text GT để chọn vùng. Lọc chữ sáng có độ bão hòa cao có thể bỏ sót kiểu biển/màu đặc biệt; cần kiểm thêm dữ liệu thật.

Đã dùng đúng một ảnh xe người dùng cung cấp ngoài workspace để phát triển và chẩn đoán. Trước sửa có 8 vùng, best IoU 0,055; sau sửa còn 1 vùng đúng, IoU 0,932, SVM hiện có đọc được chuỗi 36A44114. Tọa độ tham chiếu lấy từ tên file nguồn và kiểm bằng mắt, chỉ dùng chấm đầu ra. Bốn biến thể resize/độ sáng của cùng ảnh vẫn tìm được biển tại IoU ≥0,5; chúng không phải các mẫu độc lập. Chưa có benchmark ảnh xe hoặc test độc lập để kết luận tổng quát.

Ảnh trước/sau, snapshot mã cũ, hash input/model/mã và JSON/CSV nằm trong results/baseline_detection. Không khôi phục/import lại dataset cũ, không đổi dữ liệu train/SVM hoặc Proposed. Crop Recognition vẫn dùng dữ liệu wirqhuy-ocr; các số crop trước đây không được coi là kết quả định vị trên ảnh xe. 54 test phần mềm và AppTest với ảnh người dùng/model thật đã qua. UI hiển thị các nhánh/mask đại diện thật, số ứng viên trước/sau kiểm cấu trúc và các khung sau NMS; số vùng ở Detection không lấy từ chuỗi OCR.

## Sửa phân đoạn Baseline ngày 28/11/2026

Giữ nguyên checkpoint SVM và dữ liệu train. Khi mask ban đầu đã có ít nhất 6 vùng ký tự hợp lệ thì giữ đường xử lý đó; khi chưa đủ, thử chiều chữ/nền và ngưỡng Otsu trên toàn crop hoặc vùng trong crop, xử lý nét viền dài gần mép, lọc vùng sai chiều cao/hàng và hỗ trợ tách cụm dính bằng phép chiếu. Chọn mask chỉ theo hình học, không dùng chuỗi đáp án hoặc độ dài GT. Đây là heuristic có giới hạn, không bảo đảm tách đủ mọi biển. Thứ tự một/hai hàng vẫn dùng quy tắc hiện có và đã kiểm bằng test.

So trên cùng 200 crop validation, seed 42, model/hash và selected manifest cố định:

| Độ đo | Trước sửa | Sau sửa |
|---|---:|---:|
| Character Accuracy qua căn chỉnh | 42,93% | 52,19% |
| CER | 58,31% | 49,72% |
| Full Plate Accuracy | 37/200 = 18,5% | 40/200 = 20% |
| Lỗi xóa ký tự | 748 | 451 |

Giữ được cả 37 ca vốn đúng, thêm 3 ca đúng, không có ca vốn đúng bị sai cả biển trên tập này. Đây là kết quả phát triển trên validation đã được xem trong quá trình sửa, không phải test độc lập. Lỗi thay thế tăng 176 → 323, chèn tăng 20 → 31: tách được nhiều hơn chưa đồng nghĩa phân loại đúng; chất lượng SVM và nhãn tự sinh vẫn hạn chế. Không kết luận tốc độ cải thiện từ một lượt đo.

Artifacts trước/sau lưu ở results/baseline_segmentation/: selected.json khóa ảnh/nhãn/hash; pipeline_before.py là snapshot mã trước sửa; before.json/after.json chứa dự đoán từng ảnh; comparison.json/csv ghi tổng hợp/checksum/config/môi trường. Bảng sáu phương pháp trong results/research/crop đã chạy lại trên 5 crop bằng mã mới, tách với bảng trước/sau 200 crop. Checkpoint và manifest train đã kiểm checksum không đổi; 52 test qua, AppTest với model và crop thật qua. Chưa train lại hoặc chạy test cuối.

## CLI thực nghiệm

~~~powershell
./.venv/Scripts/python.exe -X utf8 app.py research --manifest data/ocr/validation.json --scope crop --limit 10 --output results/research/crop
./.venv/Scripts/python.exe -X utf8 app.py verify-otsu --manifest data/ocr/validation.json --limit 5 --repeats 50 --output results/research/crop
./.venv/Scripts/python.exe app.py check-splits --train data/ocr/train.json --validation data/ocr/validation.json --test data/ocr/test.json
~~~

UI dùng validation để phát triển. Chốt phương pháp/tham số trước khi đổi CLI sang test.json; không tune trên test. Số ảnh là ngân sách người chạy chọn, không phải mức tối thiểu do giảng viên quy định. Chạy lại cùng scope/output sẽ thay báo cáo ở đó; đổi --output để lưu lượt riêng.

## Huấn luyện Baseline tùy chọn

Model models/characters.joblib là HOG + SVM tuyến tính (SGD hinge/L2) từ pilot trước: 828 biển, 6.787 glyph tự gán nhãn, 27.148 biến thể mask, 33 lớp. Nhãn train vẫn verified=false, không phải GT ký tự đã kiểm. Metadata/checksum, phân bố lớp, confusion matrix và validation được lưu trong models/characters.joblib.metadata.json và results/auto_training/. Bốn cấu hình trong báo cáo cũ là các mask SVM, không phải YOLO/OCR mới.

Huấn luyện bằng CLI bên dưới, không bắt duyệt từng ảnh. Giao diện demo đã bỏ ba mục chọn model, kết quả huấn luyện và huấn luyện lại để tập trung nhận diện. Baseline tự dùng models/characters.joblib; chỉ khi cần cấu hình chạy riêng mới đặt biến môi trường VN_ALPR_BASELINE_MODEL. Train accuracy chỉ đo độ khớp nhãn tự sinh; validation đo chuỗi nguồn và giữ ca phân đoạn lỗi. Scaler/SVM chỉ fit train. Test chưa sử dụng. Các hàm UI huấn luyện/review cũ không được gọi trong trang demo hiện hành.

~~~powershell
./.venv/Scripts/python.exe -X utf8 app.py train-auto --train-plates 3000 --validation-plates 200
~~~

Không fine-tune YOLO/OCR trong ứng dụng. Nhánh Proposed chạy được khi thiếu SVM; so sánh với Baseline cần checkpoint SVM hợp lệ.

## Model pretrained và nguồn

Các trọng số được sao chép local từ C:/Users/viktor.duy/Downloads/plate-reader/plate-reader, không sửa project nguồn và không tải thêm dataset. src/pretrained.py thích nghi cách letterbox/tiền xử lý/chọn OCR của project đó; thay Otsu bằng mã NumPy và giữ Đ.

| File đích trong models/pretrained | File nguồn local | Nguồn upstream |
|---|---|---|
| plate-detector.onnx | models/plate-detector.onnx | [Open Image Models](https://github.com/ankandrew/open-image-models#plate-detection), MIT, bản quyền ankandrew; LICENSE-detector.txt giữ nguyên |
| ocr-det.onnx | .venv/Lib/site-packages/rapidocr/models/PP-OCRv6_det_small.onnx | [RapidOCR model list](https://rapidai.github.io/RapidOCRDocs/main/en/model_list/), PP-OCRv6 small detection |
| ocr-rec.onnx | .venv/Lib/site-packages/rapidocr/models/PP-OCRv6_rec_small.onnx | Cùng nguồn, PP-OCRv6 small recognition |

Trên máy mới cần đặt đúng ba file này, cài requirements rồi chạy; app kiểm thiếu file và không tự tải model. SHA-256 trọng số nằm trong study.json. Hai SHA OCR đã khớp bảng upstream. [RapidOCR model attribution](https://rapidai.github.io/RapidOCRDocs/main/en/model_licenses/) xác nhận model đăng ký dùng Apache-2.0, trọng số thuộc Baidu/PaddleOCR; bản license/attribution được lưu cạnh model. Không nhận đây là model nhóm tự huấn luyện.

## Kiểm thử và hồ sơ

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
./.venv/Scripts/python.exe -m unittest discover -s tests -v
~~~

Tests dùng fixture để kiểm phần mềm; số fixture không phải benchmark thật. Mã Otsu ở src/otsu.py thực hiện histogram/tổng tích lũy/tối đa phương sai giữa lớp bằng NumPy, không wrapper cv2.threshold. Benchmark so cùng uint8 Y, cùng phép >threshold và cả tìm ngưỡng + tạo mask, warm-up 5, median/IQR; không ép sai khác thành khớp.

[Thiết kế/độ đo](docs/README.md), [mapping và matrix yêu cầu](docs/REQUIREMENTS.md), [khai báo AI](reports/KHAI_BAO_AI.md). Nhóm cần tự rà, kiểm chứng và giải thích phần Otsu được AI hỗ trợ; chưa thể gọi đó là mã thành viên viết độc lập. Báo cáo khoa học, slide, video thao tác và đóng góp Git còn do nhóm hoàn thiện. Dataset trong repo là wirqhuy-ocr đã giải nén, 6.643 crop, cùng manifest ở data/ocr. Slide bài học, môi trường ảo, archive VOC cũ và file zip trùng không nằm trong repo.
