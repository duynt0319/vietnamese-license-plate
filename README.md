# Nhận dạng biển số xe Việt Nam

Demo chạy local: chọn một ảnh JPG/PNG, nhận diện biển số, xem chuỗi đọc được và từng bước xử lý. Repo này đã gồm mã nguồn, 6.643 crop wirqhuy-ocr, model HOG + SVM và trọng số YOLO/OCR. Sau khi clone, chỉ cần tạo môi trường ảo và cài thư viện là chạy được. Ứng dụng không tự tải model hay dataset.

Phạm vi demo là ảnh tĩnh. Không có webcam, video hay tracking.

## Yêu cầu

- Windows 64-bit, PowerShell
- [Python 3.13](https://www.python.org/downloads/) 64-bit. `requirements-lock.txt` được cài và chạy bằng Python 3.13.13
- Git

Kiểm tra phiên bản:

~~~powershell
py -3.13 --version
~~~

Cài thư viện cần mạng một lần. Các lần nhận diện sau dùng file trong `models/` và `data/`.

## Cài đặt và mở demo

Tại thư mục muốn đặt dự án:

~~~powershell
git clone https://github.com/duynt0319/vietnamese-license-plate.git
cd vietnamese-license-plate
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\run.ps1
~~~

Mở http://127.0.0.1:8502 . `run.ps1` giới hạn BLAS/OMP ở 1 luồng và chạy Streamlit ở `127.0.0.1:8502`. Đổi cổng khi 8502 đã bị chiếm:

~~~powershell
$env:VN_ALPR_PORT = "8503"
.\run.ps1
~~~

`requirements-lock.txt` khóa đúng phiên bản đã chạy, gồm Streamlit, OpenCV, scikit-learn, ONNX Runtime 1.32.0 và RapidOCR 3.10.0. `requirements.txt` chỉ ghi khoảng phiên bản tương thích.

Lần đầu bấm **Nhận diện** với Proposed sẽ nạp ONNX, thường mất vài giây. Ảnh upload tối đa 20 MB.

## Thử một ảnh có sẵn

1. Trong trang demo, chọn **Proposed** và **Biển đã cắt — đọc trực tiếp**.
2. Import file sau, tính từ thư mục dự án:

~~~text
data/raw/wirqhuy-ocr/lp_ocr_dataset_vi/imgs/val/car_268.jpg
~~~

3. Bấm **Nhận diện**. Nhãn của crop này là `30E19752`. Trên máy đã kiểm tra, nhánh Proposed đọc đúng chuỗi đó từ model trong repo.
4. Mở **Từng bước xử lý ảnh** để xem kênh Y, histogram, mask Otsu, closing và dòng OCR của đúng lượt chạy.
5. Chọn **Baseline** rồi nhận diện lại cùng ảnh. Baseline dùng `models/characters.joblib`. Checkpoint này còn đọc sai nhiều crop; ảnh mẫu trên không phải ca Baseline đọc đúng.
6. Với ảnh chụp cả xe, chọn **Ảnh xe — tìm biển rồi đọc**. Bộ wirqhuy-ocr chỉ có crop biển, nên không dùng bộ này để báo IoU hay precision/recall của detector.

Cuối trang có mục thực nghiệm. Chọn vài ảnh validation rồi bấm **Chạy so sánh và ablation**, hoặc chạy riêng kiểm chứng Otsu. Hai nút này không train lại model.

## Lệnh kiểm tra

PowerShell tại thư mục dự án:

~~~powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -X utf8 app.py research --manifest data/ocr/validation.json --scope crop --limit 1 --output results/check
.\.venv\Scripts\python.exe -X utf8 app.py verify-otsu --manifest data/ocr/validation.json --limit 5 --repeats 50 --output results/check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

`results/check` là thư mục đầu ra mới, không ghi đè `results/research`. Test trong `tests/` kiểm tra mã bằng fixture, không phải điểm chất lượng trên dataset.

## Nội dung repo

| Thành phần | Đường dẫn |
|---|---|
| Giao diện và CLI | `streamlit_app.py`, `app.py`, `run.ps1` |
| Xử lý ảnh, Otsu, HOG/SVM, YOLO/OCR | `src/` |
| Cấu hình Baseline | `configs/default.json` |
| 6.643 crop và nhãn chuỗi | `data/raw/wirqhuy-ocr/lp_ocr_dataset_vi` |
| Tập train / validation / test | `data/ocr/train.json`, `validation.json`, `test.json` |
| SVM đã train | `models/characters.joblib` |
| Detector và OCR | `models/pretrained/plate-detector.onnx`, `ocr-det.onnx`, `ocr-rec.onnx` |

Không nằm trong repo: thư mục `.venv`, slide bài học, archive VOC cũ và file zip trùng của wirqhuy-ocr. Bản crop đã giải nén là bản để chạy.

Nếu thiếu một trong ba file ONNX, ứng dụng báo `Thiếu model pretrained local` và không tự tải. Ba file đó đã được commit cùng mã.

## Hai nhánh nhận diện

| Nhánh | Định vị biển | Đọc ký tự |
|---|---|---|
| Baseline | Gaussian, Sobel/black-hat, Otsu NumPy, closing, contour và kiểm cấu trúc chữ | Otsu trên crop, sắp ký tự một hoặc hai dòng, HOG, SVM |
| Proposed | YOLOv9-t ONNX, đầu vào 640 | PP-OCRv6 small. Đọc ảnh màu và ảnh đã cân bằng histogram, Otsu NumPy, closing 3×3 |

Proposed giữ Đ, không sửa O/0 theo đáp án. Confidence là điểm mô hình, không phải accuracy trên dataset. Hai nhánh dùng detector và bộ đọc khác nhau, nên không gán toàn bộ chênh lệch cho bước tiền xử lý.

Ablation dùng chung checkpoint YOLO/OCR:

| Mã | Cấu hình |
|---|---|
| `classical` | Baseline với SVM hiện có |
| `pretrained_raw` | YOLO/OCR trên ảnh màu |
| `pretrained_full` | Proposed đủ histogram, Otsu và closing |
| `pretrained_no_equalize` | Bỏ cân bằng histogram |
| `pretrained_no_closing` | Bỏ closing |
| `pretrained_fixed128` | Đổi Otsu bằng ngưỡng 128 |

Otsu trong `src/otsu.py` tự tính bằng NumPy. Đối chiếu với OpenCV nằm ở lệnh `verify-otsu`.

## Dữ liệu và số đã ghi

Nguồn crop: [wirqhuy/vietnamese-license-plate-ocr](https://www.kaggle.com/datasets/wirqhuy/vietnamese-license-plate-ocr). Manifest chia lại theo biển, seed 42, vì split gốc có chuỗi trùng. Crop chỉ dùng để đo nhận dạng chuỗi, không đo định vị trên ảnh xe.

Chuỗi so khớp được viết hoa, bỏ khoảng trắng và dấu phân cách, giữ Đ. Full Plate Accuracy là tỷ lệ chuỗi đúng hoàn toàn. CER = (thay + xóa + chèn) / số ký tự đáp án. Character Accuracy là số ký tự đáp án khớp sau căn chỉnh Levenshtein, chia cho số ký tự đáp án.

Số validation của Baseline sau lần sửa phân đoạn, cùng 200 crop, nằm trong `results/baseline_segmentation`: Character Accuracy 52,19%, CER 49,72%, Full Plate Accuracy 40/200. Đây là kết quả phát triển trên validation, chưa phải test cuối. Lượt research nhỏ trên 5 crop nằm ở `results/research/crop`.

Train lại SVM là tùy chọn và không cần cho demo:

~~~powershell
.\.venv\Scripts\python.exe -X utf8 app.py train-auto --train-plates 3000 --validation-plates 200
~~~

Lệnh này ghi đè `models/characters.joblib`. Proposed không được fine-tune trong ứng dụng.

## Nguồn trọng số

| File | Nguồn |
|---|---|
| `models/pretrained/plate-detector.onnx` | [Open Image Models](https://github.com/ankandrew/open-image-models#plate-detection), MIT, bản quyền ankandrew. Giấy phép ở `models/pretrained/LICENSE-detector.txt` |
| `models/pretrained/ocr-det.onnx`, `ocr-rec.onnx` | PP-OCRv6 small qua RapidOCR. Mã RapidOCR và giấy phép model ghi ở `models/pretrained/LICENSE-RapidOCR.txt` và `MODEL_LICENSES.md`. Trọng số thuộc Baidu/PaddleOCR |

Ba file này không phải model do nhóm tự huấn luyện. SVM trong `models/characters.joblib` được train từ crop wirqhuy-ocr; nhãn glyph là nhãn tự căn chuỗi, `verified=false`.

## Tài liệu kèm theo

- [Thiết kế và độ đo](docs/README.md)
- [Yêu cầu và tiêu chí nghiệm thu](docs/REQUIREMENTS.md)
- [Khảo sát dữ liệu](docs/KHAO_SAT_DU_LIEU.md)
- [Đề cương](docs/PROJECT_PROPOSAL.md)
- [Khai báo AI](reports/KHAI_BAO_AI.md)

Phần Otsu tự cài có sự hỗ trợ của AI và được khai báo trong `reports/KHAI_BAO_AI.md`. Nhóm cần giải thích được mã và kết quả khi bảo vệ.
