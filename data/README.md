# Dữ liệu và nhãn wirqhuy-ocr

Nguồn duy nhất từ 28/11/2026: data/raw/wirqhuy-ocr/lp_ocr_dataset_vi. Người dùng đã tải dữ liệu, không tải thêm nguồn. Bộ gốc có 6.643 crop biển và nhãn chuỗi trong labels/{train,val}.txt; không có ảnh toàn xe hoặc box từng ký tự. Giữ Đ, không đổi thành D.

## Manifest

- data/ocr/train.json: 4.585 ảnh, 4.245 nhóm biển.
- data/ocr/validation.json: 983 ảnh, 910 nhóm biển.
- data/ocr/test.json: 980 ảnh, 910 nhóm biển.
- data/ocr/audit.json: lỗi/loại trùng, nhãn mâu thuẫn và checksum nguồn.

Importer chia lại theo biển, seed 42, vì split gốc có 166 chuỗi trùng. Crop/augmentation không được vượt split. Chưa xác minh near-duplicate/cùng cảnh. Bbox phủ toàn crop chỉ dùng làm vùng tham chiếu Recognition, không dùng để tuyên bố detector tìm đúng biển.

## Nhãn ký tự và model

app.py train-auto kiểm nguồn, tạo manifest và nhãn TRAIN có lọc trong data/automatic/. Nhãn tự sinh giữ verified=false và label_source=automatic_sequence_alignment. Không coi số component khớp chuỗi là bằng chứng nhãn đúng; không dùng glyph tự sinh làm GT validation/test. Validation dùng chuỗi nguồn, giữ mọi ca tách sai/không đọc được; test tách riêng.

Model HOG/SVM hiện có học nguồn này, không bị thay đổi khi bỏ dữ liệu cũ. Metadata/checksum và số đo validation ở models/characters.joblib.metadata.json và results/auto_training/. Train accuracy chỉ đo độ khớp nhãn tự sinh. Xem README gốc để chạy train bằng CLI; trang demo không có các panel train/review.

Hàm prepare_review nâng cao cũng đọc manifest data/ocr nếu nhóm chủ động cần gán nhãn glyph chuẩn. Nó lưu crop, lineage, trạng thái và chỉ xuất nhãn được xác nhận. Không phải điều kiện bắt buộc trước khi train thử tự động. Crop glyph GT cần box đúng một ký tự, nhãn và thứ tự đúng; scaler/SVM chỉ fit train.

## Đánh giá và nguồn

Thực nghiệm mặc định: Recognition trên crop validation, so Baseline với YOLO/OCR và ablation tiền xử lý, xuất Character Accuracy, CER, Full Plate Accuracy, ms/crop. Không báo IoU/P/R hoặc end-to-end bằng bộ crop này; demo ảnh xe tự import chỉ để quan sát.

Nguồn: https://www.kaggle.com/datasets/wirqhuy/vietnamese-license-plate-ocr . Metadata local ghi MIT, archive không có license text, provenance ảnh chưa kiểm chứng độc lập. Chi tiết QA/nhãn/leakage tại docs/KHAO_SAT_DU_LIEU.md. Bản trong Git là thư mục đã giải nén data/raw/wirqhuy-ocr cùng manifest data/ocr. File zip trùng và archive VOC cũ không được đưa lên.
