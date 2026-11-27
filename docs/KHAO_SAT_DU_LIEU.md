# Dữ liệu hiện hành: wirqhuy-ocr

Cập nhật 28/11/2026: người dùng chốt chỉ dùng wirqhuy-ocr. Nguồn cũ, manifest, crop review và kết quả gắn với nguồn cũ đã chuyển ra khỏi workspace. Không tiếp tục khảo sát/tải dữ liệu khác, không tự train lại.

## Nguồn và nội dung local

Nguồn đã được người dùng tải: https://www.kaggle.com/datasets/wirqhuy/vietnamese-license-plate-ocr . Thư mục data/raw/wirqhuy-ocr/lp_ocr_dataset_vi chứa labels/train.txt, labels/val.txt và ảnh crop biển. Nhãn gốc có 5.314 train + 1.329 val, tổng 6.643 cặp ảnh/chuỗi. Không có ảnh toàn xe hoặc box từng ký tự. Metadata Kaggle đã lưu local ghi MIT; archive không kèm license text và provenance ảnh chưa được kiểm chứng độc lập. Không coi nhãn metadata là chứng nhận quyền công bố ảnh.

Mỗi dòng labels là đường dẫn ảnh và chuỗi cách bằng tab. Giữ ký tự Đ, không đổi thành D. Mã prepare_ocr_manifests trong src/training_data.py chuẩn hóa nguồn, kiểm ảnh/chuỗi/hash, tách ảnh trùng byte nhưng nhãn mâu thuẫn, loại bản sao và chia lại theo biển vì split nguồn có 166 chuỗi trùng.

## Split và leakage

Manifest data/ocr/{train,validation,test}.json, audit ở data/ocr/audit.json. Sau làm sạch có 6.548 ảnh, 6.065 nhóm biển; train 4.585 ảnh/4.245 nhóm, validation 983 ảnh/910 nhóm, test 980 ảnh/910 nhóm. Tỷ lệ mục tiêu 70/15/15, seed 42; tỷ lệ ảnh có thể lệch vì giữ nguyên nhóm biển. Crop/augmentation kế thừa split, scaler/SVM chỉ fit train. Chưa xác minh near-duplicate/cùng cảnh hoặc overlap với corpus pretrain YOLO/OCR.

Nghiên cứu khóa selected.json cùng ảnh/nhãn/hash trước inference và loại danh tính/hash trùng train đã biết từ provenance của đúng checkpoint SVM. Cả sáu cấu hình cùng ảnh/GT. Không loại ảnh khó sau dự đoán. Test chưa dùng để chọn tham số; khóa phương pháp trước khi chạy test.

## Chuẩn bị ký tự và huấn luyện

Luồng app.py train-auto dùng crop nguồn → nắn nếu góc hợp lệ → thử bốn mask Otsu/CLAHE/Adaptive → kiểm số glyph/bố cục/kích thước/mật độ nét/khoảng cách/mask rỗng → căn chuỗi theo thứ tự. Nhãn TRAIN giữ verified=false, label_source=automatic_sequence_alignment; các bộ lọc không chứng minh nhãn từng glyph đúng. data/automatic/glyph_train.json lưu lineage/nhãn và audit. Loader chỉ nhận nhãn tự sinh khi opt-in, không dùng làm GT validation/test.

Model hiện hành models/characters.joblib là pilot HOG + SVM tuyến tính SGD, học 828 biển/6.787 glyph tự gán nhãn/27.148 biến thể, 33 lớp. Metadata và validation thật ở models/characters.joblib.metadata.json, results/auto_training/. Không train lại trong lượt đổi nguồn. Có thể train bằng CLI theo README gốc; Proposed dùng model pretrained local và không fine-tune trong ứng dụng.

Hàm review glyph nâng cao cũng đọc data/ocr, hỗ trợ Đ. Các hàm UI review/train cũ không được gọi trong trang demo. Nếu cần glyph GT để đánh giá classifier độc lập, phải kiểm box/nhãn/thứ tự và giữ split; hiện chưa có bộ glyph GT đã xác nhận cho nguồn này.

## Phạm vi đánh giá

Nguồn duy nhất này chỉ đo Recognition trên crop: Character Accuracy qua căn chỉnh chuỗi, CER, Full Plate Accuracy và ms/crop. Bbox full-image trong manifest chỉ biểu diễn crop tham chiếu, không phải GT định vị của ảnh xe. Chưa có dữ liệu để báo IoU, Precision/Recall Detection hoặc chất lượng end-to-end. Giao diện thực nghiệm bỏ lựa chọn ảnh xe và các cột detector N/A. Demo vẫn cho import ảnh xe để quan sát dự đoán; đó không phải benchmark có nhãn.

Kết quả nhỏ hiện giữ ở results/research/crop, gồm 5 crop validation và kiểm chứng Otsu 5/5 crop; chưa phải test cuối hoặc kết luận tổng quát. Phải ghi rõ phần đánh giá Detection còn thiếu khi đối chiếu yêu cầu giảng viên, không coi chỉ có code/demo là đủ nghiệm thu. Chỉ công bố ảnh/chuỗi theo quyền sử dụng và quy định ẩn danh.
