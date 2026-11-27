# Kịch bản thuyết trình hai luồng nhận dạng biển số Việt Nam

Thời lượng gợi ý 8–10 phút cho toàn bộ demo, trong đó 5–7 phút giải thích hai luồng. Bạn làm theo phần **Thao tác** và đọc các câu trong cột **Lời nói** khi chỉ vào ảnh tương ứng. Nếu cần quay ngắn, chỉ đọc câu mở đầu và đoạn tóm tắt cuối mỗi luồng.

## Chuẩn bị

- Mở ứng dụng tại http://127.0.0.1:8502 và refresh trang.
- Chuẩn bị ảnh xe gốc bạn vừa dùng trong app và [thư mục ảnh demo](<C:/Work-Space/FSB/Image and Video Processing/results/demo_samples>). Với ảnh xe, dùng file gốc; không import ảnh kết quả đã có khung xanh.
- Chạy thử một lần để nạp model. Mục Thực nghiệm đã có kết quả lưu; nếu dùng kết quả đó, nói rõ là đã chạy trước. Không cần train lại trong video.

## 1 Giới thiệu khoảng 20 giây

**Thao tác:** Để trang chính của ứng dụng trên màn hình.

**Lời nói:**

> Em chào thầy. Em là [họ tên], đại diện nhóm [tên nhóm]. Nhóm thực hiện ứng dụng nhận dạng biển số Việt Nam từ ảnh. Ứng dụng có hai phương pháp: Baseline xử lý ảnh cổ điển kết hợp HOG và SVM, và Proposed sử dụng YOLO cùng OCR pretrained để so sánh.

## 2 Luồng Baseline: xử lý ảnh cổ điển và HOG/SVM, khoảng 3–4 phút

**Thao tác:** Chọn **Baseline** → **Ảnh xe — tìm biển rồi đọc** → import ảnh xe gốc đã chuẩn bị → bấm **Nhận diện**. Chỉ vào khung biển, chuỗi kết quả, thời gian. Mở **Từng bước xử lý ảnh**, cuộn qua Giai đoạn 1 và Giai đoạn 2.

**Câu mở đầu:**

> Baseline có hai giai đoạn. Giai đoạn một tìm vị trí biển số bằng xử lý ảnh cổ điển. Giai đoạn hai tách từng ký tự và dùng HOG kết hợp SVM để nhận dạng.

### Giai đoạn 1: tìm vùng biển số

Luồng tổng quát: ảnh xe → ảnh xám → Gaussian → hai nhánh Sobel/black-hat → Otsu → closing → contour và kiểm tra cấu trúc chữ → lọc trùng vùng biển.

| Chỉ vào bước trong app | Lời nói |
|---|---|
| 1. Chuyển sang ảnh xám | Đầu tiên, ảnh màu được chuyển thành ảnh xám để tập trung vào độ sáng và giảm số kênh cần xử lý. |
| 2. Lọc nhiễu Gaussian | Tiếp theo, Gaussian làm mượt các biến động nhỏ, giúp bước phát hiện biên bớt nhạy với nhiễu. |
| 3a. Biên Sobel | Nhánh Sobel làm nổi các vị trí thay đổi độ sáng theo phương ngang, thường tương ứng với nét biên dọc của ký tự. Tuy nhiên, thân xe và cửa sổ cũng có thể tạo biên. |
| 3b. Black-hat | Song song với Sobel, nhánh black-hat làm nổi các nét tối nhỏ trên nền sáng. Hai nhánh này cùng tạo ứng viên để hỗ trợ tìm biển ở những điều kiện khác nhau. |
| 4a và 4b. Otsu | Otsu tự chọn ngưỡng để biến kết quả của mỗi nhánh thành ảnh đen trắng, giữ các vùng đặc trưng nổi bật. Đây chưa phải kết quả đọc chữ. |
| 5a–5d. Closing | Phép closing nối các nét gần nhau thành cụm. Chương trình thử nhiều kích thước phần tử cấu trúc để phù hợp biển dài và biển gần vuông; màn hình hiển thị các kết quả đại diện. |
| 6. Kiểm tra và chỉnh khung | Từ các contour, chương trình lọc vùng theo kích thước, tỷ lệ và mật độ biên. Sau đó kiểm tra cấu trúc các vùng giống ký tự, độ thẳng hàng, màu và điều chỉnh khung quanh cụm chữ. |
| 7. Vùng biển sau lọc trùng | Các vùng trùng hoặc chồng lấn được lọc lại để giữ vùng có điểm hình học tốt hơn. Khung xanh lúc này biểu diễn vị trí biển ứng viên. |

### Giai đoạn 2: đọc ký tự trên vùng biển

Luồng tổng quát: crop biển → hiệu chỉnh khi có góc hợp lệ → ảnh xám/resize → mask Otsu → tách và sắp ký tự → chuẩn hóa → HOG → SVM → ghép chuỗi.

| Chỉ vào bước trong app | Lời nói |
|---|---|
| 8. Cắt vùng biển số | Khi đã có tọa độ, chương trình cắt vùng biển để tập trung xử lý chữ, giảm ảnh hưởng của phần còn lại của xe. |
| 9. Hiệu chỉnh phối cảnh hoặc giữ crop | Nếu ước lượng được bốn góc hợp lệ, chương trình nắn vùng biển về dạng phẳng. Nếu chưa có góc hợp lệ thì giữ crop gốc; em mô tả theo trạng thái đang hiển thị. |
| 10. Ảnh xám và resize | Vùng biển được chuyển sang ảnh xám và resize giữ tỷ lệ để đưa việc phân đoạn về một kích thước xử lý thống nhất. |
| Chuẩn hóa chiều sáng/tối và bước 12. Otsu | Chương trình xử lý chiều sáng tối của chữ và dùng Otsu tách chữ khỏi nền. Mask dùng cho phân đoạn có ký tự trắng trên nền đen. Nếu mask ban đầu chưa có đủ vùng hợp lệ, chương trình thử các phương án ngưỡng và chọn bằng đặc điểm hình học. |
| Mask trước/sau xử lý viền, nếu xuất hiện | Khi cần, các nét viền dài gần mép được loại bớt để tránh nhầm khung biển với ký tự. Nếu không xuất hiện hai ảnh này thì không cần trình bày bước loại viền. |
| 13. Tách và sắp thứ tự ký tự | Các thành phần liên thông được lọc theo hình dạng; phép chiếu hỗ trợ tách một số cụm dính. Ký tự được sắp hàng trên trước, rồi từ trái sang phải để đọc biển một hoặc hai dòng. |
| 14. Chuẩn hóa glyph | Mỗi ảnh ký tự được đưa vào khung rộng 32, cao 40 pixel, giữ tỷ lệ và căn giữa để trích đặc trưng nhất quán. |
| 15. Vector HOG | HOG mô tả sự phân bố hướng biên của ký tự. Biểu đồ đang thấy là vector đặc trưng thực tế, sau đó được chuẩn hóa bằng scaler và đưa vào mô hình. |
| 16. Phân loại và ghép chuỗi | SVM đã huấn luyện dự đoán nhãn cho từng ký tự. Chương trình ghép các nhãn theo thứ tự đã xác định để tạo chuỗi biển số cuối cùng. |

**Đoạn tóm tắt Baseline:**

> Baseline tìm vùng biển từ các đặc điểm biên và hình dạng, sau đó tách ký tự để đưa vào HOG và SVM. Ưu điểm là các bước dễ quan sát và giải thích. Hạn chế là nếu tìm sai vùng hoặc tách sai ký tự thì phần nhận dạng phía sau cũng bị ảnh hưởng. Bộ tìm vùng không cần huấn luyện; mô hình SVM đọc ký tự cần được huấn luyện và ứng dụng đang nạp model đã lưu.

## 3 Luồng Proposed: YOLO và OCR pretrained, khoảng 2–3 phút

**Thao tác:** Đổi sang **Proposed**, giữ **Ảnh xe — tìm biển rồi đọc** và dùng cùng ảnh xe với Baseline để giải thích đủ hai giai đoạn. Bấm **Nhận diện**, mở **Từng bước xử lý ảnh**. Sau đó, nếu cần minh họa riêng biển một/hai dòng, đổi sang **Biển đã cắt — đọc trực tiếp** và dùng **01_bien_mot_dong.jpg**, **02_bien_hai_dong.jpg**. Chế độ crop bỏ qua YOLO.

**Câu mở đầu:**

> Proposed cũng có hai giai đoạn, nhưng dùng YOLO pretrained để tìm biển và OCR pretrained để đọc chữ. Trên mỗi vùng biển, OCR đọc cả ảnh màu và một phiên bản đã tiền xử lý.

### Giai đoạn 1: YOLO tìm vị trí biển

| Chỉ vào bước trong app | Lời nói |
|---|---|
| Ảnh letterbox 640 × 640 | Ảnh xe được resize giữ tỷ lệ và thêm phần đệm để tạo đầu vào 640 nhân 640 cho YOLO, tránh kéo méo hình ảnh. |
| Khung biển trên ảnh gốc | YOLO trả về các khung và điểm phát hiện. Chương trình lọc theo ngưỡng rồi chuyển tọa độ từ ảnh đầu vào về ảnh gốc. Điểm phần trăm trên khung là điểm phát hiện của model. |
| Crop biển đầu vào | Vùng biển được cắt theo khung đã tìm và chuyển sang giai đoạn OCR. YOLO ở đây tìm vị trí, còn chữ trên biển được đọc ở bước tiếp theo. |

### Giai đoạn 2: tiền xử lý, OCR và ghép chuỗi

Nhánh màu: crop biển → resize giữ tỷ lệ nếu cần → OCR.

Nhánh xử lý: cùng crop → kênh Y → cân bằng histogram → Otsu NumPy → closing 3 × 3 → OCR.

| Chỉ vào bước trong app | Lời nói |
|---|---|
| Ảnh resize giữ tỷ lệ | Nếu crop nhỏ, chương trình phóng lên trong giới hạn để đưa vào OCR, đồng thời giữ tỷ lệ của chữ. |
| Tách kênh Y | Với nhánh tiền xử lý, chương trình lấy kênh độ sáng Y để tập trung xử lý tương phản giữa chữ và nền. |
| Cân bằng histogram | Histogram được cân bằng để phân bố lại mức sáng. Mục đích là tăng sự phân biệt giữa các vùng sáng tối, nhưng hiệu quả cần được kiểm tra bằng thực nghiệm. |
| Otsu NumPy | Otsu tự chọn ngưỡng từ histogram để tạo ảnh nhị phân. Đây là vị trí Otsu trong Proposed: xử lý crop sau khi YOLO đã tìm biển. |
| Closing 3 × 3 | Sau khi chọn chiều chữ và nền, closing dùng phần tử 3 nhân 3 để hỗ trợ nối các nét nhỏ bị đứt. Nó cũng có thể làm dính nét nên cần kiểm tra qua ablation. |
| Ảnh tiền xử lý và các vùng dòng chữ | OCR pretrained phát hiện vùng chữ và đọc nội dung trên cả ảnh màu lẫn ảnh đã xử lý. Luồng này không cắt từng ký tự rồi dùng HOG/SVM như Baseline. |
| Chuỗi một/hai dòng | Với mỗi kết quả OCR, chương trình gom các vùng chữ theo hàng, đọc từ trên xuống và trái sang phải, chuyển chữ hoa và bỏ dấu phân cách khi tạo chuỗi cuối. Ví dụ minh họa: 36A và 417.04 được ghép thành 36A41704. |
| Bảng OCR hai đầu vào và Nguồn kết quả | Ảnh màu được ưu tiên. Nhánh xử lý được chọn nếu ảnh màu chưa đạt quy tắc mà nhánh xử lý đạt, hoặc hai nhánh đọc cùng chuỗi nhưng nhánh xử lý có điểm OCR cao hơn. Nếu hai chuỗi khác nhau thì chương trình không tự chọn chỉ vì một điểm số cao hơn. |
| Biển số và thời gian | Cuối cùng, ứng dụng hiển thị vùng biển, chuỗi nhận dạng và thời gian xử lý. Em đọc kết quả thực tế trên màn hình. |

**Đoạn tóm tắt Proposed và chuyển sang thực nghiệm:**

> Điểm khác biệt là Baseline phụ thuộc vào đặc trưng và quy tắc hình học do chương trình thiết kế, còn Proposed sử dụng các model đã học từ dữ liệu. YOLO và OCR là pretrained, không phải model nhóm huấn luyện từ đầu. Để đánh giá công bằng, phần tiếp theo so sánh hai phương pháp trên cùng tập crop có nhãn và dùng ablation để xem ảnh hưởng của từng khối tiền xử lý.

Nếu kết quả không đúng, nói: “Ảnh này cho thấy lỗi ở bước đang hiển thị; em giữ nguyên kết quả để minh họa giới hạn của phương pháp.” Chỉ nêu nguyên nhân chắc chắn quan sát được; khi chưa rõ, nói cần kiểm tra thêm.

## 4 Trình bày bảng thực nghiệm khoảng 50 giây

**Thao tác:** Mở **Thực nghiệm · so sánh, ablation và kiểm chứng Otsu**. Để **Số ảnh thực nghiệm = 5**. Hiển thị bảng đã lưu, hoặc bấm **Chạy so sánh và ablation** và chờ hoàn tất. Bấm tải CSV nếu muốn minh họa xuất kết quả.

**Lời nói nếu dùng bảng đã lưu:**

> Đây là kết quả đã chạy trước trên cùng năm crop validation có nhãn. Character Accuracy càng cao càng tốt, CER càng thấp càng tốt, còn Full Plate Accuracy yêu cầu đúng toàn bộ biển.
>
> Trong lượt này, Baseline chưa đúng toàn bộ biển nào, còn Proposed đúng ba trên năm biển. Năm ảnh chỉ là lượt kiểm tra nhỏ, chưa đủ để kết luận chất lượng tổng quát.
>
> Em bật mục Chi tiết ablation: giữ nguyên model, lần lượt bỏ cân bằng histogram, bỏ closing hoặc thay Otsu bằng ngưỡng 128. Trên năm ảnh này, các biến thể OCR có độ chính xác giống nhau, nên chưa thấy lợi ích về accuracy của tiền xử lý.

Nếu bấm chạy trực tiếp, thay câu đầu bằng “Em chạy các cấu hình trên cùng năm crop validation có nhãn”. Nếu rút ngắn thời gian chờ khi dựng video, thêm chú thích **Đã rút ngắn thời gian chờ xử lý**.

Trong bản demo ngắn này, chỉ cần trình bày bảng 5 ảnh. Không lấy tỷ lệ của bảng 200 ảnh để so trực tiếp với tỷ lệ ở bảng 5 ảnh.

## 5 Kiểm chứng Otsu khoảng 35 giây

**Thao tác:** Giữ 5 ảnh, đặt **Số lần đo thời gian Otsu trên mỗi crop = 50**. Bấm **Kiểm chứng Otsu NumPy với OpenCV**, chỉ vào số ngưỡng và mask khớp.

**Lời nói:**

> Phần Otsu được cài bằng NumPy, tính histogram và chọn ngưỡng làm phương sai giữa hai lớp lớn nhất. Nhóm đối chiếu với OpenCV về ngưỡng, ảnh nhị phân và thời gian.
>
> Trong lượt này, ngưỡng và mask khớp ở cả năm crop. Thời gian được đo sau warm-up và lặp nhiều lần, không tính đọc file hoặc giao diện.

Đọc số thực trên màn hình nếu chạy lại cho kết quả khác. Phần AI hỗ trợ viết mã và phạm vi nhóm tự thực hiện cần được khai báo đúng trong báo cáo.

## 6 Minh họa một lỗi khoảng 25 giây

**Thao tác:** Quay về phần import ảnh. Giữ **Proposed** và **Biển đã cắt — đọc trực tiếp**, chọn **04_anh_mo_doc_sai.jpg**, bấm **Nhận diện**.

**Lời nói:**

> Đây là một ảnh nhỏ và mờ nên hệ thống chưa đọc đúng. Ứng dụng vẫn giữ kết quả sai để phân tích. Những ca không đọc được hoặc đọc sai vẫn tham gia đánh giá, không được bỏ đi để tăng số liệu.

## 7 Kết thúc khoảng 20 giây

**Thao tác:** Giữ trang kết quả trên màn hình.

**Lời nói:**

> Ứng dụng đã minh họa được nhận dạng biển số, các bước xử lý, so sánh phương pháp và kiểm chứng Otsu. Hạn chế hiện tại là ảnh mờ, phân đoạn ký tự và khả năng tìm biển trên nền phức tạp.
>
> YOLO và OCR là model pretrained; SVM được train thử từ wirqhuy-ocr. Thực nghiệm định lượng chính hiện chỉ trên crop validation, chưa phải test cuối hoặc benchmark định vị trên nhiều ảnh xe. Em cảm ơn thầy.

## Kiểm tra nhanh trước khi nộp

- Thay họ tên và tên nhóm bằng thông tin thật; xem lại âm thanh và độ rõ của bảng.
- Giữ đúng loại ảnh: ảnh xe dùng **Ảnh xe — tìm biển rồi đọc**; ảnh trong thư mục demo dùng **Biển đã cắt — đọc trực tiếp**.
- Mô tả đúng kết quả đang hiển thị; giữ cả ví dụ thành công và thất bại. Điểm mô hình không phải accuracy trên dataset.
- Video minh họa sản phẩm hiện có. Báo cáo, slide, khai báo AI/nguồn model và phần thực nghiệm còn thiếu vẫn cần hoàn thiện theo hồ sơ nộp.
- Khi đăng video công khai, ẩn danh khuôn mặt, biển số và chuỗi định danh theo hướng dẫn học phần.
