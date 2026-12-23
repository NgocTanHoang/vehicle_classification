# Báo cáo Kỹ thuật: Phân loại Phương tiện Giao thông Đường bộ (7 Lớp)

[Streamlit Community Cloud](https://vehicleclassification-dmejxgnf8jb2vfamfzeqvy.streamlit.app/) · [Chi tiết hai phiên Kaggle](kaggle_runs.md) · [Bảng số liệu](model_comparison.csv)

**Kết quả ngày 19/12/2026.** EfficientNet-B0 dự đoán đúng 1.653/1.756 ảnh (94,13%). MobileNetV2 nhẹ hơn 6,86 MB và dự đoán sai nhiều hơn 22 ảnh. Cả hai mô hình đều có trọng số trong repository.

---

## 1. Kiểm định Dữ liệu (Data Audit) & Xử lý 5 Rủi ro Ban đầu

Bộ dữ liệu gốc (`data_final`) gồm **12.359 ảnh** (256×256) thuộc 8 lớp (`ambulance`, `bicycle`, `bus`, `car`, `fire_truck`, `motorcycle`, `taxi`, `truck`). Kết quả kiểm định trong `01_data_audit.ipynb` và `reports/audit/main_risks.csv` chỉ ra 5 rủi ro chính:

| # | Rủi ro ban đầu | Mức độ | Biện pháp xử lý đã thực thi |
|---|---|---|---|
| 1 | **Rò rỉ dữ liệu tăng cường (`aug_`)** (2.611 ảnh `aug_` nằm lẫn trong `raw/`) | Cao | Loại bỏ toàn bộ **2.611** ảnh có tiền tố `aug_` trước khi chia tập (`cleaning_summary.csv`). Chỉ dùng on-the-fly augmentation trên tập `train` trong DataLoader. |
| 2 | **Rò rỉ ảnh trùng lặp** giữa tập gốc và nguồn bổ sung | Cao | Lọc trùng 2 tầng: **77** ảnh trùng chính xác theo **MD5** và **288** ảnh gần trùng theo **pHash** (ngưỡng Hamming $\le 6$). Kiểm tra sau xuất xác nhận **0** trùng lặp MD5 giữa `train`, `val` và `test`. |
| 3 | **Chồng chéo nhãn `taxi` và `car`** (1.000 ảnh `taxi` cũ gồm 840 `aug_` và 160 gốc) | Trung bình | Gộp `taxi -> car` thành **7 lớp chuẩn**. Khi undersampling lớp `car` xuống 1.800 ảnh, giữ lại toàn bộ **157 ảnh `taxi` gốc sạch** bên trong `car` để mô hình vẫn nhận diện tốt taxi là xe hơi. |
| 4 | **Mất cân bằng lớp** (`ambulance` 86 ảnh gốc, `fire_truck` 160, `bicycle` 976, `truck` 1.402) | Trung bình | Kết hợp nguồn `external_sources` có sẵn và tải bổ sung từ **Open Images V7** (`+700` `bicycle`, `+500` `truck`, `+191` `fire_truck`). Lớp `fire_truck` đạt 905 ảnh nên áp dụng `class_weights = 1.849` trong `CrossEntropyLoss` (các lớp 1.800 ảnh dùng trọng số `0.9289`). |
| 5 | **File không hợp lệ / kích thước nhỏ** | Thấp | Loại bỏ **198** file `.xml` trong `kaggle_bicycle_dataset` (`non_image`); kiểm tra toàn bộ ảnh mở được bằng PIL RGB và cạnh ngắn $\ge 100$ px (`corrupted = 0`, `too_small = 0`). |

### Phân bố dữ liệu cuối cùng (`data/metadata/split_report.csv`)
Tổng cộng **11.705 ảnh sạch** được chia stratified tỷ lệ **70% / 15% / 15%** (`SEED = 42`):
- **Train:** `8.193` ảnh (`1.260`/lớp cho 6 lớp lớn; `633` cho `fire_truck`).
- **Validation:** `1.756` ảnh (`270`/lớp cho 6 lớp lớn; `136` cho `fire_truck`).
- **Test:** `1.756` ảnh (`270`/lớp cho 6 lớp lớn; `136` cho `fire_truck`).

![Class Distribution](figures/class_distribution.png)

---


## 2. So sánh năm mô hình

Ảnh được chuẩn hóa trực tiếp về 256 × 256, lưu JPEG chất lượng 70. Khi huấn luyện, phép cắt ngẫu nhiên, thay đổi màu, nén JPEG và làm mờ giúp mô hình tiếp xúc với nhiều mức chất lượng ảnh. Khi đánh giá, ảnh được đổi về 224 × 224 rồi chuẩn hóa theo ImageNet. Xem [mã biến đổi ảnh](../src/data/augmentation.py) và [kiểm định sau chuẩn hóa](audit/shortcut_after_direct_resize.json).

| Model | Parameters | Size (MB) | Best epoch | Val Macro F1 | Test accuracy | Test Macro F1 | Fire truck F1 | Truck recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HOG + LinearSVC | — | 0.14 | — | 0.5452 | **54.27%** | 0.5216 | 0.3215 | 24.07% |
| Custom CNN v5 | 390,695 | 1.50 | 5 | 0.5687 | **57.92%** | 0.5793 | 0.5948 | 38.52% |
| MobileNetV2 v6 | 2,232,839 | 8.75 | 9 | 0.9254 | **92.88%** | 0.9251 | 0.8806 | 88.89% |
| EfficientNet-B0 v3 | 4,016,515 | 15.61 | 11 | 0.9386 | **94.13%** | 0.9388 | 0.9051 | 88.15% |
| ViT-B/16 v2 | 85,804,039 | 327.37 | 1 | 0.8954 | **89.46%** | 0.8824 | 0.7521 | 73.33% |

![Độ chính xác và số ảnh dự đoán đúng](figures/test_accuracy.png)

Accuracy là tỷ lệ ảnh đúng trên toàn bộ tập test. Macro F1 lấy trung bình F1 của bảy lớp với trọng số bằng nhau. Mỗi checkpoint được chọn theo Macro F1 trên validation. Với HOG, StandardScaler và LinearSVC dùng đặc trưng ảnh 64 × 64, tham số C được chọn là 0,005 theo [notebook 03](../notebooks/03_ml_baseline_hog_svm.ipynb).

### Diễn biến huấn luyện

![Accuracy, Macro F1 và loss theo epoch](figures/training_curves.png)

Vòng tròn đánh dấu epoch được chọn. MobileNetV2 đạt đỉnh ở epoch 9/14, EfficientNet-B0 ở 11/16. Với Custom CNN và ViT, loss trên train tiếp tục giảm sau epoch tốt nhất nhưng Macro F1 trên validation không vượt đỉnh cũ. [Báo cáo Kaggle](kaggle_runs.md) ghi lại từng epoch và so sánh với checkpoint trước đó.

![So sánh F1 từng lớp](figures/class_f1.png)

MobileNetV2 nhận đúng 240/270 xe tải, hơn EfficientNet-B0 hai ảnh. Ngược lại, EfficientNet-B0 nhận đúng 124/136 xe cứu hỏa, hơn MobileNetV2 sáu ảnh. Nếu cần ưu tiên một loại xe, có thể dùng recall của lớp đó để đánh giá bên cạnh accuracy chung.

## 3. Phân tích 103 lỗi của EfficientNet-B0

| Lớp | Precision | Recall | F1 | Đúng / tổng |
|---|---:|---:|---:|---:|
| ambulance | 0.9590 | 0.9519 | 0.9554 | 257/270 |
| bicycle | 0.9670 | 0.9778 | 0.9724 | 264/270 |
| bus | 0.9813 | 0.9741 | 0.9777 | 263/270 |
| car | 0.9308 | 0.8963 | 0.9132 | 242/270 |
| fire_truck | 0.8986 | 0.9118 | 0.9051 | 124/136 |
| motorcycle | 0.9636 | 0.9815 | 0.9725 | 265/270 |
| truck | 0.8686 | 0.8815 | 0.8750 | 238/270 |

![Ma trận nhầm lẫn của EfficientNet-B0](figures/confusion_matrix.png)

Đọc theo hàng để biết ảnh thật bị gán sang lớp nào. Cặp xe hơi và xe tải chiếm 28/103 lỗi, gồm 17 xe hơi bị đoán là xe tải và 11 lỗi chiều ngược lại. Cặp xe tải và xe cứu hỏa có 15 lỗi, gồm 10 xe tải bị đoán là xe cứu hỏa và 5 lỗi chiều ngược lại. Hai cặp này chiếm 41,7% tổng số lỗi. Nên kiểm tra thủ công các ảnh này trước khi bổ sung dữ liệu hoặc thay đổi nhãn.

![Ví dụ dự đoán](figures/sample_predictions.png)

![Minh họa Grad-CAM](figures/gradcam_examples.png)

Grad-CAM làm nổi bật vùng ảnh đóng góp cho điểm của lớp dự đoán. Khi xem một lỗi, hãy đối chiếu vùng nổi bật với thân xe, bánh xe và nền. Một bản đồ riêng lẻ chưa đủ để kết luận mô hình dựa vào nền.

## 4. Triển khai và giới hạn

Ứng dụng Streamlit tải checkpoint PyTorch, trả về ba lớp có xác suất cao nhất và hỗ trợ Grad-CAM cho hai CNN triển khai. Ảnh đầu vào nên có một phương tiện chính. Taxi được tính vào xe hơi. Với cảnh nhiều phương tiện, cần tách từng đối tượng trước khi phân loại. Mô hình luôn chọn trong bảy nhãn nên ảnh ngoài phạm vi vẫn có thể nhận điểm cao.

Theo [benchmark CPU](../models/efficientnet_b0/onnx_benchmark.json), với batch 1, 10 lần làm nóng và 100 lần đo, ONNX FP32 mất 16,45 ms/ảnh so với 69,07 ms của PyTorch FP32. Hai bản trùng Top-1 trên 8/8 ảnh kiểm tra. Phép đo này chỉ phản ánh thời gian suy luận trên máy đo. Bản INT8 chỉ khớp 3/8 ảnh và mất 80,11 ms nên bị loại.

Các kết quả phản ánh một lần chạy cho mỗi cấu hình. Muốn đánh giá độ ổn định, cần lặp lại trên nhiều seed với cùng tập chia và cố định phiên bản mã nguồn. Ưu tiên thu thập thêm xe cứu hỏa ở các góc chụp khác nhau và kiểm thử độc lập trên ảnh đường phố.
