# Báo cáo Kỹ thuật: Phân loại Phương tiện Giao thông Đường bộ (7 Lớp)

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

![Class Distribution](../figures/class_distribution.png)

---

## 2. So sánh Hiệu năng 5 Mô hình

Số liệu trích xuất trực tiếp từ `models/*/metrics.json`, `models/*/history.json`, và `reports/model_comparison.csv`:

| Mô hình | Tham số | Kích thước | Epochs chạy / Best | Val Macro F1 | Test Accuracy | Test Macro F1 | `fire_truck` F1 | `truck` Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HOG + LinearSVC** (`C=0.005`) | — | 0.14 MB | — | 0.5489 | 55.81% | 0.5370 | 0.3566 | 26.67% |
| **Custom CNN** | 390,695 | 1.50 MB | 13 / 8 | 0.5981 | 61.79% | 0.6184 | 0.6351 | 36.67% |
| **MobileNetV2** | 2,232,839 | 8.75 MB | 7 / 2 | 0.9171 | 91.40% | 0.9082 | 0.8350 | 80.37% |
| **EfficientNet-B0** | 4,016,515 | 15.61 MB | 19 / 14 | **0.9455** | **94.59%** | **0.9426** | 0.9030 | **87.78%** |
| **ViT-B/16** | 85,804,039 | 327.37 MB | 15 / 11 | 0.9293 | 92.48% | 0.9228 | **0.9064** | 80.00% |

### Diễn biến huấn luyện (`../figures/training_curves.png`)
- **Custom CNN** hội tụ chậm và dừng sớm ở epoch 13 (best val Macro F1 = `0.5981` tại epoch 8, `val_loss = 1.1129`), bị giới hạn bởi dung lượng biểu diễn nhỏ (`390K` tham số) khi học từ đầu trên 8.193 ảnh.
- **MobileNetV2** đạt đỉnh rất nhanh ngay epoch 2 (`val_macro_f1 = 0.9171`) rồi dao động nhẹ đến epoch 7 khi `EarlyStopping` kích hoạt.
- **EfficientNet-B0** học ổn định nhất: `train_loss` giảm đều xuống `0.0203` tại epoch 14 với `val_macro_f1 = 0.9455` (`val_loss = 0.2038`), không có dấu hiệu overfit nặng.
- **ViT-B/16** đạt đỉnh ở epoch 11 (`val_macro_f1 = 0.9293`, `val_loss = 0.2867`), nhưng cần nhiều dữ liệu hơn để vượt CNN pretrained trên các góc chụp phức tạp.

![Training Curves](../figures/training_curves.png)

---

## 3. Phân tích Lỗi Chi tiết — EfficientNet-B0

### Kết quả từng lớp trên tập Test (`1.756` ảnh)
| Lớp | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `ambulance` | 0.9571 | 0.9926 | 0.9745 | 270 |
| `bicycle` | 0.9697 | 0.9481 | 0.9588 | 270 |
| `bus` | 0.9744 | 0.9852 | 0.9797 | 270 |
| `car` | 0.9222 | 0.9222 | 0.9222 | 270 |
| `fire_truck` | 0.9167 | 0.8897 | 0.9030 | 136 |
| `motorcycle` | 0.9635 | 0.9778 | 0.9706 | 270 |
| `truck` | 0.9011 | 0.8778 | 0.8893 | 270 |

### Phân tích từ Ma trận Nhầm lẫn (`../figures/confusion_matrix.png`)
Trong tổng số **1.756** ảnh test, EfficientNet-B0 dự đoán đúng **1.661** ảnh và nhầm **95** ảnh (tỷ lệ lỗi **5.41%**). Các cụm nhầm lẫn chính:
1. **`truck` ↔ `car` (27/95 lỗi — lớn nhất):** 14 ảnh `truck` bị đoán thành `car` và 13 ảnh `car` bị đoán thành `truck`. Nguyên nhân thường gặp là xe bán tải (pickup), SUV cỡ lớn hoặc xe tải nhỏ chụp góc chính diện có hình khối đầu xe tương đồng.
2. **`truck` ↔ `fire_truck` (18/95 lỗi — lớn thứ hai):** 9 ảnh `truck` bị đoán thành `fire_truck` và 9 ảnh `fire_truck` bị đoán thành `truck`. Nguyên nhân là xe tải thùng màu đỏ hoặc xe cứu hỏa chụp góc khuất thiết bị chuyên dụng (thang, vòi rồng).
3. **`bicycle` ↔ `motorcycle` (8/95 lỗi):** 7 ảnh `bicycle` bị đoán thành `motorcycle` và 1 ảnh ngược lại, chủ yếu ở các góc chụp xa hoặc xe đạp điện/xe máy thân mảnh.
4. Các lớp `ambulance` (`268/270`, Recall `99.26%`), `bus` (`266/270`, Recall `98.52%`) và `motorcycle` (`264/270`, Recall `97.78%`) đạt độ phân tách rất cao.

![Confusion Matrix](../figures/confusion_matrix.png)

### Trực quan hóa Grad-CAM (`../figures/gradcam_examples.png`)
Bản đồ nhiệt Grad-CAM tại tầng tích chập cuối (`features[-1]`) của EfficientNet-B0 cho thấy:
- Ở các mẫu đoán đúng, mô hình tập trung chính xác vào vùng đặc trưng nhận diện: thân xe buýt/cứu thương, bánh nan hoa/khung xe đạp, thang và thân đỏ xe cứu hỏa.
- Ở các mẫu đoán sai (`truck` ↔ `fire_truck`, `car` ↔ `truck`), vùng chú ý thường bị kéo vào màu sơn đỏ của cabin xe tải hoặc phần đầu xe bán tải bị che khuất thùng sau.

![Grad-CAM Examples](../figures/gradcam_examples.png)

---

## 4. Đánh giá Trade-off: Độ chính xác vs Triển khai

- **EfficientNet-B0 (`15.61 MB`, `4.02M` tham số):** Điểm cân bằng tối ưu nhất — đạt độ chính xác cao nhất (**94.59%**, Macro F1 **0.9426**) với kích thước nhỏ gọn, phù hợp làm mô hình mặc định cho cả server và edge.
- **MobileNetV2 (`8.75 MB`, `2.23M` tham số):** Nhẹ hơn EfficientNet-B0 gần 2×, đạt **91.40% Accuracy** và Recall `fire_truck` cao nhất (**91.18%**), rất phù hợp cho thiết bị di động hoặc CPU yếu.
- **ViT-B/16 (`327.37 MB`, `85.80M` tham số):** Nặng gấp ~21× EfficientNet-B0 nhưng Test Accuracy thấp hơn (**92.48%** vs **94.59%**), chỉ nhỉnh hơn nhẹ ở `fire_truck` F1 (`0.9064` vs `0.9030`). Không tối ưu để triển khai thực tế với quy mô dữ liệu hiện tại.

---

## 5. Hạn chế & Hướng phát triển

1. **Bổ sung dữ liệu `fire_truck`:** Hiện `fire_truck` mới có `905` ảnh; cần thu thập thêm ~700–900 ảnh đa dạng góc chụp để nâng `fire_truck` và `truck` vượt ngưỡng `92%` F1.
2. **Tích hợp Object Detection:** Kết hợp `models/detection/yolov5s.pt` làm bước tiền xử lý cắt vùng phương tiện (crop bounding box) trước khi phân loại để xử lý ảnh giao thông có nhiều xe hoặc nền phức tạp.
3. **Tối ưu suy luận:** Chuyển đổi `EfficientNet-B0` sang ONNX / TensorRT (FP16) cho bài toán phân loại thời gian thực trên luồng camera giao thông.
