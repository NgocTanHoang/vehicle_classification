# Nhật ký Kaggle · 19/12/2026

[Demo Streamlit](https://vehicleclassification-dmejxgnf8jb2vfamfzeqvy.streamlit.app/) · [Báo cáo kỹ thuật](final_report.md) · [So sánh năm mô hình](model_comparison.csv)

Kaggle trả về **COMPLETE** cho cả hai notebook. Log ghi nhận GPU Tesla T4 và early stopping sau năm epoch liên tiếp không cải thiện Macro F1 trên validation. Không có lệnh huỷ, khởi chạy lại hay cập nhật notebook trong lần kiểm tra này. Thời gian dưới đây tính đến dòng cuối của log, bao gồm cả bước xuất notebook.

| Chỉ số | [Custom CNN v5](https://www.kaggle.com/code/ngctnhong/vehicle-7-class-custom-cnn-training/versions/5) | [ViT-B/16 v2](https://www.kaggle.com/code/ngctnhong/vehicle-7-class-vit-experiment/versions/2) |
|---|---:|---:|
| Thời gian theo log | 15 phút 47 giây | 14 phút 37 giây |
| Batch size | 64 | 32 |
| Learning rate ban đầu | 0,001 | 0,0001 |
| Epoch đã chạy / tối đa | 10/25 | 6/15 |
| Epoch được chọn | 5 | 1 |
| Validation accuracy tại epoch chọn | 57,40% | 90,32% |
| Validation Macro F1 | 0,5687 | 0,8954 |
| Test loss | 1,1198 | 0,3016 |
| Test đúng / tổng | 1.017/1.756 | 1.571/1.756 |
| **Test accuracy** | **57,92%** | **89,46%** |
| Macro precision | 0,6204 | 0,8984 |
| Macro recall | 0,5913 | 0,8771 |
| Macro F1 | 0,5793 | 0,8824 |
| Accuracy của bản local trước đó | 61,79% | 92,48% |
| Thay đổi theo số đã làm tròn | −3,87 điểm % | −3,02 điểm % |

## Đọc kết quả

![Ma trận theo số ảnh, nhãn thật trên hàng](figures/kaggle_confusion.png)

**Custom CNN** nhận đúng 118/270 xe đạp. Trong số 152 ảnh xe đạp sai, 88 ảnh bị đoán là xe máy. Mô hình nhận đúng 102/136 xe cứu hỏa nhưng precision chỉ đạt 49,28%, nghĩa là hơn một nửa dự đoán xe cứu hỏa là báo nhầm.

**ViT** nhận đúng 88/136 xe cứu hỏa. Trong 48 lỗi, 31 ảnh bị đoán là xe cứu thương và 10 ảnh bị đoán là xe tải. Precision xe cứu hỏa đạt 89,80% nhưng recall chỉ đạt 64,71%. Nếu mục tiêu là phát hiện đầy đủ xe cứu hỏa, EfficientNet-B0 nhận đúng thêm 36 ảnh trên cùng quy mô test.

## Lịch sử huấn luyện

![Đường học theo epoch](figures/training_curves.png)

AdamW cập nhật trọng số, CosineAnnealingLR điều chỉnh learning rate. Các cột accuracy và Macro F1 dưới đây đo trên validation. Lịch sử chỉ ghi loss trên train. Test được đánh giá với checkpoint tốt nhất, không có chuỗi test accuracy theo epoch.

### Custom CNN v5

[Lịch sử JSON](results/custom_cnn/history.json) · [Kết quả JSON](results/custom_cnn/metrics.json)

| Epoch | Train loss | Val loss | Val accuracy | Val Macro F1 | LR ghi nhận |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.6354 | 1.4208 | 42.37% | 0.4230 | 9.961e-04 |
| 2 | 1.3669 | 2.6705 | 19.82% | 0.1205 | 9.843e-04 |
| 3 | 1.2743 | 3.4926 | 24.26% | 0.1660 | 9.649e-04 |
| 4 | 1.2169 | 1.2434 | 53.59% | 0.5333 | 9.382e-04 |
| **5** | 1.1709 | 1.1674 | 57.40% | 0.5687 | 9.045e-04 |
| 6 | 1.1201 | 1.6980 | 39.29% | 0.3105 | 8.645e-04 |
| 7 | 1.0906 | 1.5443 | 47.21% | 0.4070 | 8.187e-04 |
| 8 | 1.0623 | 1.4879 | 42.82% | 0.4012 | 7.679e-04 |
| 9 | 1.0301 | 1.4917 | 43.51% | 0.3796 | 7.129e-04 |
| 10 | 1.0154 | 1.3284 | 48.18% | 0.4440 | 6.545e-04 |

### ViT-B/16 v2

[Lịch sử JSON](results/vit/history.json) · [Kết quả JSON](results/vit/metrics.json)

| Epoch | Train loss | Val loss | Val accuracy | Val Macro F1 | LR ghi nhận |
|---:|---:|---:|---:|---:|---:|
| **1** | 0.4577 | 0.2808 | 90.32% | 0.8954 | 9.891e-05 |
| 2 | 0.3114 | 0.5224 | 82.97% | 0.8238 | 9.568e-05 |
| 3 | 0.2735 | 0.3079 | 89.81% | 0.8921 | 9.045e-05 |
| 4 | 0.1909 | 0.4303 | 84.97% | 0.8450 | 8.346e-05 |
| 5 | 0.1644 | 0.3283 | 89.58% | 0.8951 | 7.500e-05 |
| 6 | 0.1181 | 0.3126 | 89.86% | 0.8920 | 6.545e-05 |

ViT giảm train loss từ 0,4577 xuống 0,1181. Macro F1 tại epoch 5 chỉ thấp hơn epoch 1 đúng 0,0003, nên checkpoint đầu tiên vẫn được giữ. Chênh lệch nhỏ này là lý do nên chạy lặp nhiều seed trước khi kết luận về cấu hình.

## Kiểm tra lại và tái lập

1. Trong môi trường đã xác thực Kaggle CLI, dùng các lệnh bên dưới để kiểm tra trạng thái mới nhất và tải riêng JSON theo đúng phiên bản. Thư mục đích tách biệt để tránh trộn kết quả giữa các lần chạy.
2. Đối chiếu tổng từng hàng ma trận với [số ảnh mỗi lớp](../data/metadata/split_report.csv). Tổng đường chéo chia 1.756 phải khớp accuracy. F1 từng lớp bằng hai lần số đúng chia tổng số ảnh thật và số ảnh dự đoán thuộc lớp đó.
3. Chạy `python reports/build_figures.py` từ thư mục gốc để dựng lại biểu đồ từ [bản lưu](results/). Script dùng NumPy và Matplotlib, kiểm tra accuracy, Macro F1 và epoch tốt nhất trước khi ghi bảng kết quả.
4. Để tái lập huấn luyện, đối chiếu [notebook 04](../notebooks/04_custom_cnn_training.ipynb) và [notebook 07](../notebooks/07_vit_experiment.ipynb) với phiên bản Kaggle tương ứng. Gắn dataset `ngctnhong/vehicle-7cls-processed` có `processed/{train,val,test}` và `metadata`. Notebook dùng Internet để lấy mã nguồn và trọng số pretrained. Ghi lại commit và phiên bản dataset vì mã clone từ nhánh mặc định có thể thay đổi. [Metadata hiện tại](../notebooks/kernel-metadata.json) chỉ trỏ đến ViT.
5. Khi dùng notebook 08, đặt cùng bộ `history.json`, `metrics.json` và `best_model.pth` vào `models/<model_key>/`. Notebook đọc mô hình local và có thể ghi lại CSV cùng biểu đồ. Chạy lại script ở bước 3 để khôi phục bản báo cáo đã lưu.

```powershell
kaggle kernels status ngctnhong/vehicle-7-class-custom-cnn-training
kaggle kernels status ngctnhong/vehicle-7-class-vit-experiment
kaggle kernels output ngctnhong/vehicle-7-class-custom-cnn-training/5 -p models/check/cnn_v5 --file-pattern '.*json$'
kaggle kernels output ngctnhong/vehicle-7-class-vit-experiment/2 -p models/check/vit_v2 --file-pattern '.*json$'
```
