# Vehicle Image Classification

Dự án phân loại phương tiện giao thông đường bộ (7 lớp chuẩn hóa sau kiểm định dữ liệu: `ambulance`, `bicycle`, `bus`, `car`, `fire_truck`, `motorcycle`, `truck`).

## Cấu trúc thư mục
- `data/`: Dữ liệu thô (`raw/`), dữ liệu đã xử lý (`processed/train|val|test/`), và metadata (`metadata/`).
- `notebooks/`: Quy trình từ kiểm định (`01_`), tiền xử lý (`02_`), baseline ML (`03_`), huấn luyện Deep Learning (`04_`–`07_`), đến đánh giá tổng hợp (`08_`).
- `src/`: Mã nguồn module hóa (`data/`, `models/`, `training/`, `evaluation/`, `inference/`, `config.py`).
- `models/`: Trọng số mô hình (`hog_svm/`, `custom_cnn/`, `mobilenetv2/`, `efficientnet_b0/`, `vit/`, `detection/`).
- `reports/`: Kết quả kiểm định (`audit/`), biểu đồ (`figures/`), báo cáo tiền xử lý (`preprocessing/`), và báo cáo tổng kết (`final_report.md`).
- `app/`: Ứng dụng demo Streamlit (`streamlit_app.py`) và ảnh mẫu (`sample_images/`).

## Cài đặt
```bash
pip install -r requirements.txt
```
