# 🏦 Hệ thống Chấm điểm Tín dụng & Thẩm định Khoản vay (DT03)

> **Học phần:** Học máy (`INFO3150`) — Lớp `IT24M`  
> **Nhóm:** Nhóm 05  
> **Đề tài:** `DT03` — Hệ thống Chấm điểm Tín dụng & Thẩm định Khoản vay  

---

## 👥 Thành viên & Phân công

| Vai trò | Họ và tên | MSSV | GitHub Username | Nhiệm vụ chính |
| :--- | :--- | :---: | :---: | :--- |
| **SV1 (Data & Leader)** | Lê Trung Phong | `107328` | `phongleab2025` | Thu thập dữ liệu, EDA, làm sạch & tiền xử lý (`01_eda_preprocessing.ipynb`) |
| **SV2 (Modeling & Eval)** | Vũ Tiến Dũng | `107320` | `zorobmt159` | Huấn luyện & so sánh 6 mô hình, Threshold Tuning (`02_modeling_evaluation.ipynb`, `src/train.py`, `models/`) |
| **SV3 (App UI & Docs)** | Lục Quang Thắng | `108848` | `thangcodejava-web` | Giao diện Web Streamlit (`app.py`), Báo cáo & Slide (`report/`) |

---

## 📁 Cấu trúc Thư mục

```text
IT24M_Nhom05_ChamDiemTinDung/
├── data/                 # Dataset Loan Approval Prediction (Kaggle)
├── notebooks/            # 01_eda_preprocessing.ipynb & 02_modeling_evaluation.ipynb
├── models/               # File model & pipeline đã lưu (.joblib / .keras)
├── src/train.py          # Script huấn luyện độc lập tái lập kết quả (SV2)
├── report/               # BaoCao_Nhom05.pdf & Slide_Nhom05.pdf (SV3)
├── app.py                # Ứng dụng Web Demo Streamlit (SV3)
├── requirements.txt      # Danh sách thư viện cài đặt
└── README.md             # Mô tả đề tài & hướng dẫn chạy
```

---

## ⚙️ Hướng dẫn chạy nhanh (Phần SV2 — Modeling)

1. Cài đặt thư viện:
   ```bash
   pip install -r requirements.txt
   ```
2. Đặt file dataset `loan_data.csv` (bộ *Loan Approval Prediction* trên Kaggle) vào thư mục `data/loan_data.csv`.
3. Chạy huấn luyện & đánh giá toàn bộ 6 mô hình:
   ```bash
   python src/train.py --data data/loan_data.csv
   ```
   Hoặc mở `notebooks/02_modeling_evaluation.ipynb` trên **Google Colab** để chạy từng bước và xem biểu đồ trực quan.
