# Báo cáo Kết quả Thực hành: Phân loại Chó / Mèo (PyTorch CNN)

Nguồn kết quả: [classify_dog_cat.ipynb](file:///d:/hoc_viec/my_practice/classify_dog_cat/classify_dog_cat.ipynb) (chạy trên Kaggle GPU `cuda`).

---

## 1. Dữ liệu & Tiền xử lý
- **Tập train:** 19.998 ảnh (9.999 Cat + 9.999 Dog), `shuffle=True`.
- **Tập test:** 5.000 ảnh (2.500 Cat + 2.500 Dog).
- **Transform (`v2.Compose`):** `v2.RGB()` ➔ `v2.Resize((224, 224))` ➔ `v2.ToImage()` ➔ `v2.ToDtype(torch.float32, scale=True)`.
- **DataLoader:** `batch_size = 128`, `num_workers = 2`, `pin_memory = True`.

---

## 2. Kiến trúc Mô hình & Huấn luyện
- **Mô hình (`NeuralNetwork`):** CNN 2 tầng tự xây dựng:
  - `Conv2d(3, 16, kernel_size=3, padding=1)` ➔ `ReLU` ➔ `MaxPool2d(2)`
  - `Conv2d(16, 32, kernel_size=3, padding=1)` ➔ `ReLU` ➔ `MaxPool2d(2)`
  - `Flatten()` ➔ `Linear(32 * 56 * 56, 2)`
- **Hàm Loss:** `nn.CrossEntropyLoss()`
- **Optimizer:** `torch.optim.Adam(model.parameters(), lr=1e-3)`
- **Số Epoch:** 10 epochs

---

## 3. Kết quả Đánh giá (trên 5.000 ảnh Test)

| Chỉ số | Kết quả |
| :--- | :--- |
| **Tổng ảnh test** | 5.000 |
| **Số ảnh đoán đúng** | 3.756 |
| **Accuracy** | **75.12%** |
| **Precision (Dog)** | **0.7595** |
| **Recall (Dog)** | **0.7352** |
| **F1-score (Dog)** | **0.7472** |
| **Cat đoán đúng** | 1.918 / 2.500 (76.72%) |
| **Dog đoán đúng** | 1.838 / 2.500 (73.52%) |

### Nhận xét:
- Mô hình học ổn định, không bị lệch lớp (tỷ lệ đoán đúng `Cat` 76.72% và `Dog` 73.52% khá cân bằng).
- Với mạng CNN 2 tầng cơ bản tự viết từ đầu, mức **75.12%** là kết quả tốt cho bước làm quen quy trình PyTorch end-to-end.

---

## 4. Hướng cải thiện tiếp theo (để lên 90%–98%)
1. **Thêm tầng CNN + `BatchNorm2d` + `Dropout`** để mạng trích xuất đặc trưng sâu hơn và chống học vẹt.
2. **Data Augmentation** cho tập train (`v2.RandomHorizontalFlip()`, `v2.RandomRotation(15)`).
3. **Transfer Learning:** Dùng mô hình pre-trained như `ResNet18` từ `torchvision.models`.

---

## 5. Quy mô & Dung lượng Mô hình
- **Tổng số tham số (Parameters):** **205.794** tham số (~205,8K):
  - `Conv2d(3, 16, 3×3)`: 448 tham số
  - `Conv2d(16, 32, 3×3)`: 4.640 tham số
  - `Linear(100.352, 2)`: 200.706 tham số *(chiếm 97,5% tổng số tham số)*
- **Dung lượng trọng số (`float32`, 4 bytes/tham số):** ~**804 KB** (~**0,79 MB**), rất nhẹ.
