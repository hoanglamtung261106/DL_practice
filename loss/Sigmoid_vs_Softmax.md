# So sánh `Sigmoid` vs `Softmax` (Multi-label vs Multi-class)

## 1. Bảng so sánh nhanh

| Tiêu chí | `Sigmoid` | `Softmax` |
| :--- | :--- | :--- |
| **Công thức** | $\sigma(z_i) = \dfrac{1}{1 + e^{-z_i}}$ | $\text{Softmax}(z_i) = \dfrac{e^{z_i}}{\sum_j e^{z_j}}$ |
| **Tính chất xác suất** | Tính **độc lập** cho từng lớp (tổng có thể $\ne 1$) | Các lớp **cạnh tranh nhau** (tổng luôn bằng `1.0`) |
| **Bài toán phù hợp** | **Binary** (2 lớp, 1 đầu ra) hoặc **Multi-label** (1 ảnh có nhiều nhãn cùng lúc) | **Multi-class** (1 ảnh chỉ thuộc **duy nhất 1** trong nhiều lớp) |
| **Hàm Loss đi kèm** | `nn.BCEWithLogitsLoss()` | `nn.CrossEntropyLoss()` |

---

## 2. Tại sao Multi-label bắt buộc dùng `Sigmoid` mà không dùng `Softmax`?
- Trong bài toán **Multi-label** (ví dụ: 1 bức ảnh có *cả* **Chó 90%**, **Mèo 85%**, **Cỏ 95%**), các nhãn tồn tại đồng thời và độc lập với nhau.
- Nếu dùng **`Softmax`**, tổng xác suất bắt buộc phải bằng `100%` $\implies$ các lớp đúng bị chia nhau xác suất (mỗi lớp chỉ còn ~30%), không thể cùng đạt 90% được.
- Dùng **`Sigmoid`** giúp mỗi nút đầu ra tự do dao động từ `0%` đến `100%` (lớp nào $> 50\%$ thì bật nhãn đó).

---

## 3. Sẽ ra sao khi dùng nhầm?
- **Dùng `Softmax` cho Multi-label:** Các nhãn đúng tự triệt tiêu xác suất lẫn nhau, model không thể dự đoán chính xác khi có từ 2 vật thể trở lên trong ảnh.
- **Dùng `Sigmoid` (`out_features=1`) cho 2 lớp (Chó/Mèo) với `CrossEntropyLoss()`:** Báo lỗi `IndexError` vì `CrossEntropyLoss` cần số đầu ra bằng số lớp (`2`).
