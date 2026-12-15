# `nn.ReLU` (Rectified Linear Unit)

## 1. Khái niệm
`nn.ReLU()` là **hàm kích hoạt phi tuyến (Activation Function)** phổ biến nhất trong Deep Learning. Nó giữ nguyên các giá trị dương và triệt tiêu toàn bộ các giá trị âm về `0`.

---

## 2. Công thức & Kích thước

- **Công thức:**
  $$\text{ReLU}(x) = \max(0, x) = \begin{cases} x & \text{nếu } x > 0 \\ 0 & \text{nếu } x \le 0 \end{cases}$$
- **Đạo hàm:** Bằng `1` khi $x > 0$, và bằng `0` khi $x \le 0$.
- **Kích thước đầu ra:** Giữ nguyên **100%** shape của đầu vào.
- **Số tham số:** **`0`** (không có trọng số để học).

---

## 3. Vai trò trong kiến trúc
- Đưa **tính phi tuyến (non-linearity)** vào mạng nơ-ron.
- Đóng vai trò như công tắc "bật/tắt" neuron: chỉ những đặc trưng có tín hiệu dương mạnh mới được truyền đi tiếp, nhiễu âm bị tắt về `0`.

---

## 4. Ưu điểm & Nhược điểm
- **Ưu điểm:**
  - Tính toán siêu nhanh (chỉ là phép so sánh `> 0`, không có hàm mũ $e^x$ như Sigmoid/Tanh).
  - Khắc phục tốt lỗi **triệt tiêu đạo hàm (Vanishing Gradient)** ở vùng dương (vì đạo hàm luôn bằng `1`).
  - Tạo độ thưa (sparsity): nhiều neuron bằng `0` giúp mạng nhẹ và bớt nhiễu.
- **Nhược điểm:**
  - **Dying ReLU:** Nếu một neuron bị đẩy xuống vùng âm hoàn toàn cho mọi ảnh (vì `lr` quá lớn), đạo hàm của nó luôn bằng `0` $\rightarrow$ trọng số của neuron đó "chết" vĩnh viễn không cập nhật được nữa.

---

## 5. Lưu ý thực chiến
- Đặt `ReLU` **ngay sau** `Conv2d` hoặc `Linear` (hoặc sau `BatchNorm2d` nếu có).
- **Tuyệt đối không** đặt `ReLU` ở lớp đầu ra cuối cùng nếu dùng `CrossEntropyLoss`, vì `logits` cần có cả số âm lẫn số dương.
- Nếu gặp hiện tượng Dying ReLU, có thể thay bằng `nn.LeakyReLU(0.01)` hoặc `nn.GELU()`.

---

## 6. Các câu hỏi "Tại sao?"
1. **Tại sao bắt buộc phải có hàm kích hoạt như `ReLU` giữa các lớp `Conv2d` / `Linear`?**
   - Vì `Conv2d` và `Linear` đều là phép tính tuyến tính ($Wx + b$). Nhiều lớp tuyến tính chồng lên nhau không có `ReLU` gộp lại cũng chỉ tương đương **1 lớp tuyến tính duy nhất**, không thể học được đường cong hay hình khối phức tạp.
2. **Tại sao trong các lớp ẩn của CNN người ta chọn `ReLU` thay vì `Sigmoid`?**
   - `Sigmoid` có đạo hàm cực đại chỉ bằng `0.25` (ở 2 đầu gần như bằng `0`). Qua nhiều tầng nhân với nhau, đạo hàm bị teo nhỏ về `0` khiến các tầng đầu không học được. `ReLU` có đạo hàm bằng `1` ở vùng dương nên truyền gradient xuyên suốt tốt hơn nhiều.

---

## 7. Các câu hỏi "Sẽ ra sao khi...?"
1. **Sẽ ra sao khi bỏ hết `ReLU` khỏi `nn.Sequential`?**
   - Mô hình vẫn chạy không báo lỗi, nhưng sức mạnh biểu diễn sụp đổ về mô hình tuyến tính đơn giản $\rightarrow$ `Accuracy` trên ảnh Chó/Mèo tụt mạnh (thường chỉ quanh 55–65%).
2. **Sẽ ra sao khi đặt nhầm `nn.ReLU()` ở cuối cùng sau lớp `Linear(..., 2)`?**
   - Mọi `logits` âm đều bị chặt thành `0`, khiến mô hình mất khả năng đẩy điểm lớp sai xuống âm sâu $\rightarrow$ `CrossEntropyLoss` giảm kém và xác suất dự đoán bị méo.
3. **Sẽ ra sao nếu dùng `nn.ReLU(inplace=True)`?**
   - Tiết kiệm thêm RAM/VRAM vì sửa trực tiếp lên Tensor đầu vào, nhưng có thể gây lỗi nếu kiến trúc có rẽ nhánh dùng lại Tensor cũ để tính gradient.
