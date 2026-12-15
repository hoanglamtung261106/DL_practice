# `nn.BatchNorm2d` (Chuẩn hóa theo Batch 2D)

## 1. Khái niệm
`nn.BatchNorm2d(num_features)` là lớp **chuẩn hóa phân phối dữ liệu** đầu ra của `Conv2d` trong suốt quá trình huấn luyện. Nó kéo giá trị của từng kênh (feature map) về phân phối có **trung bình $\approx 0$** và **độ lệch chuẩn $\approx 1$**, sau đó tinh chỉnh lại bằng 2 tham số học được ($\gamma$ và $\beta$).

---

## 2. Công thức & Kích thước

- **Công thức:**
  $$\hat{x} = \frac{x - \mu_{\text{batch}}}{\sqrt{\sigma^2_{\text{batch}} + \epsilon}}, \qquad y = \gamma \hat{x} + \beta$$
  - $\mu_{\text{batch}}, \sigma^2_{\text{batch}}$: trung bình và phương sai tính riêng cho **từng kênh** trên toàn bộ batch.
  - $\gamma$ (scale) và $\beta$ (shift): 2 vector tham số mô hình tự học lại để khôi phục độ lớn phù hợp nếu cần.
- **Số tham số học được:** $2 \times \text{num\_features}$ (rất nhỏ! Ví dụ `BatchNorm2d(32)` chỉ có $2 \times 32 = 64$ tham số).
- **Kích thước đầu ra:** Giữ nguyên **100%** shape `[N, C, H, W]` của đầu vào (`num_features` bắt buộc phải bằng `C`).

---

## 3. Vai trò trong kiến trúc
- Giữ cho giá trị đi qua các tầng sâu của mạng **không bị phình quá to hoặc teo quá nhỏ** (*Internal Covariate Shift*).
- Giúp các tầng phía sau luôn nhận được dữ liệu có thang đo ổn định để học nhanh và đều hơn.

---

## 4. Ưu điểm & Nhược điểm
- **Ưu điểm:**
  - Tăng tốc độ hội tụ rõ rệt (ít epoch hơn mà `Accuracy` cao hơn).
  - Cho phép dùng `learning rate` lớn hơn mà không bị nổ gradient.
  - Có tác dụng chống học vẹt (regularization) nhẹ.
- **Nhược điểm:**
  - **Phụ thuộc vào `batch_size`:** Nếu `batch_size` quá nhỏ (ví dụ `1` hoặc `2`), trung bình và phương sai của batch bị nhiễu, làm mô hình học kém.
  - Có hành vi khác nhau giữa lúc train (`model.train()`) và lúc test (`model.eval()`).

---

## 5. Lưu ý thực chiến
- **Vị trí chuẩn:** Đặt giữa `Conv2d` và `ReLU`:
  ```python
  nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
  nn.BatchNorm2d(32),
  nn.ReLU(),
  ```
- Khi có `BatchNorm2d` ngay sau `Conv2d`, nên tắt `bias=False` ở `Conv2d` vì phép trừ $\mu_{\text{batch}}$ của BatchNorm sẽ triệt tiêu bias đó (và bản thân BatchNorm đã có $\beta$ thay thế rồi).
- Bắt buộc phải gọi **`model.eval()`** khi test hoặc dự đoán 1 ảnh lẻ!

---

## 6. Các câu hỏi "Tại sao?"
1. **Tại sao `BatchNorm2d` cần cả $\gamma$ và $\beta$ sau khi đã chuẩn hóa về trung bình 0, phương sai 1?**
   - Vì đôi khi phân phối chuẩn $(0, 1)$ không phải là tối ưu nhất cho lớp `ReLU` phía sau (ví dụ nó làm mất đúng 50% tín hiệu âm). Nhờ có $\gamma, \beta$ tự học, mô hình có thể tự dịch hoặc co giãn lại phân phối nếu thấy cần thiết.
2. **Tại sao `BatchNorm2d` hoạt động khác nhau ở `model.train()` và `model.eval()`?**
   - Lúc `train()`: tính $\mu, \sigma^2$ từ **batch hiện tại** và âm thầm cập nhật giá trị trung bình tích lũy (`running_mean`, `running_var`).
   - Lúc `eval()`: **không** tính từ batch nữa mà dùng `running_mean`, `running_var` đã tích lũy lúc train — nhờ vậy mới dự đoán được cho **1 ảnh lẻ** (`batch_size = 1`).

---

## 7. Các câu hỏi "Sẽ ra sao khi...?"
1. **Sẽ ra sao nếu quên gọi `model.eval()` khi dự đoán 1 ảnh lẻ trong model có `BatchNorm2d`?**
   - **Nếu model đang ở `train()` với `batch_size = 1`:** PyTorch báo lỗi `ValueError: Expected more than 1 value per channel when training` (vì không tính được phương sai cho 1 mẫu!).
   - **Nếu test theo batch:** Kết quả dự đoán bị phụ thuộc vào các ảnh khác nằm chung batch với nó, gây thiếu ổn định và sai lệch độ chính xác.
2. **Sẽ ra sao nếu truyền sai `num_features` (ví dụ `Conv2d(16, 32, 3)` nhưng lại viết `BatchNorm2d(16)`)?**
   - Báo lỗi `RuntimeError: running_mean should contain 16 elements not 32`.
