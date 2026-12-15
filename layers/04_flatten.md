# `nn.Flatten` (Làm phẳng Tensor)

## 1. Khái niệm
`nn.Flatten(start_dim=1, end_dim=-1)` là lớp chuyển đổi hình dạng (reshape) Tensor từ nhiều chiều (ví dụ 4D `[N, C, H, W]`) thành dạng bảng 2D `[N, D]` bằng cách gộp các chiều từ `start_dim` đến `end_dim` thành một vector duy nhất cho mỗi mẫu.

---

## 2. Công thức & Kích thước

- **Quy tắc biến đổi mặc định (`start_dim=1, end_dim=-1`):**
  - Giữ nguyên chiều `0` (`N = batch_size`).
  - Nhân gộp toàn bộ các chiều còn lại: $D = C \times H \times W$.
- **Ví dụ:**
  - `[128, 32, 56, 56]` $\rightarrow$ `[128, 100352]`
  - `[3, 28, 28]` $\rightarrow$ `[3, 784]`
- **Số tham số:** **`0`** (chỉ thay đổi cách nhìn/shape của Tensor, không thay đổi giá trị bên trong).

---

## 3. Vai trò trong kiến trúc
- Là **cây cầu nối bắt buộc** giữa phần trích xuất đặc trưng không gian (`Conv2d`, `MaxPool2d` xuất ra Tensor 4D) và phần phân loại cuối cùng (`nn.Linear` chỉ nhận Tensor 2D `[N, features]`).

---

## 4. Ưu điểm & Nhược điểm
- **Ưu điểm:**
  - Siêu gọn, không tốn thêm phép tính toán hay bộ nhớ cho tham số.
  - Tự động giữ nguyên chiều batch `N` nhờ `start_dim=1`, giúp code không phụ thuộc `batch_size`.
- **Nhược điểm:**
  - **Phá hủy thông tin vị trí không gian 2D** (các pixel nằm trên/dưới nhau bị kéo thành một hàng ngang).
  - Nếu bản đồ đặc trưng trước `Flatten` còn quá lớn (`H × W` to), nó tạo ra một vector cực dài làm lớp `Linear` phía sau bị "béo phì" tham số.

---

## 5. Lưu ý thực chiến
- Luôn đảm bảo đầu vào có chiều batch ở vị trí `0` (shape 4D `[N, C, H, W]` hoặc 3D `[N, H, W]`).
- Khi dự đoán **1 ảnh lẻ** (`shape [3, 224, 224]`), bắt buộc phải gọi `x.unsqueeze(0)` thành `[1, 3, 224, 224]` trước khi đưa vào model có `Flatten()`.

---

## 6. Các câu hỏi "Tại sao?"
1. **Tại sao `Flatten()` không gộp luôn chiều `0` (`batch_size`) thành 1 vector 1D duy nhất?**
   - Vì mặc định `start_dim=1`. Chiều `0` đại diện cho từng bức ảnh độc lập trong batch — nếu gộp cả chiều `0` thì 128 bức ảnh khác nhau bị trộn lẫn thành 1 cục, không thể dự đoán riêng cho từng ảnh được nữa.
2. **Tại sao không dùng `Flatten()` ngay từ đầu cho ảnh lớn `224×224`?**
   - Vì làm mất cấu trúc hình ảnh 2D ngay từ bước đầu và tạo ra `150.528` đầu vào cho `Linear`, khiến mô hình cực nặng và dễ học vẹt.

---

## 7. Các câu hỏi "Sẽ ra sao khi...?"
1. **Sẽ ra sao khi đưa 1 ảnh lẻ `[3, 224, 224]` (quên `unsqueeze(0)`) vào mô hình CNN có `Flatten()`?**
   - Sau 2 lần `Conv2d + MaxPool2d`, Tensor có shape `[32, 56, 56]`. Khi qua `Flatten()` (gộp từ `dim=1`), nó biến thành **`[32, 3136]`** (hiểu nhầm `32` là batch size!) thay vì `[1, 100352]` $\rightarrow$ báo lỗi `RuntimeError` ở lớp `Linear` ngay sau đó.
2. **Sẽ ra sao nếu đặt `Flatten()` trước `Conv2d`?**
   - `Conv2d` báo lỗi `RuntimeError` ngay lập tức vì không còn đủ 3D/4D để trượt bộ lọc 2 chiều.
3. **Sẽ ra sao nếu đổi kích thước ảnh Resize từ `224×224` sang `128×128` mà quên sửa `Linear` sau `Flatten()`?**
   - `Flatten()` sẽ xuất ra `32 × 32 × 32 = 32.768`, không khớp với `100.352` của `Linear(100352, 2)` $\rightarrow$ báo lỗi `RuntimeError: mat1 and mat2 shapes cannot be multiplied`.
