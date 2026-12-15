# `nn.MaxPool2d` (Gộp cực đại 2D)

## 1. Khái niệm
`nn.MaxPool2d(kernel_size, stride=None, padding=0)` là lớp **giảm mẫu (downsampling)** không gian. Nó chia bản đồ đặc trưng 2D thành các ô vuông nhỏ (thường `2 × 2`) và chỉ **nhặt đúng 1 giá trị lớn nhất** trong mỗi ô giữ lại.

---

## 2. Công thức & Kích thước

- **Cơ chế:** Với mỗi ô $k \times k$, đầu ra là $\max_{(m,n) \in \text{ô}} X[c, m, n]$.
- **Kích thước đầu ra:** (Mặc định `stride = kernel_size`, ví dụ `MaxPool2d(2)` thì `stride = 2`)
  $$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} - k}{s} \right\rfloor + 1$$
  Với `MaxPool2d(2)` trên ảnh kích thước chẵn: **`H_out = H_in // 2`**, **`W_out = W_in // 2`** (tổng số điểm ảnh giảm **4 lần**).
- **Số tham số:** **`0`** (chỉ so sánh lấy max, không có trọng số học).

---

## 3. Vai trò trong kiến trúc
- Thu gọn kích thước bản đồ đặc trưng sau mỗi khối `Conv2d -> ReLU`.
- Tăng **vùng nhìn (Receptive Field)** cho các lớp `Conv2d` phía sau để nhìn bao quát toàn bộ con vật thay vì chỉ nhìn từng điểm nhỏ.
- Lọc giữ lại những tín hiệu đặc trưng mạnh nhất và giảm bớt độ nhạy khi vật thể dịch chuyển nhẹ vài pixel.

---

## 4. Ưu điểm & Nhược điểm
- **Ưu điểm:**
  - Không tốn thêm tham số nào (`0` params).
  - Giảm mạnh chi phí tính toán và lượng tham số của lớp `Linear` ở cuối.
  - Giúp chống học vẹt nhẹ nhờ giảm chi tiết thừa.
- **Nhược điểm:**
  - **Mất mát thông tin:** Bỏ đi 3/4 số điểm ảnh ở mỗi lần gộp (không giữ được vị trí chính xác đến từng pixel). Vì vậy trong các bài toán cần độ chính xác từng pixel (Segmentation) hay định vị chính xác (Detection), người ta hạn chế lạm dụng `MaxPool2d` quá nhiều.

---

## 5. Lưu ý thực chiến
- Không đặt `MaxPool2d` quá nhiều lần liên tiếp đến mức `H, W` bị chia xuống nhỏ hơn `1` (sẽ gây lỗi!). Ví dụ ảnh `224×224` chia đôi 5 lần thành `7×7`, chia 7 lần là `1×1`.
- Nếu muốn thay thế `MaxPool2d` bằng phép gộp trung bình thì có `nn.AvgPool2d`, hoặc gộp về kích thước cố định bằng `nn.AdaptiveAvgPool2d((1, 1))`.

---

## 6. Các câu hỏi "Tại sao?"
1. **Tại sao chọn `MaxPool2d` (lấy lớn nhất) thay vì `AvgPool2d` (lấy trung bình) ở các tầng giữa?**
   - Trong ảnh, một nét đặc trưng (ví dụ góc tai nhọn) có giá trị kích hoạt rất cao tại 1 điểm và gần `0` ở 3 điểm xung quanh. Lấy **Max** giữ nguyên được cường độ của nét đó, còn lấy trung bình sẽ làm tín hiệu bị pha loãng đi 4 lần.
2. **Tại sao `MaxPool2d` giúp `Linear` cuối nhẹ hơn?**
   - Vì mỗi lần qua `MaxPool2d(2)`, diện tích `H × W` giảm 4 lần. Qua 2 lần `MaxPool2d(2)`, ảnh `224×224` giảm còn `56×56` (giảm **16 lần** số đầu vào cho `Linear`).

---

## 7. Các câu hỏi "Sẽ ra sao khi...?"
1. **Sẽ ra sao nếu bỏ toàn bộ `MaxPool2d` trong mô hình Chó/Mèo?**
   - Kích thước ảnh giữ nguyên `224×224` đến tận `Flatten()`. Lớp `Linear` cuối sẽ phình từ `100.352` lên **`1.605.632`** đầu vào (gấp 16 lần) $\rightarrow$ ngốn RAM/VRAM, train cực chậm và dễ overfitting.
2. **Sẽ ra sao nếu đặt `MaxPool2d(2)` ngay trước `Conv2d` đầu tiên?**
   - Ảnh gốc bị thu nhỏ và mất 75% thông tin pixel ngay trước khi `Conv2d` kịp quét tìm nét mảnh (râu, viền mắt) $\rightarrow$ độ chính xác giảm rõ rệt.
3. **Sẽ ra sao nếu hoán đổi `Conv2d -> ReLU -> MaxPool2d` thành `Conv2d -> MaxPool2d -> ReLU`?**
   - Kết quả toán học hoàn toàn **giống nhau** vì hàm `ReLU` đồng biến (giữ nguyên thứ tự lớn bé: $\max(\text{ReLU}(a), \text{ReLU}(b)) = \text{ReLU}(\max(a, b))$), nhưng viết `ReLU` trước `MaxPool2d` là chuẩn quy ước.
