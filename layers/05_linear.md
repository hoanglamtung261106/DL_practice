# `nn.Linear` (Lớp Kết nối Đầy đủ / Fully Connected)

## 1. Khái niệm
`nn.Linear(in_features, out_features, bias=True)` là lớp **biến đổi tuyến tính** (còn gọi là *Fully Connected* hoặc *Dense layer*), trong đó **mọi nút đầu vào đều kết nối với mọi nút đầu ra** thông qua ma trận trọng số $W$ và vector độ lệch $b$.

---

## 2. Công thức & Kích thước

- **Công thức:**
  $$y = x W^T + b$$
  - $x$: Tensor đầu vào có shape `[N, in_features]` (hoặc `[..., in_features]`)
  - $W$: ma trận trọng số có shape **`(out_features, in_features)`**
  - $b$: vector bias có shape **`(out_features,)`**
  - $y$: Tensor đầu ra có shape **`[N, out_features]`**
- **Số tham số học được:**
  $$\text{Params} = (\text{in\_features} \times \text{out\_features}) + \text{out\_features}$$
  *(Ví dụ: `Linear(100352, 2)` có $100.352 \times 2 + 2 = 200.706$ tham số).*

---

## 3. Vai trò trong kiến trúc
- **Nếu ở giữa mạng (MLP):** Kết hợp tất cả các đặc trưng để học các biểu diễn trừu tượng.
- **Nếu ở cuối mạng (Classifier Head):** Tổng hợp toàn bộ đặc trưng đã trích xuất từ CNN để bỏ phiếu tính ra điểm số thô (**`logits`**) cho từng lớp mục tiêu (ví dụ `out_features = 2` cho `Cat` và `Dog`).

---

## 4. Ưu điểm & Nhược điểm
- **Ưu điểm:**
  - Tổng hợp thông tin **toàn cục (global)**: mọi vị trí đặc trưng đều được cân nhắc cùng lúc để ra quyết định cuối cùng.
  - Là lớp chuẩn duy nhất để xuất ra đúng `num_classes` đầu ra cho bài toán phân loại.
- **Nhược điểm:**
  - **Cực kỳ tốn tham số:** Vì nối chéo tất cả với tất cả ($in \times out$). Trong mô hình Chó/Mèo 2 tầng của bạn, riêng lớp `Linear` cuối chiếm tới **97,5%** tổng số tham số.
  - Dễ gây **Overfitting (học vẹt)** nếu `in_features` quá lớn mà tập dữ liệu ít.
  - Bắt buộc đầu vào phải có kích thước `in_features` cố định.

---

## 5. Lưu ý thực chiến
- `out_features` của lớp `Linear` cuối cùng phải bằng đúng **số lớp (`num_classes`)** khi dùng `nn.CrossEntropyLoss()` (hoặc bằng `1` nếu dùng `nn.BCEWithLogitsLoss()` cho phân loại nhị phân).
- Để giảm độ nặng của `Linear` sau `Conv2d`, hãy dùng nhiều tầng `MaxPool2d` hơn hoặc dùng `nn.AdaptiveAvgPool2d((1, 1))` trước khi đưa vào `Flatten() -> Linear()`.

---

## 6. Các câu hỏi "Tại sao?"
1. **Tại sao lớp `Linear` cuối thường chiếm đa số tham số nhưng vẫn phải giữ?**
   - Vì `Conv2d` chỉ trượt cục bộ nên đầu ra vẫn tách rời theo không gian `56×56`. Cần `Linear` để nối toàn bộ đặc trưng ở mọi vị trí lại nhằm kết luận bức ảnh thuộc lớp nào (`Cat` hay `Dog`).
2. **Tại sao `nn.Linear` có tham số `bias=True` mặc định?**
   - Bias $+b_i$ đóng vai trò ngưỡng dịch chuyển riêng cho từng lớp đầu ra (giống hệ số $b$ trong $y = ax + b$), giúp ranh giới phân loại không bị ép đi qua gốc tọa độ $(0, 0)$.

---

## 7. Các câu hỏi "Sẽ ra sao khi...?"
1. **Sẽ ra sao khi `in_features` khai báo trong `nn.Linear` không khớp với chiều cuối của Tensor đi vào?**
   - Báo lỗi ngay: `RuntimeError: mat1 and mat2 shapes cannot be multiplied (128x32768 and 100352x2)`.
2. **Sẽ ra sao nếu đặt `out_features = 1` ở lớp cuối nhưng vẫn giữ `nn.CrossEntropyLoss()` cho bài toán 2 lớp?**
   - Báo lỗi `IndexError: Target 1 is out of bounds.` vì `CrossEntropyLoss` cần `out_features >= num_classes` (tức là `2` cho nhãn `0` và `1`). Nếu muốn `out_features = 1` thì phải đổi sang `nn.BCEWithLogitsLoss()`.
3. **Sẽ ra sao nếu đặt `bias=False` trong `nn.Linear`?**
   - Mô hình vẫn chạy và học được, giảm đi `out_features` tham số, nhưng kém linh hoạt hơn một chút nếu không có lớp chuẩn hóa đi kèm.
