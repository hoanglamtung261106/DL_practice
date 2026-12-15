# `nn.Dropout` (Tắt ngẫu nhiên Neuron)

## 1. Khái niệm
`nn.Dropout(p=0.5)` là lớp **điều chuẩn (regularization)** giúp chống **học vẹt (overfitting)**. Trong lúc huấn luyện, tại mỗi lần forward, nó tự động **tắt (biến thành `0`) ngẫu nhiên một tỷ lệ `p` các phần tử** đầu vào (ví dụ `p=0.5` là tắt 50% số neuron).

---

## 2. Công thức & Kích thước

- **Lúc `model.train()`:**
  - Tạo mặt nạ ngẫu nhiên $m_i \sim \text{Bernoulli}(1 - p)$ (0 với xác suất $p$, 1 với xác suất $1 - p$).
  - Các phần tử được giữ lại sẽ được **nhân thêm hệ số $\frac{1}{1 - p}$** (*Inverted Dropout*):
    $$y = \frac{x \odot m}{1 - p}$$
    *(Ví dụ `p = 0.5`: một nửa bị thành `0`, nửa còn lại nhân `2` để giữ nguyên tổng kỳ vọng tín hiệu).*
- **Lúc `model.eval()`:** Không tắt neuron nào cả ($y = x$).
- **Kích thước đầu ra:** Giữ nguyên **100%** shape của đầu vào.
- **Số tham số:** **`0`**.

---

## 3. Vai trò trong kiến trúc
- **Chống học vẹt (Overfitting):** Ép các neuron không được ỷ lại vào một vài đặc trưng cố định (kiểu *"cứ thấy nền cỏ xanh là đoán Chó"*), buộc mô hình phải học nhiều đường đặc trưng dự phòng độc lập nhau.

---

## 4. Ưu điểm & Nhược điểm
- **Ưu điểm:**
  - Chống overfitting rất hiệu quả, đặc biệt trước các lớp `Linear` nhiều tham số.
  - Có thể hình dung nó giống như train đồng thời hàng nghìn mô hình con khác nhau rồi lấy trung bình lúc test.
- **Nhược điểm:**
  - Làm **tốc độ hội tụ chậm hơn** một chút (cần thêm vài epoch để train vì mỗi lượt chỉ có một phần mạng hoạt động).
  - Nếu đặt `p` quá cao (ví dụ `0.8`–`0.9`), mô hình bị mất quá nhiều thông tin và học không nổi (**Underfitting**).

---

## 5. Lưu ý thực chiến
- **Vị trí thường đặt:** Đặt sau `ReLU` của các lớp `Linear` (hoặc ngay trước lớp `Linear` cuối cùng). Trong CNN hiện đại, ít dùng `Dropout` trực tiếp sau `Conv2d` (hoặc nếu dùng thì dùng `p` nhỏ như `0.1`–`0.2`, còn trước `Linear` hay dùng `0.3`–`0.5`).
- Bắt buộc phải chuyển sang **`model.eval()`** khi test và dự đoán!

---

## 6. Các câu hỏi "Tại sao?"
1. **Tại sao lúc train lại nhân các giá trị còn lại với $\frac{1}{1 - p}$?**
   - Vì lúc `eval()` tất cả 100% neuron đều bật. Nếu lúc `train()` chỉ bật 50% neuron mà không nhân đôi giá trị lên, thì tổng tín hiệu đi vào lớp sau lúc `eval()` sẽ lớn gấp đôi lúc `train()`, làm sai lệch kết quả. Nhân $\frac{1}{1-p}$ lúc train giúp lúc `eval()` chỉ cần giữ nguyên $y = x$ là khớp.
2. **Tại sao hay đặt `Dropout` ở phần `Linear` mà ít đặt ở phần `Conv2d`?**
   - Vì `Linear` chiếm phần lớn tham số nên rất dễ học vẹt; còn các pixel cạnh nhau trong bản đồ đặc trưng của `Conv2d` có tương quan mạnh nên tắt từng điểm riêng lẻ ở `Conv2d` ít hiệu quả hơn (nếu muốn tắt ở `Conv2d` người ta dùng `nn.Dropout2d` tắt nguyên cả kênh).

---

## 7. Các câu hỏi "Sẽ ra sao khi...?"
1. **Sẽ ra sao nếu quên gọi `model.eval()` khi test/dự đoán trong model có `Dropout`?**
   - `Dropout` vẫn tiếp tục tắt ngẫu nhiên 50% neuron lúc chấm điểm! Kết quả sẽ bị **nhảy lung tung** mỗi lần chạy cùng 1 bức ảnh và `Accuracy` bị tụt thấp hơn năng lực thật của mô hình.
2. **Sẽ ra sao nếu đặt `Dropout(p=0.5)` ở ngay sau lớp `Linear` cuối cùng (ngay trên `logits`)?**
   - **Sai nghiêm trọng!** Một nửa số lớp đầu ra bị xóa thành `0` ngẫu nhiên trước khi tính `CrossEntropyLoss`, khiến mô hình không thể dự đoán đúng nhãn. `Dropout` chỉ đặt **trước** lớp `Linear` cuối cùng, không bao giờ đặt sau nó.
3. **Sẽ ra sao nếu mô hình đang bị Underfitting (train accuracy chỉ 60%, test accuracy 60%) mà bạn lại thêm `Dropout(0.5)`?**
   - Mô hình vốn đã học chưa tới mà còn bị tắt bớt 50% neuron $\rightarrow$ càng học kém hơn nữa! Chỉ dùng `Dropout` khi có dấu hiệu **Overfitting** (train accuracy rất cao 95%+ nhưng test accuracy thấp hơn nhiều).
