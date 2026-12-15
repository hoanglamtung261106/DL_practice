# `torch.optim.Adam` (Adaptive Moment Estimation)

## 1. Khái niệm
`torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)` là bộ tối ưu **tự động điều chỉnh tốc độ học (`lr`) riêng cho từng trọng số**, kết hợp ý tưởng của **Momentum** (trung bình động bậc 1 `m`) và **RMSProp** (trung bình động bậc 2 `v` của bình phương gradient).

---

## 2. Công thức

Tại bước thứ $t$ (bắt đầu từ $t = 1$), với gradient $g_t = \frac{\partial \text{loss}}{\partial p}$:

1. **Cập nhật trung bình động bậc 1 (Quán tính — hướng đi):**
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t \qquad (\beta_1 = 0.9)$$
2. **Cập nhật trung bình động bậc 2 (Độ lớn dao động gần đây):**
   $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \qquad (\beta_2 = 0.999)$$
3. **Hiệu chỉnh độ lệch ban đầu (Bias Correction):**
   $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
4. **Cập nhật trọng số:**
   $$p_t = p_{t-1} - \text{lr} \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} \qquad (\epsilon = 10^{-8})$$

*(Xem code tự triển khai đối chiếu 100% tại [MyAdam.py](file:///d:/hoc_viec/my_practice/optimizer/MyAdam.py)).*

---

## 3. Vai trò & Ý nghĩa từng thành phần
- **$\hat{m}_t$ (Tử số):** Quyết định **hướng đi mượt mà** (nhờ quán tính, giảm rung lắc khi batch bị nhiễu).
- **$\sqrt{\hat{v}_t}$ (Mẫu số):** Đóng vai trò **phanh tự động cho từng trọng số**:
  - Trọng số nào có gradient thay đổi mạnh/lớn gần đây $\implies \hat{v}_t$ to $\implies$ chia cho số to $\implies$ **giảm bước nhảy lại** cho đỡ văng.
  - Trọng số nào ít được cập nhật (gradient nhỏ) $\implies \hat{v}_t$ nhỏ $\implies$ **tăng bước nhảy tương đối lên** để học kịp.
- **$\epsilon$ (`1e-8`):** Cộng thêm số cực nhỏ ở mẫu để **tránh lỗi chia cho `0`** khi $\hat{v}_t = 0$.

---

## 4. Ưu điểm & Nhược điểm
- **Ưu điểm:**
  - **Hội tụ cực nhanh:** Ít epoch hơn nhiều so với SGD để đạt cùng mức `loss` thấp.
  - **Rất dễ chọn `lr`:** Mặc định `lr = 1e-3` (hoặc `3e-4`) chạy tốt trên phần lớn bài toán CNN, RNN, NLP.
- **Nhược điểm:**
  - **Tốn gấp 3 lần bộ nhớ trọng số** trên VRAM: Ngoài bản thân $p$, phải lưu thêm cả $m$ và $v$ cho mọi tham số.
  - Khi dùng `weight_decay` (L2 regularization) trong `Adam` chuẩn, hiệu ứng điều chuẩn bị sai lệch do chia cho $\sqrt{\hat{v}_t}$ (đó là lý do `AdamW` ra đời).

---

## 5. Lưu ý thực chiến
- Là lựa chọn số 1 khi mới thử nghiệm mô hình (như bài Chó/Mèo vừa rồi: chuyển từ `SGD` sang `Adam(lr=1e-3)` giúp model học nhanh hơn hẳn).
- Khi dùng **Fine-tuning** mô hình lớn (như ResNet18, Transformer), nên giảm `lr` xuống `1e-4` hoặc `3e-5` để không làm hỏng trọng số pre-trained.

---

## 6. Các câu hỏi "Tại sao?"
1. **Tại sao phải có bước Bias Correction ($\hat{m}_t = \frac{m_t}{1 - \beta_1^t}$)?**
   - Vì ban đầu $m_0 = 0, v_0 = 0$. Ở bước $t = 1$, $m_1 = 0.9 \times 0 + 0.1 g_1 = 0.1 g_1$ (bị hụt đi mất 10 lần!) và $v_1 = 0.001 g_1^2$ (bị hụt mất 1000 lần!).
   - Chia cho $(1 - 0.9^1) = 0.1$ và $(1 - 0.999^1) = 0.001$ giúp **kéo $\hat{m}_1, \hat{v}_1$ về đúng độ lớn thật**. Khi $t$ lớn dần ($\beta^t \to 0$), mẫu số tiến về `1` nên hiệu chỉnh tự biến mất.
2. **Tại sao trong `Adam` phải dùng `enumerate(self.params)`?**
   - Để lấy chỉ số `i` truy cập đúng cặp đệm `self.m[i]` và `self.v[i]` gắn riêng cho từng Tensor trọng số `p`.

---

## 7. Các câu hỏi "Sẽ ra sao khi...?"
1. **Sẽ ra sao nếu quên bước Bias Correction (dùng thẳng $m_t, v_t$)?**
   - Ở vài chục bước đầu tiên (nhất là $v_t$ với $\beta_2 = 0.999$), $v_t$ gần như bằng `0`, khiến $\frac{m_t}{\sqrt{v_t}}$ có thể vọt lên quá lớn hoặc cập nhật thiếu ổn định ở giai đoạn khởi động.
2. **Sẽ ra sao nếu thiếu `eps` (`+ 1e-8`) ở mẫu số?**
   - Nếu có trọng số mà gradient luôn bằng `0` ($\hat{v}_t = 0$), phép chia cho `0` sẽ sinh ra **`NaN`**, lan ra làm hỏng toàn bộ mô hình.
3. **Sẽ ra sao nếu quên `self.t += 1` ở mỗi lần `step()`?**
   - Nếu `self.t` mãi bằng `0`, mẫu số $(1 - \beta_1^0) = 0 \implies$ chia cho `0` ra `inf`/`NaN` ngay lập tức.
