# `torch.optim.SGD` (Stochastic Gradient Descent)

## 1. Khái niệm
`torch.optim.SGD(params, lr=..., momentum=0.0)` là bộ tối ưu kinh điển và đơn giản nhất trong Deep Learning. Nó cập nhật từng trọng số $p$ bằng cách **bước ngược chiều đạo hàm (gradient)** một đoạn có độ lớn tỉ lệ với `learning rate` (`lr`), giúp giảm `loss` sau mỗi batch.

Khi bật thêm **`momentum`** (thường `0.9`), SGD tích lũy thêm "quán tính" từ các bước trước để vượt qua các vùng dốc gồ ghề nhanh và mượt hơn.

---

## 2. Công thức

### Trường hợp cơ bản (`momentum = 0`):
$$p_{t} = p_{t-1} - \text{lr} \cdot g_t$$

### Trường hợp có quán tính (`momentum` $\mu \in [0, 1)$, ví dụ `0.9`):
$$v_t = \mu \cdot v_{t-1} + g_t$$
$$p_t = p_{t-1} - \text{lr} \cdot v_t$$

- $g_t = \frac{\partial \text{loss}}{\partial p}$: gradient tại bước $t$ (`p.grad`).
- $v_t$: vector vận tốc tích lũy (lưu lại `momentum` phần trăm vận tốc cũ cộng thêm gradient mới).

*(Xem code tự triển khai đối chiếu 100% tại [MySGD.py](file:///d:/hoc_viec/my_practice/optimizer/MySGD.py)).*

---

## 3. Ví dụ tính tay trực quan
Giả sử $w = 2.0$, hàm loss $L = w^2 \implies g = 2w = 4.0$, `lr = 0.1`:
- **Không momentum (`momentum = 0`):**
  - Bước 1: $w_1 = 2.0 - 0.1 \times 4.0 = 1.6$
- **Có momentum (`momentum = 0.9`, ban đầu $v_0 = 0$):**
  - Bước 1: $v_1 = 0.9 \times 0 + 4.0 = 4.0 \implies w_1 = 2.0 - 0.1 \times 4.0 = 1.6$
  - Bước 2: $g_2 = 2 \times 1.6 = 3.2 \implies v_2 = 0.9 \times 4.0 + 3.2 = 6.8 \implies w_2 = 1.6 - 0.1 \times 6.8 = \mathbf{0.92}$ *(trượt nhanh về `0` hơn hẳn nhờ quán tính!)*.

---

## 4. Vai trò trong quy trình Train
- Nhận danh sách tham số `model.parameters()` (bọc thành `list` để duyệt nhiều lần).
- Thực hiện `optimizer.step()` để sửa trọng số và `optimizer.zero_grad()` để xóa `.grad` cũ về `0` sau mỗi batch.

---

## 5. Ưu điểm & Nhược điểm
- **Ưu điểm:**
  - **Siêu nhẹ bộ nhớ:** Không momentum tốn `0` bộ nhớ phụ; có momentum chỉ tốn thêm đúng `1` bản sao kích thước tham số (`v`).
  - Khi train đủ lâu với lịch giảm `lr` hợp lý, `SGD + Momentum` thường cho độ tổng quát hóa (**Test Accuracy**) rất tốt trên các mạng CNN lớn (như ResNet trên ImageNet).
- **Nhược điểm:**
  - Dùng **chung một `lr`** cho mọi trọng số $\rightarrow$ hội tụ chậm ở giai đoạn đầu nếu không tinh chỉnh `lr` khéo.
  - Khó chọn `lr` chuẩn cho các bài toán thưa dữ liệu hoặc Transformer/NLP.

---

## 6. Lưu ý thực chiến
- Trong PyTorch, khi cập nhật `p -= ...` trong `step()` **bắt buộc phải bọc trong `with torch.no_grad():`** (vì `p` có `requires_grad=True`, nếu sửa trực tiếp ngoài `no_grad()` sẽ làm hỏng đồ thị tính toán của Autograd).
- Khi dùng `SGD`, thường đi kèm `momentum=0.9` và `lr` lớn hơn Adam (ví dụ `1e-2` đến `1e-1` thay vì `1e-3`).

---

## 7. Các câu hỏi "Tại sao?"
1. **Tại sao lại gọi là *Stochastic* (Ngẫu nhiên) Gradient Descent?**
   - Vì thay vì tính gradient trên **toàn bộ** 20.000 ảnh rồi mới bước 1 bước (*Batch GD* — cực chậm), ta bốc từng **batch ngẫu nhiên** (nhờ `shuffle=True`) để tính gradient và cập nhật ngay lập tức.
2. **Tại sao `Momentum` giúp SGD vượt qua điểm yên ngựa và hố cạn?**
   - Vì hòn bi lăn xuống dốc có quán tính `v` tích lũy từ trước; khi gặp vùng phẳng (gradient nhỏ) hoặc hố nhỏ, đà cũ giúp nó lăn tiếp thay vì dừng lại.

---

## 8. Các câu hỏi "Sẽ ra sao khi...?"
1. **Sẽ ra sao nếu quên `with torch.no_grad():` trong `step()` tự viết?**
   - PyTorch báo lỗi ngay: `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation.`
2. **Sẽ ra sao nếu quên `optimizer.zero_grad()`?**
   - Gradient ở batch sau cộng dồn vào batch trước, làm bước nhảy `p -= lr * p.grad` bị phình to bất thường và lệch hướng.
3. **Sẽ ra sao nếu đặt `lr` quá lớn (ví dụ `lr = 10.0`)?**
   - Hòn bi nhảy vọt qua bên kia thung lũng cao hơn, `loss` tăng vọt ra `inf` hoặc `NaN` (*Exploding Loss*).
