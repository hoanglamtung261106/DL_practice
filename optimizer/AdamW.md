# `torch.optim.AdamW` (Adam with Decoupled Weight Decay)

## 1. Khái niệm
`torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)` là phiên bản cải tiến chuẩn mực của `Adam`. Điểm khác biệt duy nhất nhưng cực kỳ quan trọng là nó **tách rời phần phạt trọng số (`weight_decay`) ra khỏi bước tính gradient thích ứng của Adam** (*Decoupled Weight Decay*).

---

## 2. Công thức

Tại bước $t$, `AdamW` thực hiện 2 việc song song trên trọng số $p$:

1. **Thu nhỏ trọng số trực tiếp (Decoupled Weight Decay):**
   $$p \leftarrow p - \text{lr} \cdot \lambda \cdot p \qquad (\lambda = \text{weight\_decay})$$
2. **Cập nhật theo bước Adam chuẩn:**
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
   $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
   $$p \leftarrow p - \text{lr} \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

*(Xem code tự triển khai đối chiếu 100% tại [MyAdamW.py](file:///d:/hoc_viec/my_practice/optimizer/MyAdamW.py)).*

---

## 3. Vai trò & So sánh trực tiếp với `Adam`

| Tiêu chí | `Adam` (kèm `weight_decay`) | `AdamW` |
| :--- | :--- | :--- |
| **Cách áp dụng `weight_decay`** | Cộng $\lambda \cdot p$ **vào trong `g`** trước khi tính $m, v$ | Trừ trực tiếp $\text{lr} \cdot \lambda \cdot p$ **ngoài** bước Adam |
| **Ảnh hưởng của $\sqrt{\hat{v}_t}$** | Lực phạt bị chia cho $\sqrt{\hat{v}_t}$ $\rightarrow$ **bị yếu đi** ở các trọng số có gradient lớn | Lực phạt đồng đều theo đúng tỷ lệ `lr * weight_decay` cho mọi trọng số |
| **Khả năng chống Overfitting** | Kém hiệu quả hơn | **Tốt hơn**, chuẩn hóa trọng số đúng bản chất |
| **Mức độ phổ biến hiện nay** | Dùng cho bài tập cơ bản | **Tiêu chuẩn vàng** cho Transformer, LLM, ViT, Fine-tuning CV |

---

## 4. Ưu điểm & Nhược điểm
- **Ưu điểm:**
  - Kế thừa toàn bộ tốc độ hội tụ nhanh của `Adam`.
  - Chống **Overfitting (học vẹt)** tốt hơn `Adam` vì giữ cho các trọng số $W$ nhỏ gọn, đều đặn mà không bị méo bởi lịch sử gradient.
  - Là mặc định trong hầu hết thư viện hiện đại (HuggingFace Transformers, timm, PyTorch Vision).
- **Nhược điểm:**
  - Vẫn tốn gấp 3 lần bộ nhớ VRAM cho `p, m, v` giống `Adam`.

---

## 5. Lưu ý thực chiến
- Giá trị mặc định của PyTorch là `weight_decay=1e-2` (`0.01`). Nếu mô hình có dấu hiệu **Underfitting** (chưa học hết dữ liệu), có thể giảm `weight_decay` xuống `1e-4` hoặc `0`.
- Trong các mô hình lớn chuyên nghiệp, người ta thường đặt `weight_decay=0` riêng cho `bias` và `BatchNorm`/`LayerNorm` (chỉ phạt ma trận trọng số $W$ của `Conv2d` và `Linear`).

---

## 6. Các câu hỏi "Tại sao?"
1. **Tại sao `weight_decay` (kéo trọng số $p$ nhỏ lại) lại giúp chống Overfitting?**
   - Trọng số càng lớn thì mô hình càng nhạy cảm quá mức với các chi tiết nhiễu nhỏ trên tập train (học vẹt). Ép trọng số nhỏ và mượt giúp mô hình tập trung vào quy luật tổng quát, dự đoán tốt hơn trên tập test.
2. **Tại sao cộng $\lambda p$ vào gradient trong `Adam` cũ lại bị coi là "sai"?**
   - Vì `Adam` chia cả cụm tử số cho $\sqrt{\hat{v}_t}$. Nếu nhét $\lambda p$ vào trong gradient, những trọng số nào có $\sqrt{\hat{v}_t}$ lớn thì lực phạt $\lambda p$ bị chia nhỏ đi mất, dẫn đến các trọng số lớn không được thu nhỏ đúng mức. Tách ra ngoài như `AdamW` giải quyết triệt để lỗi này.

---

## 7. Các câu hỏi "Sẽ ra sao khi...?"
1. **Sẽ ra sao nếu đặt `weight_decay = 0` trong `AdamW`?**
   - Khi `weight_decay = 0`, dòng `p -= lr * 0 * p` bằng `0` $\implies$ `AdamW` biến thành **`Adam` giống hệt 100%**.
2. **Sẽ ra sao nếu đặt `weight_decay` quá lớn (ví dụ `weight_decay = 1.0`)?**
   - Trọng số bị ép thu nhỏ về `0` quá mạnh đến mức không học được gì từ dữ liệu $\rightarrow$ mô hình bị **Underfitting** (cả train và test accuracy đều thấp).
