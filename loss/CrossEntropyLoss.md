# `nn.CrossEntropyLoss` (Hàm mất mát Entropy chéo)

## 1. Khái niệm
`nn.CrossEntropyLoss()` là hàm mất mát (Loss function) tiêu chuẩn nhất cho **bài toán phân loại nhiều lớp (Multi-class Classification)** (ví dụ: 10 lớp FashionMNIST, hoặc 2 lớp Chó/Mèo khi dùng 2 đầu ra).

Nó đo lường mức độ sai lệch giữa **phân phối xác suất dự đoán** của mô hình (`logits` đi qua Softmax) và **nhãn thật** (`targets`).

> **Điểm cực kỳ quan trọng:** Trong PyTorch, `nn.CrossEntropyLoss()` **đã tích hợp sẵn `LogSoftmax` bên trong**. Vì vậy đầu vào của nó là **`logits` (điểm số thô)** chứ không phải xác suất sau Softmax.

---

## 2. Công thức & Rút gọn

### Công thức tổng quát (giữa 2 phân phối $P$ và $Q$):
$$\text{Loss} = -\sum_{i=0}^{C-1} P(i) \ln Q(i)$$
- $C$: số lớp (`num_classes`).
- $P(i)$: xác suất thật (dạng one-hot: lớp đúng $c$ có $P(c) = 1$, tất cả các lớp sai $i \ne c$ có $P(i) = 0$).
- $Q(i)$: xác suất mô hình dự đoán cho lớp $i$ sau khi qua Softmax:
  $$Q(i) = \text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=0}^{C-1} e^{z_j}}$$

### Công thức rút gọn (cho phân loại đơn nhãn):
Vì mọi lớp sai đều có $P(i) = 0$, toàn bộ tổng biến mất và chỉ còn đúng **1 số hạng tại lớp đúng $c$**:
$$\ell = -\ln Q(c) = -\ln\left(\frac{e^{z_c}}{\sum_{j=0}^{C-1} e^{z_j}}\right) = -z_c + \ln\left(\sum_{j=0}^{C-1} e^{z_j}\right)$$

Với một batch gồm $N$ ảnh, mặc định (`reduction='mean'`) lấy trung bình cộng:
$$\text{Loss}_{\text{batch}} = \frac{1}{N} \sum_{n=1}^{N} \ell_n$$

---

## 3. Ví dụ tính tay trực quan

Giả sử có 1 batch gồm **2 ảnh**, **3 lớp** (`0, 1, 2`):
- `logits = [[1.0, 2.0, 3.0], [2.0, 0.0, 1.0]]`
- `targets = [2, 0]` (Ảnh 0 thật là lớp `2`, Ảnh 1 thật là lớp `0`).

**Bước 1 — Tính Softmax theo từng hàng (`dim=1`):**
- Ảnh 0: $[e^1, e^2, e^3] / (e^1+e^2+e^3) \approx [0.0900, 0.2447, \mathbf{0.6652}]$
- Ảnh 1: $[e^2, e^0, e^1] / (e^2+e^0+e^1) \approx [\mathbf{0.6652}, 0.0900, 0.2447]$

**Bước 2 — Nhặt xác suất tại đúng nhãn thật `targets`:**
- Ảnh 0 (lớp `2`): $Q(2) = 0.6652 \implies -\ln(0.6652) \approx 0.4076$
- Ảnh 1 (lớp `0`): $Q(0) = 0.6652 \implies -\ln(0.6652) \approx 0.4076$

**Bước 3 — Lấy trung bình:**
$$\text{Loss} = \frac{0.4076 + 0.4076}{2} = \mathbf{0.4076}$$

*(Xem code tự triển khai đối chiếu 100% tại [CrossEntropyLoss.py](file:///d:/hoc_viec/my_practice/loss/CrossEntropyLoss.py)).*

---

## 4. Vai trò trong kiến trúc & Quy trình Train
- Là **người chấm điểm** ở cuối bước forward: biến bảng điểm thô `[N, C]` và nhãn thật `[N]` thành **1 con số thực duy nhất (scalar)**.
- Con số scalar này là điểm xuất phát để gọi **`loss.backward()`**, tạo ra gradient truyền ngược về toàn bộ các lớp `Linear`, `Conv2d` phía trước.

---

## 5. Ưu điểm & Nhược điểm
- **Ưu điểm:**
  - **Phạt rất nặng khi đoán tự tin mà sai:** Nếu xác suất cho lớp đúng $Q(c) \to 0$, $-\ln Q(c) \to +\infty$, giúp gradient rất mạnh để mô hình sửa sai nhanh (khắc phục nhược điểm học chậm của MSE trên bài toán phân loại).
  - Hàm mục tiêu trơn, dễ tối ưu bằng SGD/Adam.
  - Bản `nn.CrossEntropyLoss()` của PyTorch dùng mẹo *Log-Sum-Exp* giúp **ổn định số học**, tránh tràn số khi tính $e^z$.
- **Nhược điểm:**
  - Nếu dữ liệu bị **lệch lớp nặng** (ví dụ 99% Chó, 1% Mèo), loss bị chi phối bởi lớp đa số (cần truyền thêm `weight=...` cho từng lớp hoặc dùng Focal Loss).
  - Nhạy cảm nếu tập dữ liệu có nhãn gán sai (noisy labels), vì những ca sai bị phạt rất nặng.

---

## 6. Lưu ý thực chiến
- **Kiểu dữ liệu của đầu vào:**
  - `logits`: `float32`, shape **`[N, C]`**.
  - `targets`: `int64` (`torch.long`), shape **`[N]`** (chỉ số lớp `0, 1, ..., C-1` — không cần chuyển sang one-hot).
- **Không** gọi `loss.backward()` trên `logits`/`pred` vì `pred` không phải scalar.
- Với bài toán **2 lớp** chỉ có **1 đầu ra** (`out_features=1`), dùng `nn.BCEWithLogitsLoss()` thay cho `nn.CrossEntropyLoss()`.

---

## 7. Các câu hỏi "Tại sao?"
1. **Tại sao `nn.CrossEntropyLoss()` lại tích hợp sẵn `LogSoftmax` thay vì bắt người dùng tự thêm `nn.Softmax()` vào `model`?**
   - Thứ nhất để **ổn định số học**: tính $\ln(\text{Softmax}(z))$ trực tiếp bằng công thức gộp $-z_c + \ln(\sum e^{z_j})$ (trừ đi $\max(z)$) tránh được lỗi tràn số `inf` hoặc `log(0) = -inf / nan`.
   - Thứ hai giúp `forward()` của mô hình gọn hơn và khi inference nếu chỉ cần nhãn thì dùng thẳng `logits.argmax(1)` nhanh hơn.
2. **Tại sao bài toán phân loại không dùng `MSELoss` (sai số bình phương) mà phải dùng `CrossEntropyLoss`?**
   - Vì đường cong của MSE khi đi qua Sigmoid/Softmax bị phẳng ở hai đầu (gradient gần bằng `0` dù đang đoán sai bét), làm mô hình học cực chậm. CrossEntropy có đạo hàm trực tiếp tỉ lệ với độ sai lệch $(Q - P)$ nên sửa sai rất nhanh.

---

## 8. Các câu hỏi "Sẽ ra sao khi...?"
1. **Sẽ ra sao nếu bạn lỡ gắn `nn.Softmax(dim=1)` ở cuối `model.forward()` rồi lại dùng `nn.CrossEntropyLoss()`?**
   - Code vẫn chạy không báo lỗi đỏ, nhưng PyTorch sẽ **tính Softmax 2 lần liên tiếp**, làm các xác suất bị co cụm gần nhau (không chạm được `1.0` hay `0.0`), gradient bị bóp méo và độ chính xác giảm đáng kể.
2. **Sẽ ra sao nếu `targets` có giá trị nằm ngoài `[0, C - 1]` (ví dụ `num_classes=2` nhưng nhãn là `2`)?**
   - Báo lỗi ngay: `IndexError: Target 2 is out of bounds.`
3. **Sẽ ra sao nếu truyền `targets` có kiểu `float` (`torch.float32`) vào `nn.CrossEntropyLoss()`?**
   - Nếu `targets` vẫn là 1D `[N]` nhưng kiểu `float32`: báo lỗi `RuntimeError: expected scalar type Long but found Float`.
4. **Sẽ ra sao nếu mọi ảnh trong batch đều đoán đúng 100% ($Q(c) \to 1$)?**
   - $\text{Loss} = -\ln(1) = \mathbf{0}$, gradient bằng `0`, mô hình không cần sửa trọng số thêm nữa.
