# Tài liệu Ôn tập Chi tiết: Model Architecture (Kiến trúc Mô hình)

Tài liệu ôn tập đầy đủ về **Model Architecture** trong PyTorch (trọng tâm là MLP và CNN), giúp bạn nắm chắc từ lý thuyết, cách tính `shape`/tham số, đến các câu hỏi mentor hay kiểm tra.

---

## 1. Model Architecture là gì? Phân biệt với Training Pipeline

**Model Architecture (Kiến trúc mô hình)** là thiết kế "bộ não" của mô hình: cách bạn chọn các lớp (`Conv2d`, `ReLU`, `MaxPool2d`, `BatchNorm2d`, `Dropout`, `Linear`, ...), cách nối chúng với nhau (`Sequential` hoặc rẽ nhánh trong `forward`), và số lượng kênh/neuron ở từng lớp.

| Nhóm | Thành phần | Vai trò |
| :--- | :--- | :--- |
| **Model Architecture** | `nn.Module`, `Conv2d`, `ReLU`, `MaxPool2d`, `Flatten`, `Linear`, `BatchNorm2d`, `Dropout` | Quyết định mô hình **nhìn và xử lý dữ liệu như thế nào** (sức chứa trí nhớ và khả năng biểu diễn đặc trưng). |
| **Training Pipeline / Hyperparameters** | `loss_fn` (`CrossEntropyLoss`), `optimizer` (`Adam`, `SGD`), `lr`, `batch_size`, `epochs` | Quyết định **cách chấm điểm và dạy** cho bộ khung đó cập nhật trọng số. |

---

## 2. Giải thích sâu từng lớp cốt lõi trong CNN

### 2.1. `nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0)`
- **Bản chất:** Trượt một ô lọc (kernel) kích thước `kernel_size × kernel_size` qua ảnh đầu vào để tính tích chập. Thực tế mỗi bộ lọc là một khối 3D có độ sâu bằng đúng `in_channels` (ví dụ ảnh RGB có độ sâu `3`; tầng 2 nhận `16` kênh từ tầng 1 thì độ sâu kernel là `16`).
- **Tác dụng:**
  - Giữ nguyên cấu trúc không gian 2D `(H, W)` để tận dụng mối quan hệ giữa các điểm ảnh nằm cạnh nhau.
  - **Tầng nông (đầu mạng):** học đặc trưng cấp thấp (cạnh ngang/dọc/chéo, mảng màu, độ tương phản).
  - **Tầng sâu:** ghép các nét cấp thấp thành đặc trưng cấp cao (mắt, mũi, tai nhọn, mõm dài, kết cấu lông).
- **Công thức tính kích thước đầu ra `(H_out, W_out)`:**
  $$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2 \times \text{padding} - \text{kernel\_size}}{\text{stride}} \right\rfloor + 1$$
  - *Mẹo nhớ nhanh:* Với `kernel_size=3, stride=1, padding=1` $\implies H_{\text{out}} = H_{\text{in}}$ (giữ nguyên kích thước ảnh!).

### 2.2. `nn.ReLU()` (Rectified Linear Unit)
- **Công thức:** $\text{ReLU}(x) = \max(0, x)$ — số dương giữ nguyên, số âm biến thành `0`.
- **Tại sao bắt buộc phải có?**
  - `Conv2d` và `Linear` đều là các **phép biến đổi tuyến tính** ($Wx + b$).
  - Về mặt toán học, tích của nhiều hàm tuyến tính nối tiếp vẫn chỉ là **một hàm tuyến tính duy nhất** (chỉ vẽ được đường thẳng/mặt phẳng phẳng).
  - `ReLU` đưa vào **tính phi tuyến (non-linearity)**, giúp mạng bẻ cong ranh giới quyết định để phân biệt các hình khối phức tạp như Chó và Mèo.
- **Ưu điểm:** Tính toán cực nhanh, giảm hiện tượng triệt tiêu đạo hàm (vanishing gradient) so với `Sigmoid`/`Tanh` ở các lớp ẩn.

### 2.3. `nn.MaxPool2d(kernel_size=2, stride=2)`
- **Cơ chế:** Chia bản đồ đặc trưng thành các ô `2 × 2` không chồng lên nhau và chỉ giữ lại **1 giá trị lớn nhất** trong mỗi ô.
- **3 tác dụng lớn:**
  1. **Giảm kích thước không gian đi 2 lần** mỗi chiều (`224×224` $\rightarrow$ `112×112`), tức giảm **4 lần** số điểm ảnh $\rightarrow$ giảm cực mạnh số tham số và tốc độ tính toán ở các lớp sau.
  2. **Tăng vùng nhìn (Receptive Field):** Sau khi thu nhỏ, một ô `3×3` ở lớp `Conv2d` tiếp theo sẽ nhìn được vùng rộng hơn gấp đôi trên ảnh gốc.
  3. **Bất biến dịch chuyển nhẹ:** Nếu tai mèo dịch sang trái/phải 1 pixel, giá trị cực đại trong ô `2×2` gần như không đổi $\rightarrow$ mô hình ổn định hơn.

### 2.4. `nn.Flatten(start_dim=1, end_dim=-1)`
- **Cơ chế:** Mặc định giữ nguyên chiều `0` (`batch_size`) và nhân gộp toàn bộ các chiều còn lại thành một vector 1D.
- **Ví dụ:** `[128, 32, 56, 56]` $\rightarrow$ `[128, 32 × 56 × 56]` = `[128, 100352]`.
- **Vai trò:** Là cầu nối bắt buộc giữa khối trích xuất đặc trưng 2D (`Conv2d`) và khối phân loại 1D (`Linear`).

### 2.5. `nn.Linear(in_features, out_features)`
- **Công thức:** $y = x W^T + b$, trong đó $W$ có kích thước `(out_features, in_features)` và $b$ có kích thước `(out_features,)`.
- **Vai trò:** Tổng hợp toàn bộ đặc trưng đã duỗi phẳng để tính điểm số thô (`logits`) cho từng lớp đầu ra.
- **Lưu ý trọng số:** Lớp `Linear` ngay sau `Flatten` thường chiếm **trên 90% tổng số tham số** của cả mô hình CNN cơ bản (dễ gây nặng máy và học vẹt nếu ảnh trước khi `Flatten` còn quá to).

---

## 3. Các lớp mở rộng hay gặp trong kiến trúc thực tế

Khi nâng cấp từ mạng 2 tầng cơ bản lên mạng chuẩn thực tế (90%+), bạn sẽ gặp thêm 3 lớp sau:

1. **`nn.BatchNorm2d(num_features)`** *(thường đặt giữa `Conv2d` và `ReLU`)*:
   - Chuẩn hóa đầu ra của `Conv2d` về trung bình `0`, phương sai `1` trong mỗi batch.
   - **Tác dụng:** Giúp model hội tụ nhanh hơn, ổn định hơn, cho phép dùng `learning rate` cao hơn. *(Lưu ý: hành xử khác nhau giữa `model.train()` và `model.eval()`).*
2. **`nn.Dropout(p=0.5)`** *(thường đặt trước `Linear` cuối)*:
   - Lúc train, tắt ngẫu nhiên `50%` số neuron để ép mạng không phụ thuộc vào một vài đặc trưng cố định (chống **overfitting / học vẹt**). Lúc `model.eval()` tự động tắt đi.
3. **`nn.AdaptiveAvgPool2d((1, 1))`** *(thay cho `MaxPool2d` cuối trước `Flatten`, dùng trong ResNet)*:
   - Ép mọi bản đồ đặc trưng về kích thước `1 × 1` bằng cách lấy trung bình mỗi kênh.
   - **Tác dụng cực mạnh:** Giảm số đầu vào cho `Linear` từ `32 × 56 × 56 = 100.352` xuống chỉ còn **`32`**, làm mô hình nhẹ đi hàng chục lần và nhận được mọi kích thước ảnh đầu vào!

---

## 4. Phân tích khi đảo lộn thứ tự `Conv2d -> ReLU -> MaxPool2d`

| Thứ tự | Chuyện gì xảy ra? | Đánh giá |
| :--- | :--- | :--- |
| **`Conv2d -> ReLU -> MaxPool2d`** | Trích xuất đặc trưng $\rightarrow$ xóa số âm $\rightarrow$ giữ cực đại từng ô `2×2`. | **Chuẩn mực nhất** |
| **`Conv2d -> MaxPool2d -> ReLU`** | Vẫn chạy và cho kết quả toán học **giống hệt** vì $\max(\text{ReLU}(x)) = \text{ReLU}(\max(x))$ (hàm ReLU đơn điệu không giảm). | Chạy được, ít phổ biến hơn |
| **`MaxPool2d -> Conv2d -> ReLU`** | Thu nhỏ ảnh gốc ngay từ đầu trước khi quét bộ lọc `3×3`, làm mất nhiều chi tiết nhỏ (mắt, râu, viền mảnh). | **Kém hiệu quả**, giảm accuracy |
| **`ReLU -> Conv2d`** *(ở lớp đầu)* | Nếu pixel ảnh gốc đã chuẩn hóa `[0, 1]` (toàn số không âm) thì `ReLU` đầu vào trở thành **vô tác dụng**; phần sau `Conv2d` lại không có phi tuyến. | **Sai thiết kế** |
| **`Flatten -> Conv2d`** | `Flatten` biến Tensor 4D thành 2D `[N, C*H*W]`, trong khi `Conv2d` bắt buộc đầu vào phải là 3D/4D có chiều `H, W`. | **Lỗi `RuntimeError` ngay lập tức** |
| **Bỏ toàn bộ `ReLU`** | Nhiều lớp `Conv2d`/`Linear` nối tiếp chỉ gộp lại thành 1 phép biến đổi tuyến tính duy nhất. | **Accuracy tụt thê thảm** |

---

## 5. Thực hành nhẩm `shape` và Tính số tham số (Bài toán Chó/Mèo)

Giả sử đầu vào `X` có shape `[128, 3, 224, 224]`:

| Bước | Lớp | Công thức tính tham số | Số tham số | Shape đầu ra |
| :--- | :--- | :--- | ---: | :--- |
| 1 | `Conv2d(3, 16, k=3, p=1)` | `(3 × 16 × 3 × 3) + 16` | `448` | `[128, 16, 224, 224]` |
| 2 | `ReLU()` | Không có tham số học | `0` | `[128, 16, 224, 224]` |
| 3 | `MaxPool2d(2)` | Không có tham số học | `0` | `[128, 16, 112, 112]` |
| 4 | `Conv2d(16, 32, k=3, p=1)` | `(16 × 32 × 3 × 3) + 32` | `4.640` | `[128, 32, 112, 112]` |
| 5 | `ReLU()` | Không có tham số học | `0` | `[128, 32, 112, 112]` |
| 6 | `MaxPool2d(2)` | Không có tham số học | `0` | `[128, 32, 56, 56]` |
| 7 | `Flatten()` | Không có tham số học | `0` | `[128, 100352]` |
| 8 | `Linear(100352, 2)` | `(100352 × 2) + 2` | `200.706` | `[128, 2]` |
| **Tổng** | | | **`205.794`** | **~0,79 MB (`float32`)** |

**Điểm tinh ý để ghi điểm với mentor:**
- Nhìn vào bảng trên, lớp `Linear(100352, 2)` chiếm tới **97,5%** số tham số dù chỉ là lớp cuối!
- Nếu muốn giảm tham số mà tăng độ thông minh của mạng: chỉ cần thêm 1–2 tầng `Conv2d + MaxPool2d(2)` (để ảnh nhỏ xuống `28×28` hoặc `14×14`), hoặc dùng `AdaptiveAvgPool2d((1, 1))` trước `Flatten()`.

---

## 6. Bộ câu hỏi Mentor hay kiểm tra (Mock Q&A)

### Câu 1: Vì sao dùng `Conv2d` cho ảnh chứ không dùng `Flatten` + `Linear` ngay từ đầu (như MLP)?
- Nếu dùng `Linear` ngay trên ảnh `224×224×3 = 150.528` pixel để nối sang lớp ẩn `512` neuron, chỉ riêng lớp đầu đã tốn `150.528 × 512 ≈ 77 triệu` tham số (quá nặng và dễ học vẹt).
- Hơn nữa, `Linear` coi mọi pixel độc lập nhau, làm mất thông tin vị trí không gian 2D; trong khi `Conv2d` dùng chung bộ lọc nhỏ `3×3` trượt khắp ảnh (ít tham số hơn hàng nghìn lần) và giữ nguyên cấu trúc hình học của vật thể.

### Câu 2: Khi nào `nn.Sequential` không dùng được nữa?
- `nn.Sequential` chỉ chạy **tuần tự một đường thẳng** từ lớp trên xuống lớp dưới.
- Khi mô hình có **nhiều nhánh song song**, **cộng nối tắt (Skip Connection như ResNet: `out = conv(x) + x`)**, hoặc **nhiều đầu vào / nhiều đầu ra**, bạn phải khai báo từng lớp riêng trong `__init__` và tự viết luồng nối trong `forward(self, x)`.

### Câu 3: Thay ảnh đầu vào từ `224×224` sang `128×128` thì trong kiến trúc phải sửa chỗ nào?
- Các lớp `Conv2d`, `ReLU`, `MaxPool2d`, `Flatten` **không cần sửa**.
- Duy nhất lớp **`nn.Linear(..., 2)`** sau `Flatten` phải sửa `in_features` theo kích thước mới: `128 -> 64 -> 32`, nên sửa thành `nn.Linear(32 * 32 * 32, 2)`. *(Nếu có `AdaptiveAvgPool2d((1, 1))` thì thậm chí không cần sửa `Linear` luôn).*

### Câu 4: Tại sao `forward` chỉ trả về `logits` mà không gắn `nn.Softmax(dim=1)` ở cuối `Sequential`?
- Vì `nn.CrossEntropyLoss()` đã tích hợp sẵn `LogSoftmax` bên trong để tính toán ổn định số học (tránh tràn số/chia cho 0). Gắn thêm `Softmax` ở cuối kiến trúc sẽ làm sai lệch gradient và tính thừa 1 lần.
