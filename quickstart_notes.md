# Ghi chú học PyTorch qua `quickstart_tutorial.py`

Tài liệu gốc: [quickstart_tutorial.py](file:///d:/hoc_viec/tutorials/pytorch_tutorial/beginner_source/basics/quickstart_tutorial.py)

---

## 1. Cách chạy file trên terminal
Tại thư mục `d:\hoc_viec\my_practice`:
```powershell
uv run python quickstart_tutorial.py
```
*(Hoặc `python quickstart_tutorial.py` nếu đã kích hoạt môi trường ảo.)*

---

## 2. File này làm gì?
- Dự đoán **10 loại quần áo / giày dép** từ bộ dữ liệu mẫu **FashionMNIST** (không phải dự đoán chữ).
- Danh sách 10 nhãn ở dòng [218–229](file:///d:/hoc_viec/tutorials/pytorch_tutorial/beginner_source/basics/quickstart_tutorial.py#L218-L229): `T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`.

---

## 3. Phân biệt `torch`, `nn`, và `torchvision`
- **`torch`**: Thư viện lõi của PyTorch (cung cấp `Tensor`, phép toán trên CPU/GPU, và tự động tính đạo hàm `autograd`).
- **`nn` (`torch.nn`)**: Bộ gạch xây mạng nơ-ron nằm trong `torch` (`nn.Module`, `nn.Linear`, `nn.Conv2d`, `nn.ReLU`, `nn.CrossEntropyLoss`...).
- **`torchvision`**: Thư viện chuyên cho xử lý ảnh (`datasets`, `transforms`, `models`).
  - Khi tự code mô hình Chó/Mèo: nên dùng `torchvision` cho phần load & xử lý ảnh (`ImageFolder`, `transforms`), còn phần mô hình thì tự viết class `nn.Module` để hiểu bản chất.

---

## 4. Khung xương của `quickstart_tutorial.py`
1. **Chuẩn bị dữ liệu (`Dataset` & `DataLoader`)** — dòng [32–74](file:///d:/hoc_viec/tutorials/pytorch_tutorial/beginner_source/basics/quickstart_tutorial.py#L32-L74)
   - `v2.Compose([...])`: ghép nhiều bước tiền xử lý ảnh thành một chuỗi chạy lần lượt (chuyển ảnh sang `Tensor` kiểu `float32`).
   - `DataLoader(..., batch_size=64)`: chia dữ liệu thành từng lô 64 ảnh (`X`) và 64 nhãn (`y`).
2. **Tạo mô hình (`nn.Module`)** — dòng [82–115](file:///d:/hoc_viec/tutorials/pytorch_tutorial/beginner_source/basics/quickstart_tutorial.py#L82-L115) *(trọng tâm)*
3. **Huấn luyện & Đánh giá (`train` & `test`)** — dòng [125–188](file:///d:/hoc_viec/tutorials/pytorch_tutorial/beginner_source/basics/quickstart_tutorial.py#L125-L188) *(trọng tâm)*
   - 5 bước kinh điển trong `train` (dòng [141–156](file:///d:/hoc_viec/tutorials/pytorch_tutorial/beginner_source/basics/quickstart_tutorial.py#L141-L156)):
     1. `pred = model(X)` (dự đoán)
     2. `loss = loss_fn(pred, y)` (tính lỗi)
     3. `loss.backward()` (tính đạo hàm ngược)
     4. `optimizer.step()` (cập nhật trọng số)
     5. `optimizer.zero_grad()` (xóa đạo hàm cũ)
   - Trong `test` (dòng [162–173](file:///d:/hoc_viec/tutorials/pytorch_tutorial/beginner_source/basics/quickstart_tutorial.py#L162-L173)): dùng `model.eval()` và `with torch.no_grad():` để tắt tính đạo hàm.
4. **Lưu mô hình** — dòng [196–200](file:///d:/hoc_viec/tutorials/pytorch_tutorial/beginner_source/basics/quickstart_tutorial.py#L196-L200) (`model.state_dict()` → `model.pth`).
5. **Nạp lại & Dự đoán** — dòng [206–238](file:///d:/hoc_viec/tutorials/pytorch_tutorial/beginner_source/basics/quickstart_tutorial.py#L206-L238).

---

## 5. Giải đáp chi tiết các lớp trong mô hình
- **`forward(self, x)`**: Hàm bắt buộc của `nn.Module` (khi gọi `model(X)`, PyTorch tự chạy `forward`). Các tên như `forward_encoder`, `forward_decoder` trong OCR/Transformer là tên hàm do người viết tự đặt để chia nhỏ code.
- **`nn.Flatten()`**: Duỗi phẳng ma trận ảnh 2D (`28 x 28`) thành vector 1D (`784`) để đưa vào `nn.Linear`.
- **`nn.Sequential(...)`**: Hộp chứa xếp các lớp nối tiếp nhau theo thứ tự (đầu ra lớp trước tự động làm đầu vào lớp sau).
- **`nn.Linear(a, b)`**: Lớp biến đổi tuyến tính theo công thức:
  $$y = x W^T + \text{bias}$$
  - `a`: số chiều đầu vào (ví dụ `28*28 = 784`).
  - `b`: số nơ-ron / số chiều đầu ra (ví dụ `512` là số tự chọn; lớp cuối cùng thường đặt `num_classes` bằng đúng số nhãn cần phân loại, ví dụ `10` cho FashionMNIST hoặc `2` cho Chó/Mèo).
- **Tại sao có 3 `Linear` và 2 `ReLU` xen giữa?**
  - Nhiều lớp `Linear` giúp mạng học sâu hơn.
  - `ReLU` tạo tính phi tuyến để các lớp `Linear` không bị gộp thành 1 lớp duy nhất về mặt toán học.
  - Không đặt `ReLU` sau lớp `Linear` cuối cùng để giữ nguyên điểm số thô (*logits*, gồm cả âm và dương) cho `CrossEntropyLoss`.

---

## Các câu hỏi "Tại sao" cốt lõi

### 1. Tại sao `forward(self, x)` lại tách riêng với `__init__`?
- `__init__` chỉ là nơi **khai báo và khởi tạo các layer** (`Flatten`, `Linear`, `ReLU`), lúc này dữ liệu chưa đi qua.
- `forward(self, x)` mới là nơi **định nghĩa đường đi của dữ liệu** từ đầu vào `x` qua từng layer để ra kết quả cuối (`logits`).
- Khi gọi `model(x)`, PyTorch tự động chạy `forward(x)` và ghi lại các phép tính để phục vụ việc tính đạo hàm ngược (`loss.backward()`).

---

### 2. `logits` là gì và tại sao `forward` trả về `logits` mà không gắn `Softmax` luôn?
- **`logits`** là điểm số thô (raw scores) ở lớp cuối cùng trước khi chuyển thành xác suất.
- `nn.CrossEntropyLoss()` đã tích hợp sẵn `LogSoftmax` bên trong để tính toán ổn định hơn. Nếu gắn thêm `Softmax` vào `forward` sẽ bị tính 2 lần.
- Khi dự đoán (inference), nếu cần xác suất `%` thì mới cho `logits` qua `nn.Softmax(dim=1)`; còn chỉ cần lấy nhãn dự đoán thì dùng `logits.argmax(1)`.

---

### 3. Tại sao `Softmax` cần `dim=1`?
- Softmax tính xác suất dựa trên **cả vector** theo công thức $\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$ sao cho tổng bằng 1.
- `dim=1` báo cho PyTorch biết cộng tổng theo từng hàng (từng mẫu ảnh trong batch), chứ không cộng dồn cả batch lại.

---

### 4. Tại sao `+ b` (bias) ở lớp cuối lại có kích thước bằng `num_classes`?
- Lớp `nn.Linear(in_features, out_features)` tính $y = xW^T + b$.
- Ở lớp cuối cùng, `out_features` chính là `num_classes` (ví dụ 10 lớp), nên vector bias `b` cũng có đúng `num_classes` phần tử, mỗi phần tử tương ứng với 1 lớp.

---

### 5. Tại sao phải dùng `.to(device)`?
- Dùng để chuyển Tensor hoặc toàn bộ Model lên phần cứng xử lý (`cpu` hoặc GPU `cuda` / `mps`).
- Model và dữ liệu (`X`, `y`) **bắt buộc phải nằm trên cùng một `device`**, nếu không PyTorch sẽ báo lỗi `RuntimeError`.

---

### 6. Các giá trị $b_i$ (bias) trong một lớp có quan hệ gì với nhau không?
- **Không phụ thuộc trực tiếp vào nhau.** Mỗi $b_i$ là một tham số độc lập ứng với 1 đầu ra $i$ (1 neuron ở lớp đó), được cập nhật riêng theo gradient của riêng nó trong quá trình train.
- Tuy nhiên, ở lớp cuối cùng khi đi qua `Softmax` (hoặc `CrossEntropyLoss`), vì xác suất các lớp cạnh tranh nhau (tổng bằng 1), nên việc tăng $b_i$ của lớp này sẽ gián tiếp làm giảm xác suất tương đối của các lớp khác.

---

### 7. Ma trận trọng số $W$ của `nn.Linear(in_features, out_features)` có kích thước nào?
- Trong PyTorch, `nn.Linear(in_features, out_features)` lưu ma trận $W$ có kích thước **`(out_features, in_features)`** (hàng trước, cột sau).
- Khi tính toán cho 1 batch đầu vào $x$ kích thước `(batch_size, in_features)`, PyTorch thực hiện phép nhân ma trận:
  $$y = x W^T + b$$
  - $x$: `(batch_size, in_features)`
  - $W^T$: `(in_features, out_features)`
  - $b$: `(out_features,)` (tự động cộng vào từng hàng nhờ broadcasting)
  - Kết quả $y$: `(batch_size, out_features)`

---

## Các câu hỏi "Tại sao" & "Sẽ ra sao" về Train / Test

### 8. Tại sao phải lan truyền ngược (`loss.backward()`)?
- Để tính đạo hàm $\frac{\partial \text{loss}}{\partial W}$ cho toàn bộ hàng nghìn/triệu trọng số cùng lúc (dùng quy tắc đạo hàm hợp từ cuối về đầu), giúp biết mỗi trọng số cần tăng hay giảm bao nhiêu để `loss` giảm xuống.

---

### 9. Sẽ ra sao nếu quên `optimizer.zero_grad()`?
- Trong PyTorch, `.grad` mặc định bị **cộng dồn** qua các batch. Nếu quên `zero_grad()`, đạo hàm của batch cũ sẽ cộng dồn vào batch mới làm hướng cập nhật trọng số bị sai lệch hoàn toàn.

---

### 10. Sẽ ra sao nếu quên `optimizer.step()` mà chỉ gọi `loss.backward()`?
- `loss.backward()` chỉ tính đạo hàm và ghi vào `.grad` chứ **chưa sửa** trọng số. Nếu thiếu `optimizer.step()`, trọng số $W, b$ không bao giờ được cập nhật và model sẽ không học được gì (`loss` đứng im).

---

### 11. Tại sao trong `test` phải dùng `with torch.no_grad():`?
- Bình thường `model(X)` tự động ghi chép lại đồ thị tính toán để chuẩn bị cho `loss.backward()`, gây tốn RAM/VRAM. Trong `test` không cần train nên `torch.no_grad()` tắt việc ghi chép đó đi để chạy nhanh hơn và nhẹ máy hơn.

---

### 12. Sẽ ra sao nếu quên `model.eval()` khi test hoặc dự đoán?
- Các layer như `Dropout` vẫn tắt ngẫu nhiên neuron, còn `BatchNorm` vẫn tính theo batch hiện tại thay vì số liệu tích lũy. Kết quả dự đoán sẽ bị dao động thiếu ổn định (nhất là khi test từng ảnh lẻ).

---

### 13. Tại sao chỗ thì dùng `pred.argmax(1)`, chỗ thì dùng `pred[0].argmax(0)`?
- `pred` trong `test` là cả batch 2D `[64, 10]` ➔ tìm max theo chiều lớp (chiều `1`) nên dùng `argmax(1)`.
- `pred[0]` khi dự đoán 1 ảnh lẻ chỉ còn 1D `[10]` ➔ chỉ có duy nhất chiều `0` nên dùng `argmax(0)`.

---

### 14. Tại sao cần chạy nhiều `epoch` trên cùng một tập dữ liệu?
- 1 `batch` là học trên một nhóm nhỏ (ví dụ 64 ảnh) rồi sửa trọng số 1 lần; 1 `epoch` là đi hết toàn bộ tập dữ liệu 1 lượt. Vì mỗi bước chỉ chỉnh trọng số rất nhỏ (`lr`), cần lặp lại nhiều `epoch` để model hội tụ và đạt độ chính xác cao.
