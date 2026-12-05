# Ghi chú học PyTorch qua `classify_dog_cat.ipynb`

Tổng hợp các câu hỏi **"Tại sao"** và **"Sẽ ra sao nếu..."** khi chuyển từ `FashionMNIST` sang bài toán ảnh thật Chó/Mèo bằng `ImageFolder`.

---

## Bộ câu hỏi "Tại sao"

### 1. Tại sao `FashionMNIST` có tham số `train=True/False`, còn `ImageFolder` thì không?
- **`FashionMNIST`** tải cả tập train và tập test về **cùng một thư mục gốc** (`root="data"`), nên cần cờ `train=True/False` để báo cho PyTorch biết cần lấy phần nào.
- **`ImageFolder`** chỉ là công cụ đọc ảnh từ một thư mục có sẵn trên máy. Bạn đã tự tách thành 2 thư mục riêng (`.../train` và `.../test`) rồi trỏ thẳng `root` vào từng thư mục, nên không cần cờ `train` nữa.

---

### 2. Tại sao `ImageFolder` không có `download=True`?
- Các bộ dữ liệu mẫu như `FashionMNIST` được PyTorch gắn sẵn đường link tải bên trong code thư viện.
- `ImageFolder` dùng cho **dữ liệu riêng của bạn** trên máy (tự tải từ Kaggle hoặc tự chụp), nên không có link cố định để tự tải.

---

### 3. Tại sao với ảnh Chó/Mèo bắt buộc phải có `v2.Resize((224, 224))`?
- Ảnh Chó/Mèo ngoài đời có kích thước to nhỏ khác nhau.
- `DataLoader` gom `batch_size` ảnh lại thành **1 Tensor duy nhất** có shape `[N, C, H, W]` (ví dụ `[100, 3, 224, 224]`). Mọi ảnh trong batch bắt buộc phải cùng `H` và `W` thì mới xếp chồng thành 1 Tensor được.

---

### 4. Tại sao `ImageFolder` lại tự biết nhãn `0` là `Cat`, `1` là `Dog`?
- `ImageFolder` tự động quét tên các thư mục con bên trong `root`, sắp xếp theo **thứ tự bảng chữ cái (alphabet)** rồi đánh số từ `0, 1, 2, ...` (`Cat` ➔ `0`, `Dog` ➔ `1`).

---

## Bộ câu hỏi "Sẽ ra sao nếu..."

### 5. Sẽ ra sao nếu viết nhầm `v2.Resize(224, 224)` thay vì `v2.Resize((224, 224))`?
- Hàm `v2.Resize(size, interpolation=...)` nhận tham số 1 là `size`, tham số 2 là `interpolation` (thuật toán nội suy).
- Nếu thiếu cặp ngoặc tròn bên trong, Python hiểu `size=224` và `interpolation=224`, dẫn đến lỗi `KeyError: 224`.

---

### 6. Sẽ ra sao nếu chỉ dùng `v2.Resize((224, 224))` mà quên `v2.ToImage()` và `v2.ToDtype(torch.float32, scale=True)`?
- `Resize` mới chỉ đổi kích thước ảnh `PIL.Image`, **chưa chuyển sang `torch.Tensor`**.
- Khi đưa vào `DataLoader`, PyTorch sẽ báo lỗi `TypeError` vì `DataLoader` chỉ gom được `Tensor` chứ không gom trực tiếp đối tượng `PIL.Image`.

---

### 7. Sẽ ra sao nếu trong `v2.Resize(224)` chỉ truyền 1 số nguyên thay vì `(224, 224)`?
- PyTorch chỉ ép **cạnh ngắn hơn** của ảnh về `224` và giữ nguyên tỷ lệ khung hình, nên các ảnh khác nhau vẫn có thể có chiều dài khác nhau (không vuông).
- Khi `DataLoader` gom nhiều ảnh vào 1 batch, nó sẽ báo lỗi `RuntimeError: stack expects each tensor to be equal size`.

---

### 8. Sẽ ra sao nếu quên không chia `train/` và `test/` riêng mà cho `ImageFolder` đọc chung một thư mục?
- Model sẽ vừa học vừa thi trên cùng một tập ảnh (học vẹt / data leakage). Kết quả test có thể lên tới 99–100% nhưng khi đưa ảnh mới ngoài đời vào thì đoán sai.

---

## Bộ câu hỏi về Kiến trúc CNN (`Conv2d` & `Flatten`)

### 9. Tại sao phải dùng `Conv2d` trước rồi mới `Flatten`?
- **`Conv2d` (tích chập 2D)** cần giữ nguyên cấu trúc không gian 2D của ảnh (`[C, H, W]`) để trượt bộ lọc qua từng vùng pixel lân cận, từ đó trích xuất các đặc trưng hình ảnh như cạnh, góc, tai, mắt, lông...
- Sau khi các lớp `Conv2d` + `MaxPool2d` đã rút gọn và trích xuất xong đặc trưng, lúc đó mới dùng **`Flatten`** để duỗi phẳng thành vector 1D đưa vào `nn.Linear` thực hiện phân loại cuối cùng (`Cat` / `Dog`).

---

### 10. Sẽ ra sao nếu làm ngược lại: `Flatten` trước rồi mới đưa vào `Conv2d`?
- **Lỗi ngay lập tức (`RuntimeError`)!**
- `Flatten` biến ảnh 4D `[N, C, H, W]` thành 2D `[N, C*H*W]`. Trong khi đó `nn.Conv2d` **bắt buộc** đầu vào phải có dạng 3D hoặc 4D (`[N, C, H, W]`) để trượt bộ lọc theo 2 chiều không gian `H` và `W`.
- Ngoài ra, nếu duỗi phẳng ngay từ đầu, toàn bộ thông tin về vị trí các điểm ảnh cạnh nhau bị phá vỡ, làm mất ý nghĩa của mạng CNN.

---

### 11. Cơ chế và ý nghĩa của `nn.MaxPool2d(2)` là gì?
- **Cơ chế:** Chia ảnh (feature map) thành từng ô vuông `2 × 2` không chồng lên nhau, rồi trong mỗi ô 4 số chỉ **giữ lại đúng 1 số lớn nhất (`Max`)** và bỏ 3 số còn lại.
- **Ý nghĩa:**
  1. **Giảm kích thước đi một nửa** mỗi chiều (`224×224` ➔ `112×112`, tổng số điểm ảnh giảm **4 lần**), giúp mạng nhẹ và train nhanh hơn hẳn.
  2. **Giữ lại nét đặc trưng nổi bật nhất** (giá trị lớn nhất) và giúp model ít bị ảnh hưởng nếu con chó/mèo hơi dịch chuyển vị trí trong ảnh.

---

### 12. Sẽ ra sao nếu không dùng `MaxPool2d` (chỉ dùng `Conv2d` rồi `Flatten`)?
- Vẫn chạy được về mặt cú pháp, nhưng kích thước ảnh không được thu nhỏ (`224×224` vẫn giữ nguyên).
- Khi qua `Flatten()`, số lượng phần tử đưa vào `nn.Linear` sẽ cực kỳ khổng lồ (ví dụ `32 × 224 × 224 = 1.605.632` đầu vào), làm **ngốn rất nhiều RAM/VRAM**, train cực chậm và dễ bị **học vẹt (overfitting)**.

---

## Bộ câu hỏi về Tối ưu tốc độ Train trên Kaggle

### 13. `num_workers` và `pin_memory=True` trong `DataLoader` là gì?
- **`num_workers=2` (hoặc `4`):** Số tiến trình CPU chạy song song để đọc và `Resize` ảnh từ ổ đĩa trước, giúp GPU không phải ngồi chờ CPU.
- **`pin_memory=True`:** Cố định vùng nhớ đệm trên RAM (page-locked memory) để việc copy dữ liệu từ RAM lên VRAM của GPU (`X.to(device)`) diễn ra **nhanh hơn đáng kể**.
- **Lưu ý trên Kaggle:** Khi bật GPU (`cuda`), dùng cặp `num_workers=2, pin_memory=True` rất hiệu quả và an toàn.

---

### 14. Dùng `Adam` thay cho `SGD` có tốt hơn không?
- **Có, đặc biệt với người mới và bài toán CNN như Chó/Mèo:**
  - **`SGD`** dùng một tốc độ học (`lr`) cố định cho mọi trọng số, nên thường hội tụ chậm hơn và khó chọn `lr` chuẩn.
  - **`Adam`** (`torch.optim.Adam(model.parameters(), lr=1e-3)`) tự động điều chỉnh bước nhảy riêng cho từng trọng số dựa trên lịch sử gradient, giúp model **giảm loss nhanh hơn nhiều** chỉ sau vài epoch đầu.

---

### 15. Các sửa đổi vừa rồi (`num_workers=2`, `pin_memory=True`, `batch_size=128`, `Adam`) giúp nhanh hơn gấp mấy lần?
- **Tốc độ chạy mỗi epoch:** Nhanh hơn khoảng **2 – 4 lần** so với `num_workers=0` (trên Kaggle GPU, thường rút từ vài phút xuống còn khoảng **20–40 giây / epoch**).
  - *Giải thích:* `num_workers=2` giúp 2 luồng CPU đọc và resize ảnh song song trước khi GPU cần, còn `pin_memory=True` giúp đẩy batch từ RAM lên VRAM nhanh hơn — GPU không còn bị "đói dữ liệu" phải ngồi chờ CPU.
- **Tốc độ học (số epoch cần để đạt độ chính xác cao):** `Adam` giúp model hội tụ nhanh hơn khoảng **2 – 3 lần** so với `SGD` (chỉ cần ít epoch hơn đã thấy `Accuracy` tăng rõ rệt).
- *(Lưu ý: `v2.RGB()` không làm nhanh hơn mà giúp **chống lỗi crash** khi gặp ảnh 1 kênh hoặc 4 kênh).*
