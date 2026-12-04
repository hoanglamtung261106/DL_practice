# Bộ câu hỏi "Vì sao" về Class (OOP) chuẩn bị cho PyTorch

Tài liệu tổng hợp các câu hỏi cốt lõi về `class` trong Python gắn liền với cách PyTorch thiết kế `nn.Module` và `Dataset`.

---

### 1. Vì sao trong `class` phải có `self` ở các phương thức?
**Trả lời:**
Khi bạn gọi `obj.forward()`, Python tự động dịch ngầm thành `B.forward(obj)` — tức là tự truyền chính đối tượng `obj` vào làm đối số đầu tiên. Tham số `self` dùng để hứng đối tượng đó, giúp phương thức biết mình đang thao tác trên dữ liệu (`self.a`, `self.b`) của **instance nào** (vì một class có thể tạo ra nhiều object khác nhau).

---

### 2. Vì sao cần `__init__` thay vì gán biến trực tiếp ở ngoài?
**Trả lời:**
`__init__` là hàm khởi tạo tự động chạy ngay khi bạn tạo object (`obj = B(x, y)`). Nó đảm bảo mọi object sinh ra đều có đầy đủ trạng thái/thuộc tính ban đầu cần thiết. Trong PyTorch, `__init__` là nơi khai báo toàn bộ các layer (`nn.Linear`, `nn.Conv2d`,...) để mô hình sẵn sàng trước khi chạy dữ liệu.

---

### 3. Vì sao lớp con phải gọi `super().__init__()`?
**Trả lời:**
Khi lớp con (`B`) viết lại `__init__`, nó sẽ ghi đè `__init__` của lớp cha (`A`). Nếu không gọi `super().__init__()`, phần khởi tạo của lớp cha sẽ **không chạy**. Trong PyTorch, nếu quên `super().__init__()` khi kế thừa `nn.Module`, PyTorch sẽ không thể đăng ký các layer/trọng số (`parameters`) của mô hình và báo lỗi ngay.

---

### 4. Vì sao PyTorch tách riêng `__call__` và `forward` (tại sao không gọi thẳng `model.forward(x)` mà lại gọi `model(x)`)?
**Trả lời:**
Đây là mẫu thiết kế rất thông minh của PyTorch:
- `__call__` là nơi lớp cha (`nn.Module`) làm các việc **tiền xử lý và hậu xử lý chung** (như chạy hooks, theo dõi gradient, quản lý trạng thái train/eval...) rồi mới gọi `self.forward(x)`.
- Người dùng khi viết model con chỉ cần tập trung ghi đè `forward(self, x)` cho phần tính toán của riêng mình mà không làm mất các cơ chế ngầm quan trọng trong `__call__`.

---

### 5. Vì sao cần ghi đè phương thức (Method Overriding)?
**Trả lời:**
Lớp cha định nghĩa một khuôn mẫu chung (ví dụ `A` có `forward`), còn mỗi lớp con (`B`) sẽ có cách xử lý riêng. Nhờ ghi đè `forward`, bên ngoài chỉ cần gọi thống nhất một tên hàm `obj()` hoặc `obj.forward()`, nhưng mỗi loại model sẽ tự chạy đúng logic của riêng nó (tính đa hình - Polymorphism).

---

### 6. Vì sao khi không cần dùng `self` thì nên gắn `@staticmethod`?
**Trả lời:**
Nếu một hàm nằm trong `class` chỉ để tính toán thuần túy từ tham số truyền vào và không đụng gì đến thuộc tính của `obj` (`self.a`), gắn `@staticmethod` báo cho Python biết đừng tự truyền `self` vào nữa, giúp tránh lỗi `TypeError` và làm code rõ ràng hơn về mặt ý đồ.

---

### 7. Vì sao trong Python vẫn dùng `if __name__ == "__main__":` khi đã có `class`?
**Trả lời:**
Để tách biệt phần **định nghĩa** (`class A`, `class B`) và phần **chạy thử nghiệm** (`main()`). Nhờ vậy, sau này khi bạn `import B` từ file khác để tái sử dụng model, hàm `main()` sẽ không tự động chạy lung tung.

---

## Bộ câu hỏi "Sẽ ra sao nếu..."

### 1. Sẽ ra sao nếu quên `self` trong `def square(x):` rồi gọi `obj.square(obj.a)`?
**Trả lời:**
Python báo lỗi `TypeError: A.square() takes 1 positional argument but 2 were given`. Vì khi gọi qua `obj`, Python tự truyền thêm `obj` làm đối số đầu tiên, nên hàm nhận 2 đối số thay vì 1.

---

### 2. Sẽ ra sao nếu trong `B.__init__` quên gọi `super().__init__(a)`?
**Trả lời:**
- Trong `class.py`: `self.a` sẽ **không tồn tại** trên `obj` (vì `__init__` của `A` không được chạy). Khi gọi `obj.forward()` dùng `self.a`, Python báo lỗi `AttributeError: 'B' object has no attribute 'a'`.
- Trong PyTorch (`nn.Module`): PyTorch sẽ báo lỗi `AttributeError: cannot assign module before Module.__init__() call` ngay khi bạn gán layer (ví dụ `self.fc = nn.Linear(...)`).

---

### 3. Sẽ ra sao nếu trong `__call__` quên `return self.forward()` (chỉ viết `self.forward()`)?
**Trả lời:**
`self.forward()` vẫn chạy, nhưng giá trị trả về không được truyền ra ngoài. Khi bạn gọi `y = obj()`, biến `y` sẽ nhận giá trị `None` thay vì kết quả tính toán.

---

### 4. Sẽ ra sao nếu gọi thẳng `obj.forward()` thay vì `obj()` trong PyTorch?
**Trả lời:**
Hàm `forward` vẫn chạy và trả về kết quả, nhưng **toàn bộ phần xử lý ngầm trong `__call__` của `nn.Module` bị bỏ qua** (các hook không chạy, một số cơ chế theo dõi/autograd có thể hoạt động không đúng như mong đợi). Vì vậy trong PyTorch luôn gọi `model(x)` thay vì `model.forward(x)`.

---

### 5. Sẽ ra sao nếu lớp con `B` không viết lại `forward`, mà chỉ kế thừa từ `A`?
**Trả lời:**
Khi gọi `obj()` hoặc `obj.forward()`, Python sẽ tự tìm lên lớp cha `A` và chạy `A.forward(obj)`. Trong PyTorch, nếu bạn không ghi đè `forward` khi kế thừa `nn.Module`, `nn.Module.forward` mặc định sẽ báo lỗi `NotImplementedError`.

---

### 6. Sẽ ra sao nếu không có `if __name__ == "__main__":` mà gọi thẳng `main()` ở cuối file?
**Trả lời:**
Khi chạy trực tiếp file đó thì vẫn bình thường. Nhưng nếu sau này bạn `import class` từ một file khác để dùng lại `class B`, hàm `main()` sẽ **tự động chạy luôn** lúc import (ví dụ tự nhiên bắt `input()`), gây treo hoặc lỗi chương trình.

---

## Bộ câu hỏi về `Dataset` (`__len__` và `__getitem__`)

### 1. Vì sao PyTorch cần `__len__` và `__getitem__` trong `Dataset`?
**Trả lời:**
Khi đưa `ds` vào `DataLoader(ds, batch_size=32, shuffle=True)`, `DataLoader` cần:
- Gọi `len(ds)` (`__len__`) để biết tổng số mẫu mà chia batch và xáo trộn (`shuffle`).
- Gọi `ds[idx]` (`__getitem__`) để bốc từng mẫu (ảnh + nhãn) theo chỉ số `idx` ghép thành batch đưa vào model train.

---

### 2. Sẽ ra sao nếu không có `__len__` mà chỉ dùng `print(len(ds.data))`?
**Trả lời:**
- `print(len(ds.data))` vẫn chạy bình thường vì `ds.data` là `list` có sẵn `__len__`.
- Nhưng `len(ds)` sẽ báo lỗi `TypeError: object of type '...' has no len()`.
- Trong PyTorch, `DataLoader` **không biết** thuộc tính bên trong bạn đặt tên là `data`, `images` hay `paths` — nó chỉ gọi đúng chuẩn `len(ds)`. Thiếu `__len__`, `DataLoader` sẽ báo lỗi ngay.

---

### 3. Vì sao `ds[1]` lại tự hiểu là gọi `__getitem__`?
**Trả lời:**
Đó là cơ chế **Python Data Model** — Python quy ước sẵn các cú pháp đặc biệt sẽ tự động dịch sang các dunder methods (`__...__`) tương ứng:
- `ds[1]` ➔ `ds.__getitem__(1)`
- `len(ds)` ➔ `ds.__len__()`
- `obj()` ➔ `obj.__call__()`
- `print(obj)` ➔ `obj.__str__()`
