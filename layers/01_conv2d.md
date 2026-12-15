# `nn.Conv2d` (Tích chập 2D)

## 1. Khái niệm
`nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0)` là lớp **tích chập 2 chiều**, dùng các bộ lọc (kernel/filter) kích thước nhỏ trượt qua toàn bộ chiều cao và chiều rộng của ảnh để trích xuất đặc trưng không gian.

Mỗi bộ lọc thực chất là một khối 3D có kích thước `(in_channels, kernel_size, kernel_size)`. Nếu `out_channels = 16`, lớp đó sở hữu **16 bộ lọc độc lập**, tạo ra **16 bản đồ đặc trưng (feature maps)**.

- **`stride` (Bước nhảy):** Số pixel mà bộ lọc nhảy mỗi lần trượt qua ảnh (mặc định `1`). `stride=1` trượt từng pixel một (giữ chi tiết); `stride=2` nhảy cóc 2 pixel một lần (làm ảnh đầu ra nhỏ đi một nửa).
- **`padding` (Đệm viền):** Số vòng số `0` (hoặc giá trị đệm) bọc thêm xung quanh rìa ảnh trước khi trượt (mặc định `0`). `padding=1` với `kernel_size=3` giúp bảo toàn thông tin ở mép ảnh và giữ nguyên kích thước `H × W`.

---

## 2. Công thức & Kích thước

- **Phép tính tại mỗi vị trí trượt:**
  $$Y[c_{\text{out}}, i, j] = b[c_{\text{out}}] + \sum_{c=0}^{C_{\text{in}}-1} \sum_{m=0}^{k-1} \sum_{n=0}^{k-1} W[c_{\text{out}}, c, m, n] \cdot X[c, i \cdot s + m, j \cdot s + n]$$
- **Kích thước đầu ra `(H_out, W_out)`:**
  $$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2 \cdot \text{padding} - \text{kernel\_size}}{\text{stride}} \right\rfloor + 1$$
- **Số tham số học được:**
  $$\text{Params} = (\text{in\_channels} \times \text{out\_channels} \times k_h \times k_w) + \text{out\_channels}$$
  *(Ví dụ: `Conv2d(3, 16, 3)` có $3 \times 16 \times 3 \times 3 + 16 = 448$ tham số).*

### Ví dụ trực quan & Chứng minh nhanh
1. **Ví dụ tính 1 ô đầu ra** (ảnh 1 kênh `4×4`, kernel `3×3`, `bias = 0`):
   ```text
   Ảnh X (góc trên trái 3×3):     Kernel W (3×3):
   [1, 2, 0]                      [1,  0, -1]
   [0, 1, 3]          ×           [1,  0, -1]
   [1, 0, 2]                      [1,  0, -1]
   ```
   Nhân từng cặp rồi cộng lại:
   `(1×1 + 2×0 + 0×(-1)) + (0×1 + 1×0 + 3×(-1)) + (1×1 + 0×0 + 2×(-1))`
   `= (1 + 0 + 0) + (0 + 0 - 3) + (1 + 0 - 2) = -3`.
   Con số `-3` chính là giá trị tại ô đầu tiên của bản đồ đặc trưng đầu ra!

2. **Chứng minh công thức `H_out`:**
   - Sau khi đệm `padding` ở **2 đầu** (trên & dưới), chiều cao mới là $H_{\text{in}} + 2 \cdot \text{padding}$.
   - Ô đầu tiên của kernel chiếm mất `kernel_size` pixel, nên phần chiều dài còn dư để trượt tiếp là $(H_{\text{in}} + 2 \cdot \text{padding} - \text{kernel\_size})$.
   - Chia cho bước nhảy `stride` để biết **trượt thêm được bao nhiêu bước**, rồi **`+ 1`** (vì tính cả vị trí đầu tiên) $\implies H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1$.

---

## 3. Vai trò trong kiến trúc
- Là **đôi mắt** của mạng CNN: giữ nguyên cấu trúc 2D của ảnh để nhận biết các điểm ảnh đứng cạnh nhau tạo thành nét gì.
- **Tầng nông:** Bắt cạnh thẳng, cạnh cong, góc, mảng sáng/tối.
- **Tầng sâu:** Ghép các nét của tầng trước thành bộ phận (tai, mắt, mũi, lông).

---

## 4. Ưu điểm & Nhược điểm
- **Ưu điểm:**
  - **Chia sẻ trọng số (Weight Sharing):** Một bộ lọc `3×3` trượt khắp ảnh giúp tiết kiệm tham số gấp hàng nghìn lần so với `Linear`.
  - **Bất biến dịch chuyển cục bộ:** Con mèo đứng góc trái hay góc phải thì bộ lọc trượt tới đó vẫn nhận ra.
- **Nhược điểm:**
  - Tốn nhiều phép tính (FLOPs) khi ảnh đầu vào lớn và `out_channels` lớn.
  - Mỗi bộ lọc chỉ nhìn được vùng cục bộ nhỏ (`3×3`), nên phải xếp nhiều tầng hoặc kèm `MaxPool2d` mới nhìn được tổng thể.

---

## 5. Lưu ý thực chiến
- **Combo vàng hay dùng nhất:** `kernel_size=3, padding=1` (vì giúp giữ nguyên `H` và `W` của ảnh, chỉ để `MaxPool2d` lo việc thu nhỏ).
- `in_channels` của lớp `Conv2d` đầu tiên luôn bằng số kênh ảnh (`3` cho RGB, `1` cho ảnh xám); các lớp sau phải khớp đúng `out_channels` của lớp trước.
- Nếu ngay sau `Conv2d` có `BatchNorm2d`, thường đặt `bias=False` để tiết kiệm tính toán.

---

## 6. Các câu hỏi "Tại sao?"
1. **Tại sao hay dùng `kernel_size=3` (lẻ) mà hiếm khi dùng `2` hay `4`?**
   - Số lẻ (`3×3`, `5×5`) có **1 pixel tâm đối xứng ở giữa**, giúp đặt `padding=1` (với `3×3`) giữ nguyên kích thước ảnh cân đối 4 phía. Số chẵn không có tâm đối xứng nên dễ bị lệch tọa độ.
2. **Tại sao càng vào sâu thì `out_channels` càng tăng (`16 -> 32 -> 64`)?**
   - Vì ảnh càng vào sâu càng nhỏ (`224 -> 112 -> 56`), thông tin không gian giảm đi nên cần tăng số kênh để mô tả các tổ hợp đặc trưng ngày càng phong phú (tai, mắt, mũi, vằn lông...).
3. **Tại sao tầng nông học được cạnh/viền, còn tầng sâu lại học được ghép thành bộ phận?**
   - **Vùng nhìn (Receptive Field) rộng dần:** Ở tầng 1, mỗi ô `3×3` chỉ nhìn đúng `3×3` pixel trên ảnh gốc (quá nhỏ, chỉ đủ thấy ranh giới sáng/tối = cạnh/viền). Sau khi qua `MaxPool2d(2)` và các tầng `Conv2d` tiếp theo, một ô `3×3` ở tầng sâu thực chất đang nhìn bao quát một vùng lớn hơn nhiều trên ảnh gốc (ví dụ `10×10`, `30×30` pixel...).
   - **Tính phân cấp (Hierarchical Features):** Đầu vào của tầng sâu không phải pixel thô mà là **bản đồ các cạnh/viền từ tầng trước**. Bộ lọc tầng sâu cộng dồn sự xuất hiện đồng thời của nhiều cạnh (ví dụ: 2 cạnh chéo chụm đầu + 1 mảng tối ở giữa $\rightarrow$ nhận diện thành "tai nhọn" hoặc "mắt").

---

## 7. Các câu hỏi "Sẽ ra sao khi...?"
1. **Sẽ ra sao khi đưa ảnh 1 kênh xám hoặc 4 kênh RGBA vào `Conv2d(3, 16, 3)`?**
   - Báo lỗi `RuntimeError: Given groups=1, weight of size [16, 3, 3, 3], expected input to have 3 channels, but got 1 (or 4) channels`. Phải dùng `v2.RGB()` trước khi đưa vào mạng.
2. **Sẽ ra sao khi bỏ `padding=1` (để mặc định `padding=0`) với `kernel_size=3`?**
   - Mỗi lần qua `Conv2d`, kích thước ảnh bị co lại **2 pixel** mỗi chiều (`224 -> 222`), làm thông tin ở rìa ảnh nhanh chóng bị mất và công thức tính `Linear` cuối bị lẻ, dễ nhầm lẫn.
3. **Sẽ ra sao khi đặt `stride=2` trong `Conv2d`?**
   - Ảnh giảm kích thước đi một nửa ngay trong `Conv2d` (thay thế một phần vai trò thu nhỏ của `MaxPool2d`, đây là cách các mạng hiện đại như ResNet hay làm).
