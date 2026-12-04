class MyDataset:
    def __init__(self, data, labels):
        self.data = data      # ví dụ: danh sách đường dẫn ảnh
        self.labels = labels  # ví dụ: [0, 1, 0, ...] (0: mèo, 1: chó)

    def __len__(self):
        # Trả về tổng số mẫu dữ liệu -> dùng được hàm len(dataset)
        return len(self.data)

    def __getitem__(self, idx):
        # Trả về 1 mẫu tại vị trí idx -> dùng được dataset[idx]
        x = self.data[idx]
        y = self.labels[idx]
        return x, y

# Dùng thử:
ds = MyDataset(["meo1.jpg", "cho1.jpg", "meo2.jpg"], [0, 1, 0])

print(len(ds))   # Gọi ngầm ds.__len__() -> ra 3
print(ds[1])     # Gọi ngầm ds.__getitem__(1) -> ra ('cho1.jpg', 1)