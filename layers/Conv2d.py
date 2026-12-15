import torch
import torch.nn as nn


class MyConv2d:
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        self.weight = torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        self.bias = torch.zeros(out_channels)

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        N, C, H, W = x.shape
        p = self.padding
        k = self.kernel_size
        s = self.stride

        # 1. Đệm viền 0 nếu padding > 0
        if p > 0:
            x_pad = torch.zeros((N, C, H + 2 * p, W + 2 * p))
            x_pad[:, :, p : p + H, p : p + W] = x
        else:
            x_pad = x

        # 2. Tính kích thước đầu ra
        H_out = (H + 2 * p - k) // s + 1
        W_out = (W + 2 * p - k) // s + 1

        # 3. Tạo Tensor đầu ra
        out = torch.zeros((N, self.out_channels, H_out, W_out))

        # 4. Trượt bộ lọc qua từng vị trí
        for n in range(N):
            for c_out in range(self.out_channels):
                for i in range(H_out):
                    for j in range(W_out):
                        h_start = i * s
                        w_start = j * s
                        region = x_pad[n, :, h_start : h_start + k, w_start : w_start + k]
                        out[n, c_out, i, j] = (region * self.weight[c_out]).sum() + self.bias[c_out]

        return out


def main():
    x = torch.randint(0, 10, (1, 3, 6, 6)).float()

    my_conv = MyConv2d(in_channels=3, out_channels=2, kernel_size=3, stride=1, padding=1)
    torch_conv = nn.Conv2d(in_channels=3, out_channels=2, kernel_size=3, stride=1, padding=1)

    # Đồng bộ trọng số để kiểm tra kết quả
    my_conv.weight = torch_conv.weight.data
    my_conv.bias = torch_conv.bias.data

    out_my = my_conv(x)
    out_pt = torch_conv(x)

    print("MyConv2d shape:", None if out_my is None else out_my.shape)
    print("PyTorch Conv2d shape:", out_pt.shape)
    if out_my is not None:
        print("Khớp 100%?", torch.allclose(out_my, out_pt, atol=1e-5))


if __name__ == "__main__":
    main()
