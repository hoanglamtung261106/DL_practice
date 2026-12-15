import torch
from torch import nn


class MyReLU:
    def __init__(self):
        # ReLU không có tham số học được
        pass

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        x = x.clone()
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                if x[i, j] < 0:
                    x[i, j] = 0
        return x


def main():
    x = torch.tensor([[-2.0, 0.0, 3.5], [1.2, -0.5, 4.0]])

    my_relu = MyReLU()
    pytorch_relu = nn.ReLU()

    out_my = my_relu(x)
    out_pt = pytorch_relu(x)

    print("Input:\n", x)
    print("MyReLU:\n", out_my)
    print("PyTorch ReLU:\n", out_pt)
    if out_my is not None:
        print("Khớp 100%?", torch.equal(out_my, out_pt))


if __name__ == "__main__":
    main()
