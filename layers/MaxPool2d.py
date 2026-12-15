import torch
import torch.nn as nn

class MyMaxPool2d:
    def __init__(self):
        pass

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        N, C, H, W = x.shape
        value = torch.zeros((N, C, H // 2, W // 2))
        for i in range(0, H, 2):
            for j in range(0, W, 2):
                cur_max = x[0, 0, i, j]
                if i + 1 < H and j + 1 < W:
                    cur_max = max(cur_max, x[0, 0, i + 1, j + 1])
                if i + 1 < H:
                    cur_max = max(cur_max, x[0, 0, i + 1, j])
                if j + 1 < W:
                    cur_max = max(cur_max, x[0, 0, i, j + 1])
                value[0, 0, i // 2, j // 2] = cur_max
        return value

def main():
    x = torch.randint(0, 10, (1, 1, 8, 8)).float()

    my_maxpool2d = MyMaxPool2d()
    pytorch_maxpool2d = nn.MaxPool2d(2)

    out_my = my_maxpool2d(x)
    out_pt = pytorch_maxpool2d(x)

    print("Input:\n", x)
    print("MyMaxPool2d:\n", out_my)
    print("PyTorch MaxPool2d:\n", out_pt)
    if out_my is not None:
        print("Khớp 100%?", torch.equal(out_my, out_pt))


if __name__ == "__main__":
    main()






