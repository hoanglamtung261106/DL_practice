import torch
import torch.nn as nn

class MyFlatten():
    def __init__(self):
        pass

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        N, C, H, W = x.shape
        value = torch.zeros((N, C * H * W))

        for n in range(N):
            iterator = 0
            for c in range(C):
                for h in range(H):
                    for w in range(W):
                        value[n, iterator] = x[n, c, h, w]
                        iterator += 1
        
        return value

def main():
    x = torch.randint(0, 10, (1, 1, 8, 8)).float()

    my_flatten = MyFlatten()
    torch_flatten = nn.Flatten()

    out_my = my_flatten(x)
    out_pt = torch_flatten(x)

    print("Input:\n", x)
    print("MyFlatten:\n", out_my)
    print("PyTorch Flatten:\n", out_pt)
    if out_my is not None:
        print("Khớp 100%?", torch.equal(out_my, out_pt))


if __name__ == "__main__":
    main()