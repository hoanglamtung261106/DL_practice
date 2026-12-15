import torch
import torch.nn as nn

class MyLinear():
    def __init__(self, in_features, out_features):
        self.weight = torch.randn(out_features, in_features)
        self.bias = torch.zeros(out_features)

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        return x @ self.weight.T + self.bias

def main():
    x = torch.randint(0, 10, (2, 8)).float()

    my_linear = MyLinear(8, 4)
    torch_linear = nn.Linear(8, 4)

    my_linear.weight = torch_linear.weight.data
    my_linear.bias = torch_linear.bias.data

    out_my = my_linear(x)
    out_pt = torch_linear(x)

    print("Input:\n", x)
    print("MyLinear:\n", out_my)
    print("PyTorch Linear:\n", out_pt)
    if out_my is not None:
        print("Khớp 100%?", torch.allclose(out_my, out_pt, atol=1e-5))


if __name__ == "__main__":
    main()


