import torch
import torch.nn as nn

class MyBatchNorm2d():
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        self.gamma = torch.ones(num_features)
        self.beta = torch.zeros(num_features)
        self.running_mean = torch.zeros(num_features)
        self.running_var = torch.ones(num_features)

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x, training=True):
        if training:
            mean = x.mean(dim=(0, 2, 3))
            var = x.var(dim=(0, 2, 3), unbiased=False)

            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
            
        else:
            mean = self.running_mean
            var = self.running_var

        mean = mean.view(1, -1, 1, 1)
        var = var.view(1, -1, 1, 1)
        gamma = self.gamma.view(1, -1, 1, 1)
        beta = self.beta.view(1, -1, 1, 1)

        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return gamma * x_hat + beta
    

def main():
    x = torch.randint(0, 10, (1, 1, 8, 8)).float()

    my_batchnorm2d = MyBatchNorm2d(1)
    torch_batchnorm2d = nn.BatchNorm2d(1)

    out_my = my_batchnorm2d(x)
    out_pt = torch_batchnorm2d(x)

    print("Input:\n", x)
    print("MyBatchNorm2d:\n", out_my)
    print("PyTorch BatchNorm2d:\n", out_pt)
    if out_my is not None:
        print("Khớp 100%?", torch.allclose(out_my, out_pt))


if __name__ == "__main__":
    main()