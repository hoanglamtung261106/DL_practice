import torch
import torch.nn as nn

class MyDropout():
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, x, training):
        return self.forward(x, training=training)
    
    def forward(self, x, training=True):
        if not training or self.p == 0:
            return x
        
        mask = (torch.rand_like(x) >= self.p).float()
        return (x * mask) / (1 - self.p)

def main():
    x = torch.randint(0, 10, (1, 1, 8, 8)).float()

    my_dropout = MyDropout()
    torch_dropout = nn.Dropout(0.5)

    out_my = my_dropout(x)
    out_pt = torch_dropout(x)

    print("Input:\n", x)
    print("MyDropout:\n", out_my)
    print("PyTorch Dropout:\n", out_pt)
    if out_my is not None:
        print("Khớp 100%?", torch.equal(out_my, out_pt))


if __name__ == "__main__":
    main()
