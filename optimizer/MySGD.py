import torch
import torch.nn as nn

class MySGD:
    def __init__(self, params, lr=1e-3, momentum=0.0):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.v = [torch.zeros_like(p) for p in self.params]

    def step(self):
        with torch.no_grad():
            for i, p in enumerate(self.params):
                if p.grad is None:
                    continue
                if self.momentum != 0:
                    self.v[i] = self.momentum * self.v[i] + p.grad
                    p -= self.lr * self.v[i]
                else:
                    p -= self.lr * p.grad


    def zero_grad(self):
        # TODO: Duyệt từng p trong self.params: nếu p.grad is not None thì gọi p.grad.zero_()
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()
        return self.params



def main():
    w_my = torch.tensor([2.0, -3.0], requires_grad=True)
    w_pt = torch.tensor([2.0, -3.0], requires_grad=True)

    opt_my = MySGD([w_my], lr=0.1, momentum=0.9)
    opt_pt = torch.optim.SGD([w_pt], lr=0.1, momentum=0.9)

    for _ in range(3):
        opt_my.zero_grad()
        opt_pt.zero_grad()
        (w_my ** 2).sum().backward()
        (w_pt ** 2).sum().backward()
        opt_my.step()
        opt_pt.step()

    print("MySGD:", w_my.data)
    print("PyTorch SGD:", w_pt.data)
    print("Khớp 100%?", torch.allclose(w_my, w_pt, atol=1e-5))


if __name__ == "__main__":
    main()
