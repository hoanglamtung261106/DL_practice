import torch


class MyAdam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.t = 0  # Đếm số bước đã cập nhật

        # Lưu trung bình động bậc 1 (momentum) và bậc 2 (vận tốc bình phương gradient) cho từng tham số
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def step(self):
        self.t += 1
        with torch.no_grad():
            for i, p in enumerate(self.params):
                if p.grad is None:
                    continue
                g = p.grad
                
                self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
                self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g ** 2)

                m_hat = self.m[i] / (1 - self.beta1 ** self.t)
                v_hat = self.v[i] / (1 - self.beta2 ** self.t)

                p -= self.lr * m_hat / (torch.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()


def main():
    w_my = torch.tensor([2.0, -3.0], requires_grad=True)
    w_pt = torch.tensor([2.0, -3.0], requires_grad=True)

    opt_my = MyAdam([w_my], lr=0.1)
    opt_pt = torch.optim.Adam([w_pt], lr=0.1)

    for _ in range(3):
        opt_my.zero_grad()
        opt_pt.zero_grad()
        (w_my ** 2).sum().backward()
        (w_pt ** 2).sum().backward()
        opt_my.step()
        opt_pt.step()

    print("MyAdam:", w_my.data)
    print("PyTorch Adam:", w_pt.data)
    print("Khớp 100%?", torch.allclose(w_my, w_pt, atol=1e-5))


if __name__ == "__main__":
    main()
