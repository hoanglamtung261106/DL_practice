import torch
import torch.nn as nn

class MyCrossEntropyLoss:
    def __call__(self, logits, targets):
        return self.forward(logits, targets)

    def forward(self, logits, targets):
        # TODO 1: Tính Softmax cho logits theo dim=1
        # probs = ...
        probs = torch.softmax(logits, dim=1)

        # TODO 2: Lấy xác suất tại đúng vị trí nhãn thật targets cho từng mẫu trong batch
        # (Gợi ý: probs[range(len(targets)), targets])
        probs = probs[range(len(targets)), targets]

        # TODO 3: Tính trung bình của -torch.log(...)
        return -torch.log(probs).mean()
        
def main():
    logits = torch.tensor([[1.0, 2.0, 3.0], [2.0, 0.0, 1.0]])
    targets = torch.tensor([2, 0])

    my_loss_fn = MyCrossEntropyLoss()
    torch_loss_fn = nn.CrossEntropyLoss()

    out_my = my_loss_fn(logits, targets)
    out_pt = torch_loss_fn(logits, targets)

    print("MyCrossEntropyLoss:", out_my.item())
    print("PyTorch CrossEntropyLoss:", out_pt.item())
    print("Khớp 100%?", torch.allclose(out_my, out_pt, atol=1e-5))

if __name__ == "__main__":
    main()