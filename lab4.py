import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tf = transforms.ToTensor()
tr_ds = Subset(datasets.FashionMNIST("./data", train=True, download=True, transform=tf), range(4000))
te_ds = Subset(datasets.FashionMNIST("./data", train=False, download=True, transform=tf), range(1000))
tr_ld, te_ld = DataLoader(tr_ds, batch_size=64, shuffle=True), DataLoader(te_ds, batch_size=128)

def img_to_patches(x, p=7):  # (B, 1, 28, 28) -> (B, 16, 49)
    B = x.size(0)
    return x.unfold(2, p, p).unfold(3, p, p).contiguous().view(B, -1, p * p)

class GRUClassifier(nn.Module):
    def __init__(self, patch_dim=49, H=128, mode="last"):
        super().__init__()
        self.mode = mode
        self.gru = nn.GRU(patch_dim, H, batch_first=True, bidirectional=True)
        D = H * 2
        if mode == "attn":
            self.att = nn.Linear(D, 1)
        elif mode == "gated_attn":
            self.att_v = nn.Linear(D, 64)
            self.att_u = nn.Linear(D, 64)
            self.att_w = nn.Linear(64, 1)
        self.fc = nn.Linear(D, 10)

    def forward(self, x):
        h, _ = self.gru(img_to_patches(x))  # (B, S, D)
        if self.mode == "last":
            pooled = h[:, -1]
        elif self.mode == "attn":
            w = F.softmax(self.att(h), dim=1)
            pooled = (h * w).sum(dim=1)
        elif self.mode == "gated_attn":
            scores = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h)))
            w = F.softmax(scores, dim=1)
            pooled = (h * w).sum(dim=1)
        return self.fc(pooled)

for mode in ["last", "attn", "gated_attn"]:
    m = GRUClassifier(mode=mode).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    crit = nn.CrossEntropyLoss()
    for _ in range(5):
        m.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); crit(m(xb), yb).backward(); opt.step()
    m.eval()
    acc = sum((m(xb.to(device)).argmax(1) == yb.to(device)).sum().item() for xb, yb in te_ld) / len(te_ds)
    print(f"GRU mode={mode:10s} | Val Acc={acc:.4f}")
