import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Batch, Stochastic, Mini-Batch GD on Synthetic Regression
torch.manual_seed(0)
X_syn = torch.randn(500, 5)
y_syn = X_syn @ torch.tensor([2.0, -1.0, 0.5, 3.0, -2.0]) + 0.1 * torch.randn(500)

for name, bs in [("Batch GD", 500), ("SGD", 1), ("Mini-Batch GD", 32)]:
    w = torch.zeros(5, requires_grad=True)
    loader = DataLoader(TensorDataset(X_syn, y_syn), batch_size=bs, shuffle=True)
    for _ in range(10):
        for xb, yb in loader:
            loss = ((xb @ w - yb) ** 2).mean()
            loss.backward()
            with torch.no_grad():
                w -= 0.01 * w.grad
                w.grad.zero_()
    print(f"{name:14s} final MSE: {((X_syn @ w - y_syn)**2).mean().item():.4f}")

# 2. Fashion-MNIST Subset (Plain vs Residual MLP, Optimizers, Regularization, Early Stopping)
aug_tf = transforms.Compose([transforms.RandomAffine(10, translate=(0.1, 0.1)), transforms.ToTensor()])
base_tf = transforms.ToTensor()

train_ds = Subset(datasets.FashionMNIST("./data", train=True, download=True, transform=aug_tf), range(4000))
val_ds = Subset(datasets.FashionMNIST("./data", train=False, download=True, transform=base_tf), range(1000))
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=128)

class PlainMLP(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 10)
        )
    def forward(self, x): return self.net(x)

class ResidualMLP(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU())
        self.block = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 256))
        self.act = nn.ReLU()
        self.head = nn.Linear(256, 10)
    def forward(self, x):
        h = self.inp(x)
        h = self.act(h + self.block(h))
        return self.head(h)

def train_eval(model, opt_name="adam", lr=1e-3, wd=0.0, use_sched=False, epochs=15, patience=4):
    model = model.to(device)
    if opt_name == "sgd_mom": opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    else: opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if use_sched else None
    crit = nn.CrossEntropyLoss()
    best_acc, wait = 0.0, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
        if sched: sched.step()
        model.eval()
        correct = sum((model(xb.to(device)).argmax(1) == yb.to(device)).sum().item() for xb, yb in val_loader)
        acc = correct / len(val_ds)
        if acc > best_acc: best_acc, wait = acc, 0
        else:
            wait += 1
            if wait >= patience: break
    return best_acc

print("Plain MLP (SGD+Mom, const LR):", train_eval(PlainMLP(0.0), "sgd_mom", 0.05, 0.0, False))
print("Plain MLP (Adam, sched LR, L2+Drop):", train_eval(PlainMLP(0.3), "adam", 1e-3, 1e-4, True))
print("Residual MLP (Adam, sched LR, L2+Drop):", train_eval(ResidualMLP(0.3), "adam", 1e-3, 1e-4, True))
