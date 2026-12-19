import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_dataset
from collections import Counter
import re

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load & tokenize AG News subset
ds = load_dataset("fancyzhx/ag_news")
tokenize = lambda s: re.findall(r"[a-z]+", s.lower())

counter = Counter()
for x in ds["train"].select(range(4000)):
    counter.update(tokenize(x["text"]))
vocab = {"<pad>": 0, "<unk>": 1, **{w: i + 2 for i, (w, _) in enumerate(counter.most_common(5000))}}

def encode(split, n, max_len=64):
    X, y = [], []
    for row in ds[split].select(range(n)):
        ids = [vocab.get(t, 1) for t in tokenize(row["text"])[:max_len]]
        ids += [0] * (max_len - len(ids))
        X.append(ids)
        y.append(row["label"])
    return TensorDataset(torch.tensor(X), torch.tensor(y))

tr_ld = DataLoader(encode("train", 4000), batch_size=64, shuffle=True)
te_ld = DataLoader(encode("test", 1000), batch_size=128)

# 1. Mean-Pooled Embedding Baseline
class MeanPoolBaseline(nn.Module):
    def __init__(self, V, D=64, C=4):
        super().__init__()
        self.emb = nn.Embedding(V, D, padding_idx=0)
        self.fc = nn.Linear(D, C)

    def forward(self, x):
        return self.fc(self.emb(x).mean(dim=1))

# 2. Multi-Kernel 1D CNN (with optional Gated Convolution extension)
class TextCNN(nn.Module):
    def __init__(self, V, D=64, C=4, kernels=(3, 4, 5), num_filters=64, gated=False):
        super().__init__()
        self.gated = gated
        self.emb = nn.Embedding(V, D, padding_idx=0)
        out_ch = num_filters * 2 if gated else num_filters
        self.convs = nn.ModuleList([nn.Conv1d(D, out_ch, k) for k in kernels])
        self.fc = nn.Linear(num_filters * len(kernels), C)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)  # (B, D, L)
        feats = []
        for conv in self.convs:
            h = conv(e)
            if self.gated:
                a, b = h.chunk(2, dim=1)
                h = a * torch.sigmoid(b)
            else:
                h = F.relu(h)
            feats.append(h.max(dim=2).values)
        return self.fc(torch.cat(feats, dim=1))

def evaluate_model(model, epochs=5):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
    model.eval()
    correct = 0
    with torch.no_grad():
        for xb, yb in te_ld:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(1) == yb).sum().item()
    return correct / 1000

print("Mean-Pool Baseline Acc:", evaluate_model(MeanPoolBaseline(len(vocab))))
print("TextCNN (Standard) Acc:", evaluate_model(TextCNN(len(vocab), gated=False)))
print("TextCNN (Gated Conv Extension) Acc:", evaluate_model(TextCNN(len(vocab), gated=True)))
