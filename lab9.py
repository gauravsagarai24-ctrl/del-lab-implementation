import math, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Core Transformer Components from Scratch
def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    attn = F.softmax(scores, dim=-1)
    return attn @ V, attn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, heads):
        super().__init__()
        self.h, self.d_k = heads, d_model // heads
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)
        self.last_attn = None

    def forward(self, x, mask=None):
        B, S, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [t.view(B, S, self.h, self.d_k).transpose(1, 2) for t in (q, k, v)]
        ctx, attn = scaled_dot_product_attention(q, k, v, mask)
        self.last_attn = attn.detach().cpu()
        return self.out(ctx.transpose(1, 2).contiguous().view(B, S, D))

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:, :x.size(1)]

class EncoderBlock(nn.Module):
    def __init__(self, d_model, heads, pre_ln=False):
        super().__init__()
        self.pre_ln = pre_ln  # Student extension: Pre-LN vs Post-LN
        self.mha = MultiHeadAttention(d_model, heads)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model*2), nn.GELU(), nn.Linear(d_model*2, d_model))
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        if self.pre_ln:
            x = x + self.mha(self.n1(x), mask)
            return x + self.ffn(self.n2(x))
        x = self.n1(x + self.mha(x, mask))
        return self.n2(x + self.ffn(x))

class CompactViT(nn.Module):
    def __init__(self, d_model=64, heads=4, layers=2, pre_ln=False):
        super().__init__()
        self.proj = nn.Linear(49, d_model)
        self.pe = PositionalEncoding(d_model, 16)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, heads, pre_ln) for _ in range(layers)])
        self.fc = nn.Linear(d_model, 10)

    def forward(self, x, mask=None):
        B = x.size(0)
        patches = x.unfold(2, 7, 7).unfold(3, 7, 7).contiguous().view(B, 16, 49)
        h = self.pe(self.proj(patches))
        for blk in self.blocks: h = blk(h, mask)
        return self.fc(h.mean(dim=1))

# CNN Baseline for comparison
class CNNBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64*7*7, 10)
        )
    def forward(self, x): return self.net(x)

# 2. Train & Benchmark
tf = transforms.ToTensor()
tr_ld = DataLoader(Subset(datasets.FashionMNIST("./data", train=True, download=True, transform=tf), range(4000)), batch_size=64, shuffle=True)
te_ld = DataLoader(Subset(datasets.FashionMNIST("./data", train=False, download=True, transform=tf), range(1000)), batch_size=128)

def benchmark(name, model, epochs=5):
    model = model.to(device)
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    crit = nn.CrossEntropyLoss()
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
    elapsed = time.time() - t0
    mem_mb = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in te_ld:
            preds.extend(model(xb.to(device)).argmax(1).cpu().tolist())
            trues.extend(yb.tolist())
    acc = sum(p == t for p, t in zip(preds, trues)) / len(trues)
    f1 = f1_score(trues, preds, average="macro")
    params = sum(p.numel() for p in model.parameters())
    print(f"{name:22s} | Acc={acc:.4f} | Macro-F1={f1:.4f} | Params={params:6d} | Time={elapsed:.2f}s | GPU={mem_mb:.1f}MB")
    return model

benchmark("CNN Baseline", CNNBaseline())
benchmark("Transformer (Post-LN)", CompactViT(pre_ln=False))
vit_ext = benchmark("Transformer (Pre-LN)", CompactViT(pre_ln=True))

# 3. Visualize Attention Map (Layer 0, Head 0)
attn_map = vit_ext.blocks[0].mha.last_attn[0, 0]  # (16, 16)
plt.imshow(attn_map, cmap="viridis")
plt.title("Self-Attention Weights (Layer 0, Head 0)")
plt.xlabel("Key Patch"); plt.ylabel("Query Patch"); plt.colorbar(); plt.show()
