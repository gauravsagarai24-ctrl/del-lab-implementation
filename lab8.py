import time
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Synthetic Long-Term Memory Task (Recall first token after T steps)
def make_memory_data(n=600, T=30, V=10):
    X = torch.randint(1, V, (n, T))
    y = X[:, 0].clone()
    return X.to(device), y.to(device)

X_mem, y_mem = make_memory_data()

class SeqModel(nn.Module):
    def __init__(self, cell_type="RNN", V=10, D=16, H=32):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        cls = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[cell_type]
        self.rnn = cls(D, H, batch_first=True)
        self.fc = nn.Linear(H, V)
    def forward(self, x):
        out, _ = self.rnn(self.emb(x))
        return self.fc(out[:, -1])

for cell in ["RNN", "LSTM", "GRU"]:
    m = SeqModel(cell).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    crit = nn.CrossEntropyLoss()
    t0 = time.time()
    for _ in range(40):
        opt.zero_grad()
        loss = crit(m(X_mem), y_mem)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)
        opt.step()
    acc = (m(X_mem).argmax(1) == y_mem).float().mean().item()
    params = sum(p.numel() for p in m.parameters())
    print(f"{cell:4s} | Acc={acc:.3f} | Params={params} | Time={time.time()-t0:.2f}s")

# 2. Stacked Bidirectional Sentiment Classifier with Padding Mask
class BiSentimentRNN(nn.Module):
    def __init__(self, V, D=64, H=64, num_layers=2, cell="GRU"):
        super().__init__()
        self.emb = nn.Embedding(V, D, padding_idx=0)
        cls = nn.GRU if cell == "GRU" else nn.LSTM
        self.rnn = cls(D, H, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=0.2)
        self.fc = nn.Linear(H * 2, 2)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        out = self.rnn(packed)[1]
        h = out[0] if isinstance(out, tuple) else out  # (2*layers, B, H)
        feat = torch.cat([h[-2], h[-1]], dim=1)
        return self.fc(feat)

# Quick forward verification with padded sequences
x_pad = torch.tensor([[4, 7, 2, 0, 0], [3, 9, 1, 5, 6]]).to(device)
lens = torch.tensor([3, 5])
bi_m = BiSentimentRNN(V=100).to(device)
print("BiSentimentRNN logits shape:", bi_m(x_pad, lens).shape)
