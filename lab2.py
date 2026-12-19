import numpy as np
import matplotlib.pyplot as plt

class VanillaRNN:
    def __init__(self, in_dim, hid_dim, out_dim):
        self.Wxh = np.random.randn(in_dim, hid_dim) * 0.1
        self.Whh = np.random.randn(hid_dim, hid_dim) * 0.1
        self.Why = np.random.randn(hid_dim, out_dim) * 0.1
        self.bh = np.zeros((1, hid_dim))
        self.by = np.zeros((1, out_dim))

    def forward(self, X):  # X: (T, in_dim)
        self.xs, self.hs = [], [np.zeros((1, self.Whh.shape[0]))]
        for t in range(len(X)):
            xt = X[t:t+1]
            ht = np.tanh(xt @ self.Wxh + self.hs[-1] @ self.Whh + self.bh)
            self.xs.append(xt); self.hs.append(ht)
        logits = self.hs[-1] @ self.Why + self.by
        e = np.exp(logits - logits.max())
        self.probs = e / e.sum()
        return self.probs

    def loss(self, y): return -np.log(self.probs[0, y] + 1e-9)

    def backward(self, y):
        dy = self.probs.copy(); dy[0, y] -= 1
        dWhy = self.hs[-1].T @ dy
        dby = dy.copy()
        dh_next = dy @ self.Why.T
        dWxh, dWhh, dbh = np.zeros_like(self.Wxh), np.zeros_like(self.Whh), np.zeros_like(self.bh)
        for t in reversed(range(len(self.xs))):
            dtanh = (1 - self.hs[t+1] ** 2) * dh_next
            dbh += dtanh
            dWxh += self.xs[t].T @ dtanh
            dWhh += self.hs[t].T @ dtanh
            dh_next = dtanh @ self.Whh.T
        return [dWxh, dWhh, dWhy, dbh, dby]

    def step(self, grads, lr=0.01):
        for p, g in zip([self.Wxh, self.Whh, self.Why, self.bh, self.by], grads):
            np.clip(g, -5, 5, out=g)
            p -= lr * g

# 1. Numerical Gradient Verification
np.random.seed(0)
rnn = VanillaRNN(4, 6, 3)
x_test, y_test = np.random.randn(5, 4), 1
rnn.forward(x_test)
dWxh = rnn.backward(y_test)[0]
num_dWxh = np.zeros_like(rnn.Wxh)
eps = 1e-5
for i in range(rnn.Wxh.shape[0]):
    for j in range(rnn.Wxh.shape[1]):
        orig = rnn.Wxh[i, j]
        rnn.Wxh[i, j] = orig + eps; rnn.forward(x_test); l1 = rnn.loss(y_test)
        rnn.Wxh[i, j] = orig - eps; rnn.forward(x_test); l2 = rnn.loss(y_test)
        rnn.Wxh[i, j] = orig
        num_dWxh[i, j] = (l1 - l2) / (2 * eps)
print("BPTT Grad Check Rel Error:", np.linalg.norm(dWxh - num_dWxh) / (np.linalg.norm(dWxh) + np.linalg.norm(num_dWxh) + 1e-12))

# 2. Spoken Digits Classification on Prepared MFCC Sequences (synthetic stand-in: replace with real MFCC .npy files)
T, n_mfcc, n_classes = 20, 13, 5
templates = np.random.randn(n_classes, T, n_mfcc) * 0.8
X_mfcc = [templates[c] + np.random.randn(T, n_mfcc) * 0.3 for c in range(n_classes) for _ in range(30)]
y_mfcc = [c for c in range(n_classes) for _ in range(30)]

clf = VanillaRNN(n_mfcc, 32, n_classes)
for ep in range(15):
    for x, y in zip(X_mfcc, y_mfcc):
        clf.forward(x)
        clf.step(clf.backward(y), lr=0.01)
acc = np.mean([clf.forward(x).argmax() == y for x, y in zip(X_mfcc, y_mfcc)])
print(f"Spoken-Digit MFCC RNN Acc: {acc:.4f}")

# 3. Visualize Hidden-State Evolution
clf.forward(X_mfcc[0])
H = np.vstack(clf.hs[1:])  # (T, hid_dim)
plt.imshow(H.T, aspect="auto", cmap="coolwarm")
plt.xlabel("Time Step"); plt.ylabel("Hidden Unit"); plt.title("RNN Hidden-State Evolution")
plt.colorbar(); plt.show()
