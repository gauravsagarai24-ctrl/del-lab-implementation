import numpy as np
from torchvision import datasets

# 1. Single-Layer Perceptron on XOR
class Perceptron:
    def __init__(self, lr=0.1, epochs=100):
        self.lr, self.epochs = lr, epochs

    def fit(self, X, y):
        self.w = np.zeros(X.shape[1])
        self.b = 0.0
        for _ in range(self.epochs):
            for xi, yi in zip(X, y):
                pred = 1 if (np.dot(xi, self.w) + self.b) >= 0 else 0
                err = yi - pred
                self.w += self.lr * err * xi
                self.b += self.lr * err

    def predict(self, X):
        return (X @ self.w + self.b >= 0).astype(int)

X_xor = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
y_xor = np.array([0,1,1,0])
p = Perceptron()
p.fit(X_xor, y_xor)
print("Perceptron XOR preds:", p.predict(X_xor), "Acc:", (p.predict(X_xor) == y_xor).mean())

# 2. NumPy MLP with Configurable Init & Activations
class MLP:
    def __init__(self, dims, init="he", output="softmax"):
        self.output = output
        self.W, self.b = [], []
        for i in range(len(dims) - 1):
            n_in, n_out = dims[i], dims[i+1]
            if init == "zero": W = np.zeros((n_in, n_out))
            elif init == "random": W = np.random.randn(n_in, n_out) * 0.5
            elif init == "xavier": W = np.random.randn(n_in, n_out) * np.sqrt(1.0 / n_in)
            elif init == "he": W = np.random.randn(n_in, n_out) * np.sqrt(2.0 / n_in)
            self.W.append(W)
            self.b.append(np.zeros((1, n_out)))

    def _relu(self, z): return np.maximum(0, z)
    def _d_relu(self, z): return (z > 0).astype(float)
    def _sigmoid(self, z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    def _softmax(self, z):
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def forward(self, X):
        self.A, self.Z = [X], []
        for i in range(len(self.W) - 1):
            z = self.A[-1] @ self.W[i] + self.b[i]
            self.Z.append(z); self.A.append(self._relu(z))
        z = self.A[-1] @ self.W[-1] + self.b[-1]
        self.Z.append(z)
        out = self._sigmoid(z) if self.output == "sigmoid" else self._softmax(z)
        self.A.append(out)
        return out

    def loss(self, y_pred, y_true):
        eps = 1e-9
        if self.output == "sigmoid":
            return -np.mean(y_true * np.log(y_pred + eps) + (1 - y_true) * np.log(1 - y_pred + eps))
        return -np.mean(np.log(y_pred[np.arange(len(y_true)), y_true] + eps))

    def backward(self, y_true):
        m = len(y_true)
        dW, db = [None]*len(self.W), [None]*len(self.b)
        if self.output == "sigmoid":
            dz = (self.A[-1] - y_true) / m
        else:
            dz = self.A[-1].copy()
            dz[np.arange(m), y_true] -= 1
            dz /= m
        for i in reversed(range(len(self.W))):
            dW[i] = self.A[i].T @ dz
            db[i] = dz.sum(axis=0, keepdims=True)
            if i > 0:
                dz = (dz @ self.W[i].T) * self._d_relu(self.Z[i-1])
        return dW, db

    def step(self, dW, db, lr=0.1):
        for i in range(len(self.W)):
            self.W[i] -= lr * dW[i]
            self.b[i] -= lr * db[i]

# Solve XOR
np.random.seed(0)
mlp_xor = MLP([2, 8, 1], init="he", output="sigmoid")
for _ in range(2000):
    out = mlp_xor.forward(X_xor)
    dW, db = mlp_xor.backward(y_xor.reshape(-1, 1))
    mlp_xor.step(dW, db, lr=0.1)
print("MLP XOR preds:", (mlp_xor.forward(X_xor) > 0.5).astype(int).ravel())

# Numerical Gradient Check
def grad_check(net, X, y, eps=1e-5):
    net.forward(X)
    dW, _ = net.backward(y)
    num_dW = np.zeros_like(net.W[0])
    for i in range(net.W[0].shape[0]):
        for j in range(net.W[0].shape[1]):
            orig = net.W[0][i, j]
            net.W[0][i, j] = orig + eps
            l1 = net.loss(net.forward(X), y)
            net.W[0][i, j] = orig - eps
            l2 = net.loss(net.forward(X), y)
            net.W[0][i, j] = orig
            num_dW[i, j] = (l1 - l2) / (2 * eps)
    rel_err = np.linalg.norm(dW[0] - num_dW) / (np.linalg.norm(dW[0]) + np.linalg.norm(num_dW) + 1e-12)
    print(f"Gradient check relative error: {rel_err:.2e}")

grad_check(MLP([2, 4, 1], init="xavier", output="sigmoid"), X_xor, y_xor.reshape(-1, 1))

# Fashion-MNIST Subset & Init Comparison
fmnist = datasets.FashionMNIST("./data", train=True, download=True)
X_tr = fmnist.data[:3000].numpy().reshape(-1, 784) / 255.0
y_tr = fmnist.targets[:3000].numpy()
X_va = fmnist.data[3000:4000].numpy().reshape(-1, 784) / 255.0
y_va = fmnist.targets[3000:4000].numpy()

for init in ["zero", "random", "xavier", "he"]:
    np.random.seed(42)
    net = MLP([784, 128, 64, 10], init=init, output="softmax")
    for ep in range(10):
        for i in range(0, len(X_tr), 64):
            net.forward(X_tr[i:i+64])
            dW, db = net.backward(y_tr[i:i+64])
            net.step(dW, db, lr=0.1)
    acc = (net.forward(X_va).argmax(1) == y_va).mean()
    print(f"Init={init:6s} | Val Acc={acc:.4f}")
