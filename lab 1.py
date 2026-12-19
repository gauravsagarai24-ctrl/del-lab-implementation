import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf

class Activations:
    @staticmethod
    def sigmoid(z): return 1 / (1 + np.exp(-z))
    @staticmethod
    def d_sigmoid(z): s = Activations.sigmoid(z); return s * (1 - s)

    @staticmethod
    def tanh(z): return np.tanh(z)
    @staticmethod
    def d_tanh(z): return 1 - np.tanh(z) ** 2

    @staticmethod
    def relu(z): return np.maximum(0, z)
    @staticmethod
    def d_relu(z): return (z > 0).astype(float)

    @staticmethod
    def leaky_relu(z, alpha=0.01): return np.where(z > 0, z, alpha * z)
    @staticmethod
    def d_leaky_relu(z, alpha=0.01): return np.where(z > 0, 1.0, alpha)

    @staticmethod
    def gelu(z): return 0.5 * z * (1 + erf(z / np.sqrt(2)))
    @staticmethod
    def d_gelu(z):
        cdf = 0.5 * (1 + erf(z / np.sqrt(2)))
        pdf = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
        return cdf + z * pdf

    @staticmethod
    def silu(z): return z * Activations.sigmoid(z)
    @staticmethod
    def d_silu(z):
        s = Activations.sigmoid(z)
        return s + z * s * (1 - s)

class Neuron:
    def __init__(self, weights, bias, activation="relu"):
        self.w = np.array(weights, dtype=float)
        self.b = float(bias)
        self.act = getattr(Activations, activation)

    def forward(self, x):
        return self.act(np.dot(x, self.w) + self.b)

# Demo neuron
n = Neuron([0.5, -0.3, 0.8], 0.1, activation="silu")
print("Neuron output:", n.forward(np.array([1.0, 2.0, -1.0])))

# Visualize activations and derivatives
z = np.linspace(-5, 5, 400)
funcs = [
    ("Sigmoid", Activations.sigmoid, Activations.d_sigmoid),
    ("Tanh", Activations.tanh, Activations.d_tanh),
    ("ReLU", Activations.relu, Activations.d_relu),
    ("Leaky ReLU", Activations.leaky_relu, Activations.d_leaky_relu),
    ("GELU", Activations.gelu, Activations.d_gelu),
    ("SiLU", Activations.silu, Activations.d_silu),
]

fig, axes = plt.subplots(2, 3, figsize=(12, 6))
for ax, (name, f, df) in zip(axes.flat, funcs):
    ax.plot(z, f(z), label=name)
    ax.plot(z, df(z), "--", label=f"{name}'")
    ax.set_title(name)
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.show()

# Gradient flow across 20 layers
np.random.seed(42)
layers, dim = 20, 64
x = np.random.randn(100, dim)
plt.figure(figsize=(8, 4))
for name, f, df in funcs:
    h, grads = x.copy(), []
    weights = [np.random.randn(dim, dim) * np.sqrt(1.0 / dim) for _ in range(layers)]
    zs = []
    for W in weights:
        z_l = h @ W
        zs.append(z_l)
        h = f(z_l)
    g = np.ones_like(h)
    for W, z_l in zip(reversed(weights), reversed(zs)):
        g = (g * df(z_l)) @ W.T
        grads.append(np.linalg.norm(g))
    plt.semilogy(range(1, layers + 1), grads[::-1], label=name)
plt.xlabel("Layer"); plt.ylabel("Gradient Norm (log)"); plt.title("Gradient Flow")
plt.legend(); plt.grid(True); plt.show()
