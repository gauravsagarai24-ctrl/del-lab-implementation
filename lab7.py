import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tr_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(), transforms.Normalize((0.5,)*3, (0.5,)*3)
])
te_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,)*3, (0.5,)*3)])
tr_ds = Subset(datasets.CIFAR10("./data", train=True, download=True, transform=tr_tf), range(3000))
te_ds = Subset(datasets.CIFAR10("./data", train=False, download=True, transform=te_tf), range(500))
tr_ld, te_ld = DataLoader(tr_ds, batch_size=64, shuffle=True), DataLoader(te_ds, batch_size=64)

# 1. Plain vs Residual CNN with BatchNorm
class ResBlock(nn.Module):
    def __init__(self, ch, use_res=True):
        super().__init__()
        self.use_res = use_res
        self.conv = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch)
        )
    def forward(self, x):
        out = self.conv(x)
        return F.relu(out + x) if self.use_res else F.relu(out)

class SmallResNet(nn.Module):
    def __init__(self, use_res=True):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
        self.b1 = ResBlock(32, use_res)
        self.b2 = ResBlock(32, use_res)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10))
    def forward(self, x): return self.head(self.b2(self.b1(self.stem(x))))

def run_train(model, epochs=5, lr=1e-3):
    model = model.to(device)
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
    model.eval()
    return sum((model(xb.to(device)).argmax(1) == yb.to(device)).sum().item() for xb, yb in te_ld) / len(te_ds)

print("Plain CNN Acc:", run_train(SmallResNet(use_res=False)))
res_model = SmallResNet(use_res=True)
print("Residual CNN Acc:", run_train(res_model))

# 2. Pretrained MobileNetV2: Frozen vs Partial Fine-Tuning
def get_mobilenet(unfreeze_last=False):
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    for p in m.parameters(): p.requires_grad = False
    if unfreeze_last:
        for p in m.features[-3:].parameters(): p.requires_grad = True
    m.classifier[1] = nn.Linear(m.last_channel, 10)
    return m

print("Frozen MobileNetV2 Acc:", run_train(get_mobilenet(False), epochs=3))
print("Partial Fine-Tune MobileNetV2 Acc:", run_train(get_mobilenet(True), epochs=3, lr=3e-4))

# 3. Feature Map & Grad-CAM Visualization
acts, grads = [], []
target_layer = res_model.b2
target_layer.register_forward_hook(lambda m, i, o: acts.append(o))
target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))

img, label = te_ds[0]
inp = img.unsqueeze(0).to(device)
res_model.eval()
out = res_model(inp)
res_model.zero_grad()
out[0, out.argmax(1)].backward()

fmap = acts[0][0].detach().cpu()
weights = grads[0][0].mean(dim=(1, 2)).detach().cpu()
cam = F.relu((weights[:, None, None] * fmap).sum(0)).numpy()
cam = (cam - cam.min()) / (cam.max() + 1e-8)

fig, ax = plt.subplots(1, 3, figsize=(9, 3))
ax[0].imshow((img.permute(1,2,0).numpy() * 0.5 + 0.5).clip(0, 1)); ax[0].set_title("Input")
ax[1].imshow(fmap[0], cmap="viridis"); ax[1].set_title("Feature Map #0")
ax[2].imshow(cam, cmap="jet"); ax[2].set_title("Grad-CAM")
plt.tight_layout(); plt.show()
