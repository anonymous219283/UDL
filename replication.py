# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# %%
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 4)
        self.conv2 = nn.Conv2d(32, 32, 4)
        self.drop1 = nn.Dropout(0.25)
        self.fc1 = nn.Linear(11*11*32, 128)
        self.fc2 = nn.Linear(128, 10)
        self.drop2 = nn.Dropout(0.5)
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.drop1(x)
        x = x.view(-1, 11*11*32)
        x = F.relu(self.fc1(x))
        x = self.drop2(x)
        return self.fc2(x)

# %%
def train_epoch(model, x, y, opt, bs, dev):
    ds = TensorDataset(torch.FloatTensor(x), torch.LongTensor(y))
    dl = DataLoader(ds, batch_size=bs, shuffle=True)
    model.train()
    for xb, yb in dl:
        xb, yb = xb.to(dev), yb.to(dev)
        opt.zero_grad()
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        opt.step()

def train_model(x, y, xval, yval, epochs=50, lr=0.001, bs=128, dev='cuda'):
    wd = 0.25 / float(len(x))
    model = CNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        train_epoch(model, x, y, opt, bs, dev)
    return model

# %%
def mc_preds(model, x, t=100, dev='cuda'):
    model.train()
    xt = torch.FloatTensor(x).to(dev)
    probs = []
    with torch.no_grad():
        for _ in range(t):
            logits = model(xt)
            probs.append(F.softmax(logits, dim=1).cpu().numpy())
    return np.stack(probs)

def det_preds(model, x, dev='cuda'):
    model.eval()
    xt = torch.FloatTensor(x).to(dev)
    with torch.no_grad():
        logits = model(xt)
        return F.softmax(logits, dim=1).cpu().numpy()

def evaluate(model, x, y, dev='cuda'):
    model.eval()
    xt = torch.FloatTensor(x).to(dev)
    with torch.no_grad():
        logits = model(xt)
        preds = logits.argmax(dim=1).cpu().numpy()
    return (preds == y).mean()

# %%
from scipy.stats import mode

def bald(probs):
    pc = probs.mean(axis=0)
    h = -(pc * np.log(pc + 1e-10)).sum(axis=1)
    eh = -(probs * np.log(probs + 1e-10)).sum(axis=2).mean(axis=0)
    return h - eh

def var_ratio(probs):
    preds = np.argmax(probs, axis=2)
    res = mode(preds, axis=0, keepdims=False)
    cnt = res.count.flatten()
    return 1.0 - cnt / probs.shape[0]

def max_entropy(probs):
    pc = probs.mean(axis=0)
    return -(pc * np.log(pc + 1e-10)).sum(axis=1)

def mean_std(probs):
    t, n, c = probs.shape
    all_scores = np.zeros((n, c))
    for d in range(t):
        all_scores = np.append(all_scores, probs[d], axis=1)
    all_std = np.zeros((n, c))
    scores = np.zeros((n,))
    for i in range(n):
        for cc in range(c):
            l = np.array([0])
            l = np.append(l, all_scores[i, cc + c])
            all_std[i, cc] = np.std(l[1:])
        scores[i] = np.sum(all_std[i, :])
    return scores

# %%
def acquire(model, xpool, nacq, strat, bayesian, dev, debug=False):
    if strat == 'random':
        return np.random.choice(len(xpool), nacq, replace=False)
    
    nsub = min(2000, len(xpool))
    subidx = np.random.choice(len(xpool), nsub, replace=False)
    xsub = xpool[subidx]
    
    if bayesian:
        probs = mc_preds(model, xsub, t=100, dev=dev)
    else:
        prob = det_preds(model, xsub, dev=dev)
        probs = np.expand_dims(prob, 0)
    
    if strat == 'bald':
        scores = bald(probs)
    elif strat == 'var_ratio':
        scores = var_ratio(probs)
    elif strat == 'max_entropy':
        scores = max_entropy(probs)
    elif strat == 'mean_std':
        scores = mean_std(probs)
    
    topk = np.argsort(-scores)[:nacq]
    return subidx[topk]

# %%
def al_loop(xtrain, ytrain, xval, yval, xtest, ytest, strat, bayesian, dev, seed, debug_rounds=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    init = []
    for c in range(10):
        idx = np.where(ytrain == c)[0]
        sel = np.random.choice(idx, 2, replace=False)
        init.extend(sel)
    init = np.array(init)
    
    pool = np.setdiff1d(np.arange(len(xtrain)), init)
    labeled = init.copy()
    accs = []
    
    for r in range(100):
        model = train_model(xtrain[labeled], ytrain[labeled], xval, yval, dev=dev)
        acc = evaluate(model, xtest, ytest, dev=dev)
        accs.append(acc)
        
        if r % 10 == 0:
            print(f'{strat}(bay={bayesian},seed={seed}): r={r}, n={len(labeled)}, acc={acc:.4f}')
        
        if len(pool) == 0:
            break
        
        debug = (r < debug_rounds)
        acq = acquire(model, xtrain[pool], 10, strat, bayesian, dev, debug=debug)
        labeled = np.concatenate([labeled, pool[acq]])
        pool = np.delete(pool, acq)
    
    return np.array(accs)

# %%
transform = transforms.ToTensor()
mnist_train = datasets.MNIST('.', train=True, download=True, transform=transform)
mnist_test = datasets.MNIST('.', train=False, download=True, transform=transform)

xtrain_full = mnist_train.data.numpy().reshape(-1, 1, 28, 28).astype(np.float32) / 255.
ytrain_full = mnist_train.targets.numpy()
xtest_full = mnist_test.data.numpy().reshape(-1, 1, 28, 28).astype(np.float32) / 255.
ytest_full = mnist_test.targets.numpy()

testidx = np.random.choice(len(xtest_full), 10000, replace=False)
xtest = xtest_full[testidx]
ytest = ytest_full[testidx]

validx = np.random.choice(len(xtrain_full), 100, replace=False)
trainidx = np.setdiff1d(np.arange(len(xtrain_full)), validx)
xval, yval = xtrain_full[validx], ytrain_full[validx]
xtrain, ytrain = xtrain_full[trainidx], ytrain_full[trainidx]

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'dev: {dev}, train: {len(xtrain)}, val: {len(xval)}, test: {len(xtest)}')

# %%
strats = ['mean_std', 'random', 'bald', 'var_ratio', 'max_entropy']
results_bay = {}

for s in strats:
    accs = []
    for seed in [0, 1, 2]:
        acc = al_loop(xtrain, ytrain, xval, yval, xtest, ytest, s, True, dev, seed, debug_rounds=0)
        accs.append(acc)
    results_bay[s] = np.stack(accs)

# %%
nacq = np.arange(100) * 10

plt.figure(figsize=(10, 6))
colors = {'bald': 'C0', 'var_ratio': 'C1', 'max_entropy': 'C2', 'mean_std': 'C3', 'random': 'C4'}
labels = {'bald': 'BALD', 'var_ratio': 'Var Ratios', 'max_entropy': 'Max Entropy', 'mean_std': 'Mean STD', 'random': 'Random'}

for s in strats:
    accs = results_bay[s] * 100
    mean = accs.mean(axis=0)
    minv = accs.min(axis=0)
    maxv = accs.max(axis=0)
    plt.plot(nacq, mean, label=labels[s], color=colors[s])
    plt.fill_between(nacq, minv, maxv, alpha=0.2, color=colors[s])

plt.xlabel('Number of Acquired Images')
plt.ylabel('Test Accuracy (%)')
plt.xlim([0, 1000])
plt.ylim([80, 100])
plt.legend()
plt.grid(True, alpha=0.3)
plt.title('Figure 1: Acquisition Function Comparison (3 runs, shaded=min/max)')
plt.tight_layout()
plt.savefig('fig1_exact.png', dpi=150)
plt.show()

# %%
nacq = np.arange(100) * 10

plt.figure(figsize=(10, 6))

for s in strats:
    accs = results_bay[s] * 100
    mean = accs.mean(axis=0)
    plt.plot(nacq, mean, label=labels[s], color=colors[s])

plt.xlabel('Number of Acquired Images')
plt.ylabel('Test Accuracy (%)')
plt.xlim([0, 1000])
plt.ylim([80, 100])
plt.legend()
plt.grid(True, alpha=0.3)
plt.title('Figure 1: Acquisition Function Comparison (3 runs averaged)')
plt.tight_layout()
plt.savefig('fig1_exact.png', dpi=150)
plt.show()

# %%
import pandas as pd

dfs = {}
for s in strats:
    accs = results_bay[s] * 100
    df = pd.DataFrame({
        'mean_acc': accs.mean(axis=0),
        'min_acc': accs.min(axis=0),
        'max_acc': accs.max(axis=0)
    }, index=nacq)
    df.index.name = 'n_acquired'
    dfs[s] = df

# %%
import pandas as pd

thresholds = [90, 95]
rows = []
for s in dfs:
    row = {}
    for thresh in thresholds:
        mean_acc = dfs[s]['mean_acc']
        idx = mean_acc[mean_acc >= thresh].index
        n = int(idx[0]) if len(idx) > 0 else None
        row[f'{thresh}%'] = n
    rows.append(row)

table = pd.DataFrame(rows, index=[label for label in dfs.keys()])
table.index.name = 'strategy'
print("images to reach 90% and 95% accuracy")
display(table)

# %%
strats_det = ['bald', 'var_ratio', 'max_entropy']
results_det = {}

for s in strats_det:
    accs = []
    for seed in [0, 1, 2]:
        acc = al_loop(xtrain, ytrain, xval, yval, xtest, ytest, s, False, dev, seed, debug_rounds=0)
        accs.append(acc)
    results_det[s] = np.stack(accs)

# %%
nacq = np.arange(100) * 10

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
labels = {'bald': 'BALD', 'var_ratio': 'Var Ratios', 'max_entropy': 'Max Entropy'}

for i, s in enumerate(strats_det):
    ax = axes[i]
    label = labels[s]
    
    acc_bay = results_bay[s] * 100
    mean_bay = acc_bay.mean(axis=0)
    min_bay = acc_bay.min(axis=0)
    max_bay = acc_bay.max(axis=0)
    ax.plot(nacq, mean_bay, label=label, color='red')
    ax.fill_between(nacq, min_bay, max_bay, alpha=0.2, color='red')
    
    acc_det = results_det[s] * 100
    mean_det = acc_det.mean(axis=0)
    min_det = acc_det.min(axis=0)
    max_det = acc_det.max(axis=0)
    ax.plot(nacq, mean_det, label=f'Deterministic {label}', color='blue')
    ax.fill_between(nacq, min_det, max_det, alpha=0.2, color='blue')
    
    ax.set_xlabel('Number of Acquired Images')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_xlim([0, 1000])
    ax.set_ylim([80, 100])
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.suptitle('Figure 2: Bayesian vs Deterministic (3 runs, shaded=min/max)')
plt.tight_layout()
plt.savefig('fig2_exact.png', dpi=150)
plt.show()

# %%



