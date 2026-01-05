# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import time

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
if dev == 'cuda':
    print(f"gpu: {torch.cuda.get_device_name(0)}")
    print(f"vram: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} gb")
    print(f"cuda: {torch.version.cuda}")
print(f"pytorch: {torch.__version__}")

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
    wd = 2.5 / float(len(x))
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
    sigma = np.std(probs, axis=0)
    return sigma.mean(axis=1)

def mean_std_rep(probs):
    n = probs.shape[1]
    return np.random.rand(n) * 1e-10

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
    elif strat == 'mean_std_rep':
        scores = mean_std_rep(probs)
    
    topk = np.argsort(-scores)[:nacq]
    return subidx[topk]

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
class Oracle:
    def __init__(self, noise, nc=10):
        self.noise = noise
        self.nc = nc
        self.total = 0
        self.noisy = 0

    def query(self, x, y, dev='cuda'):
        n = len(y)
        yn = y.copy()
        flip = np.random.rand(n) < self.noise
        for i in np.where(flip)[0]:
            choices = [c for c in range(self.nc) if c != y[i]]
            yn[i] = np.random.choice(choices)
        was_noisy = yn != y
        self.total += n
        self.noisy += was_noisy.sum()
        return yn, was_noisy

    def emp_noise(self):
        if self.total == 0:
            return 0.0
        return self.noisy / self.total


def metrics_from_probs(probs, y):
    preds = probs.argmax(axis=1)
    acc = (preds == y).mean()
    nll = -np.log(probs[np.arange(len(y)), y] + 1e-10).mean()
    nbins = 15
    conf = probs.max(axis=1)
    bounds = np.linspace(0.0, 1.0, nbins + 1)
    ece = 0.0
    for i in range(nbins):
        inbin = (conf > bounds[i]) & (conf <= bounds[i + 1])
        if inbin.sum() > 0:
            avgconf = conf[inbin].mean()
            avgacc = (preds[inbin] == y[inbin]).mean()
            ece += inbin.sum() * abs(avgconf - avgacc)
    ece /= len(y)
    return acc, nll, ece


def eval_metrics(model, x, y, dev):
    model.eval()
    xt = torch.FloatTensor(x).to(dev)
    with torch.no_grad():
        logits = model(xt)
        probs = F.softmax(logits, dim=1).cpu().numpy()
    return metrics_from_probs(probs, y)


def eval_metrics_ens(m1, m2, x, y, dev):
    m1.eval()
    m2.eval()
    xt = torch.FloatTensor(x).to(dev)
    with torch.no_grad():
        l1 = m1(xt)
        l2 = m2(xt)
        probs = (F.softmax(l1, dim=1) + F.softmax(l2, dim=1)) / 2.0
        probs = probs.cpu().numpy()
    return metrics_from_probs(probs, y)


def train_epoch_coteach(m1, m2, x, y, opt1, opt2, bs, dev, keep):
    ds = TensorDataset(torch.FloatTensor(x), torch.LongTensor(y))
    dl = DataLoader(ds, batch_size=bs, shuffle=True)
    m1.train()
    m2.train()
    for xb, yb in dl:
        xb, yb = xb.to(dev), yb.to(dev)
        opt1.zero_grad()
        opt2.zero_grad()
        l1 = m1(xb)
        l2 = m2(xb)
        loss1 = F.cross_entropy(l1, yb, reduction="none")
        loss2 = F.cross_entropy(l2, yb, reduction="none")
        k = max(1, int(keep * len(yb)))
        idx1 = torch.topk(loss2, k, largest=False).indices
        idx2 = torch.topk(loss1, k, largest=False).indices
        loss1[idx1].mean().backward()
        loss2[idx2].mean().backward()
        opt1.step()
        opt2.step()


def train_coteach(x, y, noise, epochs, lr, bs, dev):
    wd = 2.5 / float(len(x))
    m1 = CNN().to(dev)
    m2 = CNN().to(dev)
    opt1 = torch.optim.Adam(m1.parameters(), lr=lr, weight_decay=wd)
    opt2 = torch.optim.Adam(m2.parameters(), lr=lr, weight_decay=wd)
    forget = noise
    for ep in range(epochs):
        if epochs > 1:
            keep = 1.0 - forget * ep / float(epochs - 1)
        else:
            keep = 1.0 - forget
        keep = max(0.0, min(1.0, keep))
        train_epoch_coteach(m1, m2, x, y, opt1, opt2, bs, dev, keep)
    return m1, m2


def train_ensemble(x, y, xval, yval, epochs, lr, bs, dev):
    wd = 2.5 / float(len(x))
    m1 = CNN().to(dev)
    m2 = CNN().to(dev)
    opt1 = torch.optim.Adam(m1.parameters(), lr=lr, weight_decay=wd)
    opt2 = torch.optim.Adam(m2.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        train_epoch(m1, x, y, opt1, bs, dev)
        train_epoch(m2, x, y, opt2, bs, dev)
    return m1, m2


def noisy_al_loop(xtrain, ytrain, xval, yval, xtest, ytest, oracle, strat, bayesian, dev, seed, nrounds, nacq):
    np.random.seed(seed)
    torch.manual_seed(seed)
    oracle.total = 0
    oracle.noisy = 0
    
    init = []
    for c in range(10):
        idx = np.where(ytrain == c)[0]
        sel = np.random.choice(idx, 2, replace=False)
        init.extend(sel)
    init = np.array(init)
    
    pool = np.setdiff1d(np.arange(len(xtrain)), init)
    labeled = init.copy()
    ynoisy, _ = oracle.query(xtrain[labeled], ytrain[labeled], dev)
    accs = []
    nlls = []
    eces = []
    
    for r in range(nrounds):
        if strat == "bald_coteach" or strat == "var_ratio_coteach":
            m1, m2 = train_coteach(xtrain[labeled], ynoisy, oracle.noise, 50, 0.001, 128, dev)
            acc, nll, ece = eval_metrics_ens(m1, m2, xtest, ytest, dev)
        elif strat == "bald_ensemble" or strat == "var_ratio_ensemble":
            m1, m2 = train_ensemble(xtrain[labeled], ynoisy, xval, yval, 50, 0.001, 128, dev)
            acc, nll, ece = eval_metrics_ens(m1, m2, xtest, ytest, dev)
        else:
            model = train_model(xtrain[labeled], ynoisy, xval, yval, dev=dev)
            acc, nll, ece = eval_metrics(model, xtest, ytest, dev)
        
        accs.append(acc)
        nlls.append(nll)
        eces.append(ece)
        
        if len(pool) == 0:
            break
        
        if strat in ["bald_coteach", "var_ratio_coteach", "bald_ensemble", "var_ratio_ensemble"]:
            nsub = min(2000, len(pool))
            subidx = np.random.choice(len(pool), nsub, replace=False)
            xsub = xtrain[pool][subidx]
            p1 = mc_preds(m1, xsub, t=100, dev=dev)
            p2 = mc_preds(m2, xsub, t=100, dev=dev)
            pens = np.concatenate([p1, p2], axis=0)
            if strat in ["bald_coteach", "bald_ensemble"]:
                scores = bald(pens)
            else:
                scores = var_ratio(pens)
            topk = np.argsort(-scores)[:nacq]
            acq = subidx[topk]
        else:
            acq = acquire(model, xtrain[pool], nacq, strat, bayesian, dev, debug=False)
        
        newidx = pool[acq]
        newnoisy, _ = oracle.query(xtrain[newidx], ytrain[newidx], dev)
        labeled = np.concatenate([labeled, newidx])
        ynoisy = np.concatenate([ynoisy, newnoisy])
        pool = np.delete(pool, acq)
    
    return {
        "accuracy": np.array(accs),
        "nll": np.array(nlls),
        "ece": np.array(eces),
        "empirical_noise": oracle.emp_noise(),
    }

# %%
noise = 0.0
nrounds = 100
nseeds = 3
nacq = 10

strats = ["random", "bald", "var_ratio", "bald_ensemble", "var_ratio_ensemble", "bald_coteach", "var_ratio_coteach"]
results_0 = {}

for s in strats:
    runs = []
    for seed in range(nseeds):
        oracle = Oracle(noise=noise)
        res = noisy_al_loop(xtrain, ytrain, xval, yval, xtest, ytest, oracle, s, True, dev, seed, nrounds, nacq)
        runs.append(res)
    results_0[s] = runs

rounds = np.arange(nrounds) * nacq
labels = {
    "random": "Random",
    "bald": "BALD",
    "var_ratio": "Var Ratio",
    "bald_ensemble": "BALD Ensemble",
    "var_ratio_ensemble": "Var Ratio Ensemble",
    "bald_coteach": "BALD Co-teach",
    "var_ratio_coteach": "Var Ratio Co-teach",
}
colors = {
    "random": "gray",
    "bald": "C0",
    "var_ratio": "C1",
    "bald_ensemble": "C2",
    "var_ratio_ensemble": "C5",
    "bald_coteach": "C3",
    "var_ratio_coteach": "C4",
}

plt.figure(figsize=(10, 6))
for s in strats:
    accs = []
    for res in results_0[s]:
        acc = res["accuracy"]
        if len(acc) < nrounds:
            pad = np.full(nrounds - len(acc), acc[-1])
            acc = np.concatenate([acc, pad])
        accs.append(acc)
    arr = np.stack(accs) * 100.0
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    plt.plot(rounds, mean, label=labels[s], color=colors[s])
    plt.fill_between(rounds, mean - std, mean + std, color=colors[s], alpha=0.2)
plt.xlabel("Labels Acquired")
plt.ylabel("Accuracy")
plt.title("Noise Rate 0.0")
plt.legend()
plt.grid(True)
plt.tight_layout()

# %%
noise = 0.1
nrounds = 100
nseeds = 3
nacq = 10

strats = ["random", "bald", "var_ratio", "bald_ensemble", "var_ratio_ensemble", "bald_coteach", "var_ratio_coteach"]
results_01 = {}

for s in strats:
    runs = []
    for seed in range(nseeds):
        oracle = Oracle(noise=noise)
        res = noisy_al_loop(xtrain, ytrain, xval, yval, xtest, ytest, oracle, s, True, dev, seed, nrounds, nacq)
        runs.append(res)
    results_01[s] = runs

rounds = np.arange(nrounds) * nacq

plt.figure(figsize=(10, 6))
for s in strats:
    accs = []
    for res in results_01[s]:
        acc = res["accuracy"]
        if len(acc) < nrounds:
            pad = np.full(nrounds - len(acc), acc[-1])
            acc = np.concatenate([acc, pad])
        accs.append(acc)
    arr = np.stack(accs) * 100.0
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    plt.plot(rounds, mean, label=labels[s], color=colors[s])
    plt.fill_between(rounds, mean - std, mean + std, color=colors[s], alpha=0.2)
plt.xlabel("Labels Acquired")
plt.ylabel("Accuracy")
plt.title("Noise Rate 0.1")
plt.legend()
plt.grid(True)
plt.tight_layout()

# %%
noise = 0.3
nrounds = 100
nseeds = 3
nacq = 10

strats = ["random", "bald", "var_ratio", "bald_ensemble", "var_ratio_ensemble", "bald_coteach", "var_ratio_coteach"]
results_03 = {}

for s in strats:
    runs = []
    for seed in range(nseeds):
        oracle = Oracle(noise=noise)
        res = noisy_al_loop(xtrain, ytrain, xval, yval, xtest, ytest, oracle, s, True, dev, seed, nrounds, nacq)
        runs.append(res)
    results_03[s] = runs

rounds = np.arange(nrounds) * nacq

plt.figure(figsize=(10, 6))
for s in strats:
    accs = []
    for res in results_03[s]:
        acc = res["accuracy"]
        if len(acc) < nrounds:
            pad = np.full(nrounds - len(acc), acc[-1])
            acc = np.concatenate([acc, pad])
        accs.append(acc)
    arr = np.stack(accs) * 100.0
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    plt.plot(rounds, mean, label=labels[s], color=colors[s])
    plt.fill_between(rounds, mean - std, mean + std, color=colors[s], alpha=0.2)
plt.xlabel("Labels Acquired")
plt.ylabel("Accuracy")
plt.title("Noise Rate 0.3")
plt.legend()
plt.grid(True)
plt.tight_layout()

# %%
noise = 0.5
nrounds = 100
nseeds = 3
nacq = 10

strats = ["random", "bald", "var_ratio", "bald_ensemble", "var_ratio_ensemble", "bald_coteach", "var_ratio_coteach"]
results_05 = {}

for s in strats:
    runs = []
    for seed in range(nseeds):
        oracle = Oracle(noise=noise)
        res = noisy_al_loop(xtrain, ytrain, xval, yval, xtest, ytest, oracle, s, True, dev, seed, nrounds, nacq)
        runs.append(res)
    results_05[s] = runs

rounds = np.arange(nrounds) * nacq

plt.figure(figsize=(10, 6))
for s in strats:
    accs = []
    for res in results_05[s]:
        acc = res["accuracy"]
        if len(acc) < nrounds:
            pad = np.full(nrounds - len(acc), acc[-1])
            acc = np.concatenate([acc, pad])
        accs.append(acc)
    arr = np.stack(accs) * 100.0
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    plt.plot(rounds, mean, label=labels[s], color=colors[s])
    plt.fill_between(rounds, mean - std, mean + std, color=colors[s], alpha=0.2)
plt.xlabel("Labels Acquired")
plt.ylabel("Accuracy")
plt.title("Noise Rate 0.5")
plt.legend()
plt.grid(True)
plt.tight_layout()


