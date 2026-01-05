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
        self.drop2 = nn.Dropout(0.5)
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.drop1(x)
        x = x.view(-1, 11*11*32)
        x = F.relu(self.fc1(x))
        x = self.drop2(x)
        return x
    
    def features(self, x):
        with torch.no_grad():
            self.eval()
            x = F.relu(self.conv1(x))
            x = F.relu(self.conv2(x))
            x = F.max_pool2d(x, 2)
            x = x.view(-1, 11*11*32)
            x = F.relu(self.fc1(x))
            return x

# %%
def train_cnn(x, y, epochs=50, lr=0.001, bs=128, dev='cuda'):
    wd = 3.5 / float(len(x))
    
    class Net(nn.Module):
        def __init__(self, feat):
            super().__init__()
            self.feat = feat
            self.out = nn.Linear(128, 10)
        def forward(self, x):
            return self.out(self.feat(x))
    
    feat = CNN().to(dev)
    net = Net(feat).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    
    ds = TensorDataset(torch.FloatTensor(x), torch.LongTensor(y))
    dl = DataLoader(ds, batch_size=bs, shuffle=True)
    
    for _ in range(epochs):
        net.train()
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = F.cross_entropy(net(xb), yb)
            loss.backward()
            opt.step()
    
    return feat

# %%
class Analytic:
    def __init__(self, sig2, s2):
        self.sig2 = float(sig2)
        self.s2 = float(s2)
        self.mu = None
        self.cov = None
    
    def fit(self, phi, y):
        phi = np.asarray(phi)
        y = np.asarray(y)
        n, k = phi.shape
        a = (1.0 / self.sig2) * (phi.T @ phi) + (1.0 / self.s2) * np.eye(k)
        self.cov = np.linalg.inv(a)
        self.mu = (1.0 / self.sig2) * (self.cov @ phi.T @ y)
    
    def predict(self, phi, ret_var=True):
        phi = np.asarray(phi)
        n, k = phi.shape
        d = self.mu.shape[1]
        mean = phi @ self.mu
        if not ret_var:
            return mean
        q = np.einsum('nk,kl,nl->n', phi, self.cov, phi)
        var = (self.sig2 + q)[:, None] * np.ones((1, d))
        return mean, var
    
    def epist_var(self, phi):
        q = np.einsum('nk,kl,nl->n', phi, self.cov, phi)
        return q

# %%
class MeanField:
    def __init__(self, sig2, s2):
        self.sig2 = float(sig2)
        self.s2 = float(s2)
        self.m = None
        self.s_sq = None
    
    def fit(self, phi, y, niter=100, tol=1e-6):
        phi = np.asarray(phi)
        y = np.asarray(y)
        n, k = phi.shape
        _, d = y.shape
        self.m = np.zeros((k, d))
        self.s_sq = np.ones((k, d))
        phi_sq = (phi ** 2).sum(axis=0)
        
        for _ in range(niter):
            m_old = self.m.copy()
            for dd in range(d):
                yd = y[:, dd]
                for kk in range(k):
                    phik = phi[:, kk]
                    res = yd - (phi @ self.m[:, dd]) + phik * self.m[kk, dd]
                    self.s_sq[kk, dd] = 1.0 / ((1.0 / self.sig2) * phi_sq[kk] + (1.0 / self.s2))
                    self.m[kk, dd] = self.s_sq[kk, dd] * (1.0 / self.sig2) * np.dot(phik, res)
            if np.max(np.abs(self.m - m_old)) < tol:
                break
    
    def predict(self, phi, ret_var=True):
        phi = np.asarray(phi)
        mean = phi @ self.m
        if not ret_var:
            return mean
        epist = (phi ** 2) @ self.s_sq
        var = self.sig2 + epist
        return mean, var
    
    def epist_var(self, phi):
        epist = (phi ** 2) @ self.s_sq
        return epist.mean(axis=1)

# %%
class FullCov(nn.Module):
    def __init__(self, k, d, sig2, s2):
        super().__init__()
        self.k = k
        self.d = d
        self.sig2 = sig2
        self.s2 = s2
        self.m = nn.Parameter(torch.zeros(k, d))
        self.l_diag = nn.Parameter(torch.zeros(k))
        self.l_lower = nn.Parameter(torch.zeros(k * (k - 1) // 2))
    
    def get_l(self):
        l = torch.zeros(self.k, self.k, device=self.m.device, dtype=self.m.dtype)
        l.diagonal().copy_(torch.exp(self.l_diag))
        idx = torch.tril_indices(self.k, self.k, offset=-1)
        l[idx[0], idx[1]] = self.l_lower
        return l
    
    def get_cov(self):
        l = self.get_l()
        return l @ l.T
    
    def elbo(self, phi, y):
        n, k = phi.shape
        d = y.shape[1]
        l = self.get_l()
        cov = l @ l.T
        res = y - phi @ self.m
        t1 = (res ** 2).sum()
        ptp = phi.T @ phi
        t2 = d * torch.trace(cov @ ptp)
        ell = -0.5 / self.sig2 * (t1 + t2) - 0.5 * n * d * np.log(2 * np.pi * self.sig2)
        tr = d * (1.0 / self.s2) * torch.trace(cov)
        norm = (1.0 / self.s2) * (self.m ** 2).sum()
        const = -d * k + d * k * np.log(self.s2)
        logdet = 2 * self.l_diag.sum()
        kl = 0.5 * (tr + norm + const - d * logdet)
        return ell - kl
    
    def fit(self, phi, y, niter=1000, lr=0.1, patience=50, minlr=1e-5, tol=1e-6):
        phi_t = torch.tensor(phi, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=patience, min_lr=minlr)
        best = -float('inf')
        cnt = 0
        for _ in range(niter):
            opt.zero_grad()
            e = self.elbo(phi_t, y_t)
            (-e).backward()
            opt.step()
            sched.step(e)
            if e.item() > best + tol:
                best = e.item()
                cnt = 0
            else:
                cnt += 1
            if cnt > 2 * patience:
                break
    
    def predict(self, phi, ret_var=True):
        with torch.no_grad():
            phi_t = torch.tensor(phi, dtype=torch.float32)
            mean = (phi_t @ self.m).numpy()
            if not ret_var:
                return mean
            cov = self.get_cov()
            q = torch.einsum('nk,kl,nl->n', phi_t, cov, phi_t).numpy()
            var = (self.sig2 + q)[:, None] * np.ones((1, self.d))
            return mean, var
    
    def epist_var(self, phi):
        with torch.no_grad():
            phi_t = torch.tensor(phi, dtype=torch.float32)
            cov = self.get_cov()
            q = torch.einsum('nk,kl,nl->n', phi_t, cov, phi_t).numpy()
            return q

# %%
def al_loop(xtrain, ytrain, xtest, ytest, method='analytic', dev='cuda', seed=0, sig2=1.0, s2=1.0, rounds=100):
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    def onehot(y, nc=10):
        oh = np.zeros((len(y), nc), dtype=np.float32)
        oh[np.arange(len(y)), y] = 1.0
        return oh
    
    ytrain_oh = onehot(ytrain)
    ytest_oh = onehot(ytest)
    
    init = []
    for c in range(10):
        idx = np.where(ytrain == c)[0]
        init.extend(np.random.choice(idx, 2, replace=False))
    init = np.array(init)
    
    pool = np.setdiff1d(np.arange(len(xtrain)), init)
    labeled = init.copy()
    rmse_hist = []
    
    feat = train_cnn(xtrain[init], ytrain[init], epochs=50, dev=dev)
    feat.eval()
    for p in feat.parameters():
        p.requires_grad = False
    
    with torch.no_grad():
        xt = torch.FloatTensor(xtrain).to(dev)
        phi_all = feat.features(xt).cpu().numpy()
        xte = torch.FloatTensor(xtest).to(dev)
        phi_test = feat.features(xte).cpu().numpy()
    
    k = phi_all.shape[1]
    d = 10
    
    for r in range(rounds):
        phi_tr = phi_all[labeled]
        y_tr = ytrain_oh[labeled]
        
        if method == 'analytic':
            model = Analytic(sig2=sig2, s2=s2)
            model.fit(phi_tr, y_tr)
        elif method == 'mfvi':
            model = MeanField(sig2=sig2, s2=s2)
            model.fit(phi_tr, y_tr)
        elif method == 'fullcov':
            model = FullCov(k=k, d=d, sig2=sig2, s2=s2)
            model.fit(phi_tr, y_tr)
        
        ypred, _ = model.predict(phi_test)
        rmse = np.sqrt(np.mean((ypred - ytest_oh) ** 2))
        rmse_hist.append(rmse)
        
        if r % 10 == 0:
            print(f'{method}(seed={seed}): r={r}, n={len(labeled)}, rmse={rmse:.4f}')
        
        if len(pool) == 0:
            break
        
        nsub = min(1000, len(pool))
        sub = np.random.choice(len(pool), nsub, replace=False)
        phi_sub = phi_all[pool[sub]]
        _, pvar = model.predict(phi_sub, ret_var=True)
        scores = pvar.mean(axis=1)
        topk = np.argsort(-scores)[:10]
        acq = sub[topk]
        labeled = np.concatenate([labeled, pool[acq]])
        pool = np.delete(pool, acq)
    
    return np.array(rmse_hist)

# %%
transform = transforms.ToTensor()
mnist_train = datasets.MNIST('.', train=True, download=True, transform=transform)
mnist_test = datasets.MNIST('.', train=False, download=True, transform=transform)

xtrain_full = mnist_train.data.numpy().reshape(-1, 1, 28, 28).astype(np.float32) / 255.
ytrain_full = mnist_train.targets.numpy()
xtest = mnist_test.data.numpy().reshape(-1, 1, 28, 28).astype(np.float32) / 255.
ytest = mnist_test.targets.numpy()

idx = np.random.choice(len(xtrain_full), 10000, replace=False)
xtrain = xtrain_full[idx]
ytrain = ytrain_full[idx]

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'dev: {dev}, train: {len(xtrain)}, test: {len(xtest)}')

# %%
sig2 = 1.0
s2 = 1.0

methods = ['analytic', 'mfvi', 'fullcov']
results = {}

for m in methods:
    print(f'\n{"="*50}')
    print(f'running {m.upper()}')
    print(f'{"="*50}')
    rmse = al_loop(xtrain, ytrain, xtest, ytest, method=m, dev=dev, seed=0, sig2=sig2, s2=s2, rounds=100)
    results[m] = rmse

# %%
nacq = np.arange(100) * 10 + 20

plt.figure(figsize=(12, 6))

colors = {'analytic': 'blue', 'mfvi': 'red', 'fullcov': 'green'}
labels = {'analytic': 'Analytic Inference', 'mfvi': 'Mean-Field VI', 'fullcov': 'Full-Covariance VI'}

for m in methods:
    rmse = results[m]
    plt.plot(nacq[:len(rmse)], rmse, label=labels[m], color=colors[m], linewidth=2)

plt.xlabel('Number of Acquired Images', fontsize=12)
plt.ylabel('Test RMSE', fontsize=12)
plt.xlim([0, 1000])
plt.legend(fontsize=11)
plt.title('Bayesian Last Layer Regression: Inference Method Comparison', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('bayesian_regression_comparison.png', dpi=150)
plt.show()

print(f'\nfinal rmse (n=1000):')
for m in methods:
    print(f'  {labels[m]}: {results[m][-1]:.4f}')

# %%
print("\nimages to reach target rmse\n")
print(f"{'target':<12} | {'analytic':>10} | {'mean-field':>10} | {'full-cov':>10}")
print("-" * 55)

for target in [0.30, 0.25, 0.20, 0.18, 0.15]:
    row = f"{target:.2f}        |"
    for m in methods:
        i = np.where(results[m] <= target)[0]
        if len(i) > 0:
            n = nacq[:len(results[m])][i[0]]
            row += f" {n:>10} |"
        else:
            row += f" {'n/a':>10} |"
    print(row[:-1])


