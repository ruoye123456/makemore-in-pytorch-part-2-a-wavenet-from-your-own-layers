"""
makemore in PyTorch, Part 2: A WaveNet From Your Own Layers

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_splits
import os
import random
import tempfile
import urllib.request
import torch


def load_splits(block_size=8, seed=42):
    """Return (itos, {'train': (X, Y), 'dev': (X, Y), 'test': (X, Y)}) with block_size character context."""
    url = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
    path = os.path.join(tempfile.gettempdir(), "makemore_names.txt")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        urllib.request.urlretrieve(url, path)

    with open(path, "r", encoding="utf-8") as f:
        words = [line.strip() for line in f if line.strip()]

    chars = sorted({ch for w in words for ch in w})
    itos = {0: ".", **{i: ch for i, ch in enumerate(chars, start=1)}}
    stoi = {ch: i for i, ch in itos.items()}

    shuffled = words.copy()
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n1 = int(0.8 * n)
    n2 = int(0.9 * n)

    def build_dataset(split_words):
        xs, ys = [], []
        for w in split_words:
            context = [0] * block_size
            for ch in w + ".":
                ix = stoi[ch]
                xs.append(context)
                ys.append(ix)
                context = context[1:] + [ix]
        X = torch.tensor(xs, dtype=torch.long)
        Y = torch.tensor(ys, dtype=torch.long)
        return X, Y

    splits = {
        "train": build_dataset(shuffled[:n1]),
        "dev": build_dataset(shuffled[n1:n2]),
        "test": build_dataset(shuffled[n2:]),
    }
    return itos, splits

# Step 2 - Linear
import torch

class Linear:
    def __init__(self, fan_in, fan_out, bias=True, gain=1.0, generator=None):
        """Kaiming-initialised weight (fan_in, fan_out) and an optional zero bias."""
        self.weight = gain/(fan_in ** 0.5) * torch.randn((fan_in, fan_out),generator=generator)
        self.bias = torch.zeros(fan_out) if bias == True else None

    def __call__(self, x):
        """x @ weight (+ bias), also stored in self.out."""
        x = x @ self.weight
        if self.bias != None:
            x = x + self.bias
        self.out = x
        return self.out

    def parameters(self):
        return [self.weight, self.bias] if self.bias != None else [self.weight]

# Step 3 - Tanh and activation_stats
import torch

class Tanh:
    def __call__(self, x):
        """tanh(x), also stored in self.out."""
        x = torch.tanh(x)
        self.out = x
        return self.out

    def parameters(self):
        return []


def activation_stats(t, threshold=0.97):
    """{'mean': float, 'std': float, 'saturated': percent of |t| > threshold}."""
    ## 统计落入饱和区的神经元占比
    return {
        "mean": t.mean().item(),
        "std": t.std().item(),
        "saturated": (t.abs() > threshold).float().mean().item()*100
    }

# Step 4 - BatchNorm1d
import torch

class BatchNorm1d:
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        """gamma, beta (parameters); running_mean, running_var (buffers); training flag."""
        self.eps = eps
        self.momentum = momentum
        self.training = True

        self.gamma = torch.ones(dim)
        self.beta = torch.zeros(dim)

        self.running_var = torch.ones(dim)
        self.running_mean = torch.zeros(dim)

    def __call__(self, x):
        """Normalize over every dimension but the last; batch stats in training, running stats in eval."""
        ## 注意这个求均值的维度是除了最后一维的所有维度
        if self.training == True:
            ndim = len(x.shape)
            dims = tuple(range(ndim-1))
            x_mean = x.mean(dims, keepdim=False)
            x_var = x.var(dims, keepdim=False)
            with torch.no_grad():
                self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * x_mean
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * x_var
        else:
            x_mean = self.running_mean
            x_var = self.running_var

        self.out = self.gamma * (x - x_mean)/((x_var + self.eps) ** 0.5) + self.beta
        
        return self.out

    def parameters(self):
        return [self.gamma, self.beta]

# Step 5 - Embedding
import torch

class Embedding:
    def __init__(self, num_embeddings, embedding_dim, generator=None):
        self.weight = torch.randn((num_embeddings, embedding_dim), generator=generator)

    def __call__(self, IX):
        """self.weight[IX], also stored in self.out."""
        self.out = self.weight[IX]
        return self.out

    def parameters(self):
        return [self.weight]

# Step 6 - FlattenConsecutive
import torch

class FlattenConsecutive:
    def __init__(self, n):
        self.n = n

    def __call__(self, x):
        """(B, T, C) -> (B, T // n, C * n), dropping a middle dimension of 1."""
        B, T, C = x.shape
        x = x.reshape(B, T//self.n, C*self.n).squeeze(1)
        self.out = x
        return self.out

    def parameters(self):
        return []

# Step 7 - Sequential
class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def __call__(self, x):
        """Pass x through every layer in order."""
        for l in self.layers:
            x = l(x)
        self.out = x
        return self.out

    def parameters(self):
        """Every layer's parameters, in one flat list."""
        ## 这里应该再解一层参数
        return [p for l in self.layers for p in l.parameters()]

# Step 8 - build_wavenet
import torch

def build_wavenet(vocab_size=27, n_embd=10, n_hidden=68, seed=42):
    """Embedding, three (FlattenConsecutive(2), Linear, BatchNorm1d, Tanh) blocks, then the output Linear."""
    g = torch.Generator().manual_seed(seed)
    model = Sequential([
        Embedding(vocab_size, n_embd, generator=g),
        FlattenConsecutive(2), Linear(n_embd*2, n_hidden, bias=False, generator=g),BatchNorm1d(n_hidden),Tanh(),
        FlattenConsecutive(2), Linear(n_hidden*2, n_hidden, bias=False, generator=g),BatchNorm1d(n_hidden),Tanh(),
        FlattenConsecutive(2), Linear(n_hidden*2, n_hidden, bias=False, generator=g),BatchNorm1d(n_hidden),Tanh(),
        Linear(n_hidden, vocab_size, generator=g)
    ])
    with torch.no_grad():
        model.layers[-1].weight *= 0.1

    for p in model.parameters():
        p.requires_grad = True
        
    return model

# Step 9 - train
import torch
import torch.nn.functional as F

def train(model, X, Y, steps, batch_size=32, lr=0.1, seed=0):
    """Minibatch SGD with lr, then lr / 10 for the last quarter. Returns (losses, update-to-data log ratios)."""
    g = torch.Generator().manual_seed(seed)
    n = X.shape[0]
    losses = []
    ud = []

    for _ in range(steps):
        for p in model.parameters():
            p.grad = None
        idx = torch.randint(0, n, (batch_size,), generator=g)
        x, y = X[idx], Y[idx]
        _lr = lr if _ < int(0.75 * steps) else lr / 10
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        losses.append(loss.item())

        with torch.no_grad():
            for p in model.parameters():
                p.data -= _lr * p.grad
            ud.append([
                ((_lr * p.grad).std() / p.std()).log10().item()
                for p in model.parameters()
                if p.ndim == 2
            ])
            
    return losses, ud

# Step 10 - smooth
import torch

def smooth(values, k):
    """Mean of every k consecutive values; ValueError unless len(values) is a multiple of k."""
    if len(values) % k != 0:
        raise ValueError(f"len(values)({len(values)})must be a multiple of k ({k})")
    values = torch.as_tensor(values, dtype=float)
    values = values.reshape(-1, k)
    values = values.mean(dim=1)
    return values.tolist()

# Step 11 - evaluate
import torch
import torch.nn.functional as F

def evaluate(model, X, Y):
    """Mean cross-entropy in evaluation mode, as a float; layers back in training mode afterwards."""
    for l in model.layers:
        l.training = False
    
    with torch.no_grad():
        loss = F.cross_entropy(model(X), Y)
    
    for l in model.layers:
        l.training = True

    return loss.item()

# Step 12 - sample
import torch
import torch.nn.functional as F

def sample(model, itos, n, seed, block_size=8):
    """Sample n names in evaluation mode, each from a context of block_size '.' tokens."""
    for l in model.layers:
        l.training = False

    g = torch.Generator().manual_seed(seed)
    names = []
    with torch.no_grad():
        for _ in range(n):
            out = []
            context = [0] * block_size
            while True:
                logits = model(torch.tensor([context], dtype=torch.long))
                probs = F.softmax(logits, dim=1)
                ix = torch.multinomial(probs, num_samples=1, generator=g).item()
                context = context[1:] + [ix]
                if ix == 0:
                    break
                out.append(itos[ix])
            names.append("".join(out))
    for l in model.layers:
        l.training = True
    
    return names

