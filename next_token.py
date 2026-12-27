#!/usr/bin/env python
# coding: utf-8

import math
import numpy as np
import torch
import torch.nn.functional as F

def logsumexp(a, axis=None, keepdims=False):
    a = np.asarray(a, dtype=float)
    a_max = np.max(a, axis=axis, keepdims=True)
    a_max = np.where(np.isfinite(a_max), a_max, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True))
    out += a_max
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out

def shift_tokens(X):
    if X.ndim != 2 or len(X) == 0 or X.shape[1] < 2:
        raise ValueError("Each nonempty batch needs at least two time steps.")
    return X[:, :-1], X[:, 1:] # X2[i][j] is the next element of X1[i][j]. shape (B, T)

def position_nll(Z, X): # Z is the logits, (B, T, V); X is the target, (B, T).
    b, _ = X.shape
    _, t, _ = Z.shape # logits
    l = 0
    for i in range(b):
        for j in range(t):
            m = np.max(Z[i][j])
            l += logsumexp(Z[i][j]-m) - (Z[i][j][X[i][j]] - m) # the logits tensor Z already includes the mapping Z_{ijk} = A_{X_{1,ij},k}
    return l/(b * t)

def log_prob(Z):
    n, K = Z.shape
    P = np.zeros((n, K))
    for i in range(n):
        mi = np.max(Z[i])
        for j in range(K):
            P[i][j] = Z[i][j] - mi - logsumexp(Z[i] - mi)
    return P

def loss_grad(X, y, W, b, lam):
    n = X.shape[0]
    d, K = W.shape
    J, dWJ, dbJ = 0, np.zeros((d, K)), np.zeros(n)
    Z = X @ W + b
    P = log_prob(Z)
    T = np.zeros((n, K))      
    for i in range(n):
        J += -P[i][y[i]]
        for j in range(K):
            P[i][j] = np.exp(P[i][j])
            if y[i] == j:
                T[i][j] = 1
    dWJ = (X.T @ (P - T))/n + lam * W
    dbJ = np.sum(P-T, axis=0)/n
    J = J/n + 0.5 * lam * np.sum(W ** 2)
    return J, dWJ, dbJ

def full_gradD(X, y, W, b, lam): # incorporated from 11-16-26
    n = X.shape[0]
    d, K = W.shape
    Wf, bf = W, b
    eta = 0.5 # the steps of size 0.5
    for i in range(100):
        J, dWJ, dbJ = loss_grad(X, y, Wf, bf, lam)
        Wf = Wf - eta * dWJ
        bf = bf - eta * dbJ
        # Parameter centering
        Wf = Wf - Wf.mean(axis=1, keepdims=True)
        bf = bf - bf.mean()
    return lam, (Wf, bf)

def choose_fit(fits, val): # validation, choosing the hyperparameter. Both are dicts keyed by lambda.
    keys = list(fits)
    j = keys[0]
    for i in keys[1:]:
        if val[i] < val[j] or (val[i] == val[j] and i > j): # comparing the regularization term first.
            j = i
    W, b = fits[j]
    return j, W, b

def tanh_loss_grad(X, y, U, a, W, b):
    # Input validation
    if not all(isinstance(v, np.ndarray) for v in (X, U, a, W, b, y)):
        raise ValueError("All inputs must be numpy.ndarray")
    if (X.ndim, U.ndim, a.ndim, W.ndim, b.ndim, y.ndim) != (2, 2, 1, 2, 1, 1):
        raise ValueError("Invalid ndim")
    n, d = X.shape
    H, K = U.shape[1], W.shape[1]
    if min(n, d, H) < 1 or K < 2 or (U.shape, a.shape, W.shape, b.shape, y.shape) != ((d, H), (H,), (H, K), (K,), (n,)):
        raise ValueError("Invalid shapexs or dimensions")
    if any(v.dtype != np.float64 or not np.all(np.isfinite(v)) for v in (X, U, a, W, b)):
        raise ValueError("Invalid float64 dtype or non-finite values")
    if y.dtype.kind not in ("i", "u") or np.any((y < 0) | (y >= K)):
        raise ValueError("Invalid label dtype or values")
        
    # algorithm
    A = np.tanh(X @ U + a)
    Z = A @ W + b
    P = np.zeros((n, K))
    J = 0
    for i in range(n):
        S = logsumexp(Z[i])
        for j in range(K):
            P[i][j] = np.exp(Z[i][j] - S) - int(j == y[i])
        J += S - Z[i][y[i]]
    D = (P @ W.T) * (1 - A**2)
    DUJ = X.T @ D/n
    DWJ = A.T @ P/n
    DaJ = D.T @ np.ones(n)/n
    DbJ = P.T @ np.ones(n)/n
    return Z, J/n, DUJ, DaJ, DWJ, DbJ

def torch_tanh_loss_grad(X, y, U, a, W, b):
    # Input validation
    inputs = (X, y, U, a, W, b)
    floats = (X, U, a, W, b)
    if not all(isinstance(v, torch.Tensor) for v in inputs):
        raise ValueError("All inputs must be torch.Tensor")
    if any(v.layout != torch.strided for v in inputs):
        raise ValueError("All inputs must have strided layout")
    if any(v.device.type != "cpu" for v in inputs):
        raise ValueError("All inputs must be CPU tensors")
    if any(v.requires_grad for v in inputs):
        raise ValueError("Input gradient tracking must be disabled")
    if (X.ndim, U.ndim, a.ndim, W.ndim, b.ndim, y.ndim) != (2, 2, 1, 2, 1, 1):
        raise ValueError("Invalid ndim")
    n, d = X.shape
    H, K = U.shape[1], W.shape[1]
    if (
        min(n, d, H) < 1 or K < 2
        or (U.shape, a.shape, W.shape, b.shape, y.shape)
        != ((d, H), (H,), (H, K), (K,), (n,))
    ):
        raise ValueError("Invalid shapes or dimensions")
    if any(
        v.dtype != torch.float64
        or not torch.all(torch.isfinite(v)).item()
        for v in floats
    ):
        raise ValueError("Invalid float64 dtype or non-finite values")
    if any(torch.any((v < -8) | (v > 8)).item() for v in floats):
        raise ValueError("Floating inputs must be in [-8, 8]")
    if y.dtype != torch.int64 or torch.any((y < 0) | (y >= K)).item():
        raise ValueError("Invalid label dtype or values")

    # PyTorch algorithm
    # Create independent local parameters
    U = U.clone().requires_grad_(True)
    a = a.clone().requires_grad_(True)
    W = W.clone().requires_grad_(True)
    b = b.clone().requires_grad_(True)
    
    # Forward pass
    A = torch.tanh(X @ U + a)
    Z = A @ W + b
    J = F.cross_entropy(Z, y, reduction="mean")
    
    # Backward pass
    J.backward()
    
    DUJ = U.grad
    DaJ = a.grad
    DWJ = W.grad
    DbJ = b.grad
    
    # Return detached tensors
    return tuple(
        v.detach()
        for v in (Z, J, DUJ, DaJ, DWJ, DbJ)
    )

def embed_inputs(ids, E, P):
    # Check type, layout, device, dtype and shape
    for name, x, dtype in (
        ("ids", ids, torch.int64),
        ("E", E, torch.float64),
        ("P", P, torch.float64),
    ):
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"{name} must be a tensor")

        if x.is_nested or x.layout != torch.strided or x.device.type != "cpu":
            raise ValueError(f"{name} must be a dense strided CPU tensor")

        if x.dtype != dtype:
            raise ValueError(f"{name} must have dtype {dtype}")

        if x.ndim != 2 or min(x.shape) <= 0:
            raise ValueError(f"{name} must be a nonempty matrix")

    B, T = ids.shape
    V, d = E.shape
    L, p_dim = P.shape

    # Check dimension compatibility
    if T > L or p_dim != d:
        raise ValueError("Require T <= L and matching embedding dimensions")

    # Check token IDs
    if ids.min().item() < 0 or ids.max().item() >= V:
        raise ValueError("IDs must be in [0, V)")

    # Check all embedding values
    for name, table in (("E", E), ("P", P)):
        if not (table.abs() <= 8).all().item():
            raise ValueError(f"{name} must have finite entries in [-8, 8]")

    H = E.new_zeros((B, T, d))
    
    for b in range(B):
        for t in range(T):
            H[b, t] = E[ids[b, t]] + P[t]
    return H
    
def causal_attention(Q, K, V):
    # Input validation
    inputs = (("Q", Q), ("K", K), ("V", V))

    for name, x in inputs:
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"{name} must be a torch.Tensor")

        if x.is_nested or x.layout != torch.strided or x.device.type != "cpu":
            raise ValueError(f"{name} must be a dense strided CPU tensor")

        if x.dtype != torch.float64:
            raise ValueError(f"{name} must have dtype torch.float64")

        if x.ndim != 3 or min(x.shape) < 1:
            raise ValueError(f"{name} must have three positive dimensions")

    # Check dimension compatibility
    if K.shape != Q.shape:
        raise ValueError("Q and K must have the same shape (B, T, d)")

    if V.shape[:2] != Q.shape[:2]:
        raise ValueError("V must match Q on the batch and sequence axes")

    # Check input values
    for name, x in inputs:
        if not ((x >= -8) & (x <= 8)).all().item():
            raise ValueError(f"{name} must have finite entries in [-8, 8]")
            
    B, T, d = Q.shape
    _, _, h = V.shape

    s = Q.new_zeros((B, T, T))
    A = Q.new_zeros((B, T, T))
    
    for i in range(B):
        s[i] = Q[i] @ K[i].T / math.sqrt(d)
    
    for i in range(B):
        for j in range(T):
            Sm = torch.softmax(s[i][j][:j+1], dim=-1)
            for k in range(T):
                if k <= j:
                    A[i][j][k] = Sm[k] # The rest j > i in A_{bij} are all 0.
                    
    Y = torch.einsum("bij,bjr->bir", A, V) # The contraction Y_{bir} = A_{bij} Y_{bjr}
    return A, Y
