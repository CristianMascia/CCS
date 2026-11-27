"""
Causal discovery algorithm wrappers for the ASRS binary benchmark:
  1. DAGMA-Linear (logistic loss, native exclude_edges)
  2. DAGMA-MLP (nonlinear neural DAGMA on PyTorch GPU/CPU)
  3. NOTEARS-Logistic (Zheng et al. 2018 continuous optimization with logistic loss & mask)
  4. DAG-GNN (Yu et al. 2019 variational graph autoencoder for binary data on GPU/CPU)
  5. GES (BDeu discrete Bayesian score via causal-learn)
  6. BOSS (modern permutation-based BDeu via causal-learn)
  7. DirectLiNGAM (causal-learn with tier prior_knowledge)
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import scipy.linalg as slin
import scipy.optimize as sopt
import torch
import torch.nn as nn
import torch.nn.functional as F
from causallearn.search.FCMBased.lingam import DirectLiNGAM
from causallearn.search.PermutationBased.BOSS import boss
from causallearn.search.ScoreBased.GES import ges
from dagma.linear import DagmaLinear
from dagma.nonlinear import DagmaMLP, DagmaNonlinear

from causal_tiers import (
    build_lingam_prior_knowledge,
    cpdag_matrix_to_tiered_dag,
    enforce_tiers_and_dag,
    get_exclude_edges,
)


def _build_allowed_mask(d: int, exclude_edges: List[Tuple[int, int]]) -> np.ndarray:
    mask = np.ones((d, d), dtype=np.float64)
    np.fill_diagonal(mask, 0.0)
    for u, v in exclude_edges:
        mask[u, v] = 0.0
    return mask


# ---------------------------------------------------------------------------
# 1. DAGMA-Linear (Logistic) — exact GPU-accelerated PyTorch implementation
#    mathematically identical to dagma.linear.DagmaLinear(loss_type="logistic")
# ---------------------------------------------------------------------------
def _dagma_linear_logistic_gpu(
    X: np.ndarray,
    mask_exc: np.ndarray,
    lambda1: float = 0.03,
    T: int = 5,
    mu_init: float = 1.0,
    mu_factor: float = 0.1,
    s_list: List[float] = None,
    warm_iter: int = 8000,
    max_iter: int = 15000,
    lr: float = 0.001,
    tol: float = 1e-5,
    checkpoint: int = 250,
    beta_1: float = 0.99,
    beta_2: float = 0.999,
) -> np.ndarray:
    """Exact GPU port of DagmaLinear(loss_type='logistic') with exclude-edge mask."""
    if s_list is None:
        s_list = [1.0, 0.9, 0.8, 0.7, 0.6]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if device.type == "cuda" else torch.float64

    n, d = X.shape
    X_t = torch.tensor(X, dtype=dtype, device=device)
    Id = torch.eye(d, dtype=dtype, device=device)
    cov = (X_t.T @ X_t) / float(n)
    mask_t = torch.tensor(mask_exc, dtype=dtype, device=device)

    W = torch.zeros((d, d), dtype=dtype, device=device)
    mu = float(mu_init)

    @torch.no_grad()
    def _obj(W_mat: torch.Tensor, mu_v: float, s_v: float) -> float:
        R = X_t @ W_mat
        score = float((F.softplus(R) - X_t * R).sum().item() / n)
        M_mat = s_v * Id - W_mat * W_mat
        sign, logdet = torch.linalg.slogdet(M_mat)
        if sign.item() <= 0:
            return float("inf")
        h = float(-logdet.item() + d * np.log(s_v))
        return mu_v * (score + lambda1 * float(torch.abs(W_mat).sum().item())) + h

    @torch.no_grad()
    def _minimize(W_init: torch.Tensor, mu_v: float, iters: int, s_v: float, lr_v: float):
        W_cur = W_init.clone()
        opt_m = torch.zeros_like(W_cur)
        opt_v = torch.zeros_like(W_cur)
        obj_prev = 1e16
        grad = torch.zeros_like(W_cur)

        for it in range(1, iters + 1):
            M = torch.linalg.inv(s_v * Id - W_cur * W_cur) + 1e-16
            while bool(torch.any(M < 0).item()):
                if it == 1 or s_v <= 0.9:
                    return W_cur, False
                W_cur = W_cur + lr_v * grad
                lr_v *= 0.5
                if lr_v <= 1e-16:
                    return W_cur, True
                W_cur = W_cur - lr_v * grad
                W_cur.mul_(mask_t)
                M = torch.linalg.inv(s_v * Id - W_cur * W_cur) + 1e-16

            G_score = (mu_v / float(n)) * (X_t.T @ torch.sigmoid(X_t @ W_cur)) - mu_v * cov
            G_obj = G_score + mu_v * lambda1 * torch.sign(W_cur) + 2.0 * W_cur * M.T

            opt_m.mul_(beta_1).add_(G_obj, alpha=1.0 - beta_1)
            opt_v.mul_(beta_2).addcmul_(G_obj, G_obj, value=1.0 - beta_2)
            m_hat = opt_m / (1.0 - beta_1**it)
            v_hat = opt_v / (1.0 - beta_2**it)
            grad = m_hat / (torch.sqrt(v_hat) + 1e-8)

            W_cur.sub_(grad, alpha=lr_v)
            W_cur.mul_(mask_t)

            if it % checkpoint == 0 or it == iters:
                obj_new = _obj(W_cur, mu_v, s_v)
                if np.isfinite(obj_new) and abs((obj_prev - obj_new) / max(abs(obj_prev), 1e-12)) <= tol:
                    break
                obj_prev = obj_new
        return W_cur, True

    for t in range(T):
        s_t = s_list[t] if t < len(s_list) else s_list[-1]
        lr_adam = lr
        success = False
        inner = max_iter if t == T - 1 else warm_iter
        while not success:
            W_tmp, success = _minimize(W, mu, inner, s_t, lr_adam)
            if not success:
                lr_adam *= 0.5
                s_t += 0.1
                if lr_adam < 1e-8:
                    break
        W = W_tmp
        mu *= mu_factor

    return W.detach().cpu().numpy().astype(np.float64)


def run_dagma_linear(
    X: np.ndarray,
    nodes: List[str],
    mode: str = "tiered",
    w_threshold: float = 0.1,
    lambda1: float = 0.03,
    verbose: bool = False,
    use_gpu: bool = True,
) -> Tuple[nx.DiGraph, np.ndarray, Dict]:
    t0 = time.time()
    exclude_edges, excl_counts = get_exclude_edges(nodes, mode=mode)
    mask_exc = _build_allowed_mask(len(nodes), exclude_edges)
    if use_gpu and torch.cuda.is_available():
        W_raw = _dagma_linear_logistic_gpu(X.astype(np.float64), mask_exc, lambda1=lambda1)
        device_used = "cuda"
    else:
        model = DagmaLinear(loss_type="logistic", verbose=verbose)
        # Note: dagma==1.1.1 strictly checks `type(exclude_edges) is tuple`!
        excl_tuple = tuple(exclude_edges) if exclude_edges else None
        W_raw = model.fit(
            X.astype(np.float64),
            lambda1=lambda1,
            exclude_edges=excl_tuple,
            w_threshold=0.0,
        )
        device_used = "cpu"
    G, proj_stats = enforce_tiers_and_dag(W_raw, nodes, mode=mode, threshold=w_threshold)
    elapsed = round(time.time() - t0, 2)
    meta = {
        "algorithm": "DAGMA-Linear (logistic)",
        "device": device_used,
        "elapsed_sec": elapsed,
        "w_threshold": w_threshold,
        "lambda1": lambda1,
        "constraint_mode": mode,
        "excluded_spec": excl_counts,
        **proj_stats,
    }
    return G, W_raw, meta


# ---------------------------------------------------------------------------
# 1b. DAGMA-Linear (+bias) — logistic loss with per-node intercept b in R^d
#     Eliminates the sparse-binary pseudo-intercept hub artifact!
# ---------------------------------------------------------------------------
def run_dagma_linear_biased(
    X: np.ndarray,
    nodes: List[str],
    mode: str = "tiered",
    w_threshold: float = 0.2,
    lambda1: float = 0.005,
    T: int = 5,
    mu_init: float = 1.0,
    mu_factor: float = 0.1,
    s_list: List[float] = None,
    warm_iter: int = 6000,
    max_iter: int = 12000,
    lr: float = 0.002,
    tol: float = 1e-5,
    checkpoint: int = 250,
) -> Tuple[nx.DiGraph, np.ndarray, Dict]:
    t0 = time.time()
    if s_list is None:
        s_list = [1.0, 0.9, 0.8, 0.7, 0.6]
    exclude_edges, excl_counts = get_exclude_edges(nodes, mode=mode)
    mask_exc = _build_allowed_mask(len(nodes), exclude_edges)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if device.type == "cuda" else torch.float64
    n, d = X.shape
    X_t = torch.tensor(X, dtype=dtype, device=device)
    Id = torch.eye(d, dtype=dtype, device=device)
    mask_t = torch.tensor(mask_exc, dtype=dtype, device=device)

    W = torch.zeros((d, d), dtype=dtype, device=device)
    p_emp = np.clip(X.mean(axis=0), 1e-4, 1.0 - 1e-4)
    b = torch.tensor(np.log(p_emp / (1.0 - p_emp)), dtype=dtype, device=device)

    mu = float(mu_init)
    with torch.no_grad():
        for t in range(T):
            s_v = s_list[t] if t < len(s_list) else s_list[-1]
            lr_cur = lr
            om_W = torch.zeros_like(W)
            ov_W = torch.zeros_like(W)
            om_b = torch.zeros_like(b)
            ov_b = torch.zeros_like(b)
            obj_prev = 1e16
            iters = max_iter if t == T - 1 else warm_iter

            for it in range(1, iters + 1):
                M = torch.linalg.inv(s_v * Id - W * W) + 1e-16
                if bool(torch.any(M < 0).item()):
                    lr_cur *= 0.5
                    if lr_cur < 1e-6:
                        break
                    continue
                R = X_t @ W + b.unsqueeze(0)
                diff = (torch.sigmoid(R) - X_t) / float(n)
                G_W = mu * (X_t.T @ diff + lambda1 * torch.sign(W)) + 2.0 * W * M.T
                G_b = mu * diff.sum(dim=0)

                om_W.mul_(0.99).add_(G_W, alpha=0.01)
                ov_W.mul_(0.999).addcmul_(G_W, G_W, value=0.001)
                om_b.mul_(0.99).add_(G_b, alpha=0.01)
                ov_b.mul_(0.999).addcmul_(G_b, G_b, value=0.001)

                W.sub_((om_W / (1.0 - 0.99**it)) / (torch.sqrt(ov_W / (1.0 - 0.999**it)) + 1e-8), alpha=lr_cur)
                b.sub_((om_b / (1.0 - 0.99**it)) / (torch.sqrt(ov_b / (1.0 - 0.999**it)) + 1e-8), alpha=lr_cur * 5.0)
                W.mul_(mask_t)

                if it % checkpoint == 0 or it == iters:
                    R2 = X_t @ W + b.unsqueeze(0)
                    sc = float((F.softplus(R2) - X_t * R2).sum().item() / n)
                    _, ld = torch.linalg.slogdet(s_v * Id - W * W)
                    obj_new = mu * (sc + lambda1 * float(W.abs().sum().item())) + float(-ld.item() + d * np.log(s_v))
                    if np.isfinite(obj_new) and abs((obj_prev - obj_new) / max(abs(obj_prev), 1e-12)) <= tol:
                        break
                    obj_prev = obj_new
            mu *= mu_factor

    W_raw = W.detach().cpu().numpy().astype(np.float64)
    G, proj_stats = enforce_tiers_and_dag(W_raw, nodes, mode=mode, threshold=w_threshold)
    elapsed = round(time.time() - t0, 2)
    meta = {
        "algorithm": "DAGMA-Linear (+bias)",
        "device": str(device),
        "elapsed_sec": elapsed,
        "w_threshold": w_threshold,
        "lambda1": lambda1,
        "constraint_mode": mode,
        "excluded_spec": excl_counts,
        **proj_stats,
    }
    return G, W_raw, meta


# ---------------------------------------------------------------------------
# 2. DAGMA-MLP (Nonlinear, PyTorch)
# ---------------------------------------------------------------------------
def run_dagma_mlp(
    X: np.ndarray,
    nodes: List[str],
    mode: str = "tiered",
    w_threshold: float = 0.3,
    hidden_dim: int = 10,
    lambda1: float = 0.02,
    lambda2: float = 0.005,
    warm_iter: int = 4000,
    max_iter: int = 8000,
    T: int = 3,
    seed: int = 42,
) -> Tuple[nx.DiGraph, np.ndarray, Dict]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = X.shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # DagmaMLP uses float64 by default; float32 on GPU is much faster and clean for binary X
    dtype = torch.float32 if device.type == "cuda" else torch.float64
    eq_model = DagmaMLP(dims=[d, hidden_dim, 1], bias=True, dtype=dtype).to(device)
    # Fix dagma 1.1.1 bug: DagmaMLP.I is a plain tensor (not a registered buffer), so move it manually
    if hasattr(eq_model, "I"):
        eq_model.I = eq_model.I.to(device=device, dtype=dtype)
    model = DagmaNonlinear(eq_model, dtype=dtype)
    X_t = torch.tensor(X, dtype=dtype, device=device)

    W_raw = model.fit(
        X_t,
        lambda1=lambda1,
        lambda2=lambda2,
        T=T,
        warm_iter=warm_iter,
        max_iter=max_iter,
        lr=0.001,
        w_threshold=0.0,
    )
    if isinstance(W_raw, torch.Tensor):
        W_raw = W_raw.detach().cpu().numpy()

    G, proj_stats = enforce_tiers_and_dag(W_raw, nodes, mode=mode, threshold=w_threshold)
    elapsed = round(time.time() - t0, 2)
    meta = {
        "algorithm": "DAGMA-MLP (nonlinear)",
        "device": str(device),
        "elapsed_sec": elapsed,
        "w_threshold": w_threshold,
        "hidden_dim": hidden_dim,
        "constraint_mode": mode,
        **proj_stats,
    }
    return G, W_raw, meta


# ---------------------------------------------------------------------------
# 3. NOTEARS-Logistic (Zheng et al. 2018 adapted for binary logistic loss)
# ---------------------------------------------------------------------------
def run_notears_logistic(
    X: np.ndarray,
    nodes: List[str],
    mode: str = "tiered",
    w_threshold: float = 0.1,
    lambda1: float = 0.03,
    max_iter: int = 40,
    h_tol: float = 1e-8,
    rho_max: float = 1e16,
) -> Tuple[nx.DiGraph, np.ndarray, Dict]:
    """
    NOTEARS (Zheng et al., NeurIPS 2018) with logistic loss for binary variables,
    L1 regularization via W = W_pos - W_neg, matrix-exponential acyclicity constraint
    h(W) = tr(exp(W o W)) - d = 0, and exact domain-constraint masking on W.
    """
    t0 = time.time()
    n, d = X.shape
    exclude_edges, _ = get_exclude_edges(nodes, mode=mode)
    mask = _build_allowed_mask(d, exclude_edges)

    def _loss_and_grad(W: np.ndarray) -> Tuple[float, np.ndarray]:
        M = X @ W  # (n, d)
        # Stable logistic loss: mean_n sum_j [log(1 + exp(M_ij)) - X_ij * M_ij]
        loss = float(np.sum(np.logaddexp(0.0, M) - X * M) / n)
        sigmoid_M = 1.0 / (1.0 + np.exp(-np.clip(M, -30.0, 30.0)))
        G_loss = (X.T @ (sigmoid_M - X)) / n
        return loss, G_loss

    def _h_and_grad(W: np.ndarray) -> Tuple[float, np.ndarray]:
        E = slin.expm(W * W)
        h = float(np.trace(E) - d)
        G_h = E.T * W * 2.0
        return h, G_h

    def _adj(w_vec: np.ndarray) -> np.ndarray:
        W_pos = w_vec[: d * d].reshape(d, d)
        W_neg = w_vec[d * d :].reshape(d, d)
        return (W_pos - W_neg) * mask

    def _func(w_vec: np.ndarray, rho: float, alpha: float) -> Tuple[float, np.ndarray]:
        W = _adj(w_vec)
        loss, G_loss = _loss_and_grad(W)
        h, G_h = _h_and_grad(W)
        obj = loss + 0.5 * rho * h * h + alpha * h + lambda1 * float(np.sum(w_vec))
        G_smooth = (G_loss + (rho * h + alpha) * G_h) * mask
        g_pos = (G_smooth + lambda1).ravel()
        g_neg = (-G_smooth + lambda1).ravel()
        return obj, np.concatenate([g_pos, g_neg])

    w_est = np.zeros(2 * d * d, dtype=np.float64)
    # Bounds: forbidden edges fixed at [0, 0], allowed edges >= 0
    mask_flat = mask.ravel()
    bounds = [(0.0, None if mask_flat[k % (d * d)] > 0 else 0.0) for k in range(2 * d * d)]

    rho, alpha, h = 1.0, 0.0, np.inf
    for _ in range(max_iter):
        while rho < rho_max:
            sol = sopt.minimize(
                _func,
                w_est,
                args=(rho, alpha),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": 200},
            )
            w_new = sol.x
            h_new, _ = _h_and_grad(_adj(w_new))
            if h_new > 0.25 * h:
                rho *= 10.0
            else:
                break
        w_est, h = w_new, h_new
        alpha += rho * h
        if h <= h_tol or rho >= rho_max:
            break

    W_raw = _adj(w_est)
    G, proj_stats = enforce_tiers_and_dag(W_raw, nodes, mode=mode, threshold=w_threshold)
    elapsed = round(time.time() - t0, 2)
    meta = {
        "algorithm": "NOTEARS-Logistic",
        "elapsed_sec": elapsed,
        "w_threshold": w_threshold,
        "lambda1": lambda1,
        "final_h": float(h),
        "constraint_mode": mode,
        **proj_stats,
    }
    return G, W_raw, meta


# ---------------------------------------------------------------------------
# 4. DAG-GNN (Yu et al. 2019, PyTorch GPU/CPU with BCE loss for binary data)
# ---------------------------------------------------------------------------
class _DAGGNNModel(nn.Module):
    """
    Graph Neural Network Structural Equation Model for binary causal discovery
    (inspired by DAG-GNN, Yu et al., ICML 2019):
      - Node encoder maps each scalar X_i -> h_i in R^H
      - Message passing aggregates parent messages M_j = sum_{i != j} A_{ij} h_i
      - Decoder predicts Bernoulli logits for X_j strictly from M_j (zero self-leakage since diag(A)=0).
    """

    def __init__(self, d: int, hidden_dim: int, mask: torch.Tensor):
        super().__init__()
        self.d = d
        self.register_buffer("mask", mask)
        self.adj_A = nn.Parameter(1e-2 * torch.randn(d, d))
        self.bias = nn.Parameter(torch.zeros(d))
        self.enc_w1 = nn.Linear(1, hidden_dim)
        self.enc_w2 = nn.Linear(hidden_dim, hidden_dim)
        self.dec_w1 = nn.Linear(hidden_dim, hidden_dim)
        self.dec_w2 = nn.Linear(hidden_dim, 1)

    def get_adj(self) -> torch.Tensor:
        return self.adj_A * self.mask

    def forward(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        A = self.get_adj()  # (d, d), diag(A) == 0
        # Per-node nonlinear embedding H: (B, d, H)
        H = F.gelu(self.enc_w1(X.unsqueeze(-1)))
        H = F.gelu(self.enc_w2(H))
        # Graph message passing from parents i -> child j: M[:, j, :] = sum_i A[i, j] * H[:, i, :]
        M = torch.einsum("bdh,dj->bjh", H, A)
        nl_out = self.dec_w2(F.gelu(self.dec_w1(M))).squeeze(-1)
        logits = nl_out + X @ A + self.bias
        return logits, A


def run_dag_gnn(
    X: np.ndarray,
    nodes: List[str],
    mode: str = "tiered",
    w_threshold: float = 0.05,
    hidden_dim: int = 16,
    outer_iters: int = 8,
    inner_epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-2,
    lambda1: float = 0.01,
    seed: int = 42,
) -> Tuple[nx.DiGraph, np.ndarray, Dict]:
    """
    DAG-GNN style neural message-passing causal discovery for binary data (BCE loss),
    with matrix-exponential augmented Lagrangian acyclicity constraint and tier masking.
    """
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n, d = X.shape
    exclude_edges, _ = get_exclude_edges(nodes, mode=mode)
    mask_np = _build_allowed_mask(d, exclude_edges)
    mask_t = torch.tensor(mask_np, dtype=torch.float32, device=device)
    X_t = torch.tensor(X, dtype=torch.float32, device=device)

    model = _DAGGNNModel(d, hidden_dim, mask_t).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    alpha = 0.0
    c_A = 1.0
    h_prev = np.inf

    def _h_expm(A: torch.Tensor) -> torch.Tensor:
        return torch.trace(torch.linalg.matrix_exp(A * A)) - d

    for outer in range(outer_iters):
        for _ep in range(inner_epochs):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                xb = X_t[perm[start : start + batch_size]]
                optimizer.zero_grad()
                logits, A = model(xb)
                # Sum BCE over d variables (mean over batch) to match NOTEARS/DAGMA scale
                bce = F.binary_cross_entropy_with_logits(logits, xb, reduction="mean") * d
                h_val = _h_expm(A)
                l1 = lambda1 * torch.sum(torch.abs(A))
                loss = bce + l1 + alpha * h_val + 0.5 * c_A * h_val * h_val
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

        with torch.no_grad():
            h_cur = float(_h_expm(model.get_adj()).item())
        if h_cur > 0.25 * h_prev:
            c_A = min(c_A * 5.0, 1e6)
        alpha += c_A * h_cur
        h_prev = h_cur
        if outer >= 3 and h_cur <= 1e-6:
            break

    W_raw = model.get_adj().detach().cpu().numpy().astype(np.float64)
    G, proj_stats = enforce_tiers_and_dag(W_raw, nodes, mode=mode, threshold=w_threshold)
    elapsed = round(time.time() - t0, 2)
    meta = {
        "algorithm": "DAG-GNN (binary BCE)",
        "device": str(device),
        "elapsed_sec": elapsed,
        "w_threshold": w_threshold,
        "final_h": float(h_prev),
        "constraint_mode": mode,
        **proj_stats,
    }
    return G, W_raw, meta


# ---------------------------------------------------------------------------
# 5. GES (Greedy Equivalence Search via causal-learn)
# ---------------------------------------------------------------------------
def run_ges(
    X: np.ndarray,
    nodes: List[str],
    mode: str = "tiered",
    maxP: int = 3,
    score_func: str = "local_score_BIC_from_cov",
) -> Tuple[nx.DiGraph, np.ndarray, Dict]:
    t0 = time.time()
    X_in = X.astype(int) if "BDeu" in score_func else X.astype(np.float64)
    kwargs = {"score_func": score_func, "maxP": maxP, "node_names": nodes}
    if score_func == "local_score_BIC_from_cov":
        kwargs["cov"] = np.cov(X_in, rowvar=False)
        kwargs["n"] = X_in.shape[0]
        res = ges(X=None, **kwargs)
    else:
        res = ges(X_in, **kwargs)
    adj_cpdag = res["G"].graph
    G, orient_stats = cpdag_matrix_to_tiered_dag(adj_cpdag, nodes, mode=mode)
    W_bin = nx.to_numpy_array(G, nodelist=nodes, dtype=np.float64)
    elapsed = round(time.time() - t0, 2)
    meta = {
        "algorithm": f"GES ({score_func})",
        "elapsed_sec": elapsed,
        "maxP": maxP,
        "score_func": score_func,
        "constraint_mode": mode,
        **orient_stats,
    }
    return G, W_bin, meta


# ---------------------------------------------------------------------------
# 6. BOSS (Best Order Score Search via causal-learn)
# ---------------------------------------------------------------------------
def run_boss(
    X: np.ndarray,
    nodes: List[str],
    mode: str = "tiered",
    score_func: str = "local_score_BIC_from_cov",
) -> Tuple[nx.DiGraph, np.ndarray, Dict]:
    t0 = time.time()
    X_in = X.astype(int) if "BDeu" in score_func else X.astype(np.float64)
    G_cpdag = boss(
        X_in,
        score_func=score_func,
        verbose=False,
        node_names=nodes,
    )
    adj_cpdag = G_cpdag.graph
    G, orient_stats = cpdag_matrix_to_tiered_dag(adj_cpdag, nodes, mode=mode)
    W_bin = nx.to_numpy_array(G, nodelist=nodes, dtype=np.float64)
    elapsed = round(time.time() - t0, 2)
    meta = {
        "algorithm": f"BOSS ({score_func})",
        "elapsed_sec": elapsed,
        "score_func": score_func,
        "constraint_mode": mode,
        **orient_stats,
    }
    return G, W_bin, meta


# ---------------------------------------------------------------------------
# 7. DirectLiNGAM (with tier prior_knowledge)
# ---------------------------------------------------------------------------
def run_direct_lingam(
    X: np.ndarray,
    nodes: List[str],
    mode: str = "tiered",
    w_threshold: float = 0.05,
    seed: int = 42,
) -> Tuple[nx.DiGraph, np.ndarray, Dict]:
    """
    DirectLiNGAM (Shimizu et al.) with tier prior_knowledge.
    Note: DirectLiNGAM returns adjacency_matrix_ B where B[i, j] != 0 means j -> i,
    so we transpose B to match our W[src, dst] convention.
    """
    t0 = time.time()
    pk = build_lingam_prior_knowledge(nodes, mode=mode)
    # DirectLiNGAM requires continuous float input; we add tiny jitter? No, binary float64 works directly
    model = DirectLiNGAM(random_state=seed, prior_knowledge=pk)
    model.fit(X.astype(np.float64))
    # B[dst, src] -> transpose so W[src, dst]
    W_raw = model.adjacency_matrix_.T
    G, proj_stats = enforce_tiers_and_dag(W_raw, nodes, mode=mode, threshold=w_threshold)
    elapsed = round(time.time() - t0, 2)
    meta = {
        "algorithm": "DirectLiNGAM",
        "elapsed_sec": elapsed,
        "w_threshold": w_threshold,
        "constraint_mode": mode,
        **proj_stats,
    }
    return G, W_raw, meta
