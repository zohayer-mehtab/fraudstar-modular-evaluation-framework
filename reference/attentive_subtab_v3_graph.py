# -*- coding: utf-8 -*-
"""
Attentive-SubTab v3 Graph Pipeline — (Approach 3)

Incorporates:
  - Approach 3: Graph-Augmented Attentive-SubTab (Batch-local Adjacency & LightGraphSAGE)
  - Q1 Baseline Suite: XGBoost, LightGBM, CatBoost, TabNet, SCARF, VIME, Hyphatia
  - Performance Fixes: AMP, DataLoader Optimizations, Smart Downsampling, Gradient Clipping
"""

import argparse
import copy
import json
import os
import time
import warnings
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
import torch
import glob
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.stats import wilcoxon
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=UserWarning)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================================================================
# 1) CONFIG
# ======================================================================
@dataclass
class Config:
    dataset: str = "ieee_cis"
    data_dir: str = "D:/Datasets/ieee-fraud-detection"
    test_frac: float = 0.20
    val_frac: float = 0.20
    max_missing_frac: float = 0.90

    n_subsets: int = 4
    subset_overlap: float = 0.5
    hidden_dim: int = 1024
    attn_heads: int = 4
    clf_hidden: int = 256
    dropout: float = 0.5
    fusion: str = "attention"
    arch: str = "subtab"

    # Tabular-ResNet encoder
    n_resnet_blocks: int = 2
    resnet_dropout: float = 0.1

    # Graph-Augmented layer
    use_gnn: bool = True
    gnn_layers: int = 1
    gnn_dropout: float = 0.1
    graph_max_group_size: int = 64
    graph_entity_cols: list = field(default_factory=lambda: ["card1", "card2", "addr1"])

    # Increased batch size for performance
    batch_size: int = 4096
    epochs_pretrain: int = 15
    epochs_finetune: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-4
    masking_ratio: float = 0.2
    early_stop_patience: int = 10
    use_pretrain: bool = True
    use_swap_noise: bool = True
    use_imb_weight: bool = True
    focal_gamma: float = 2.0

    risk_guided: bool = False
    risk_recon_beta: float = 1.0
    risk_contrast_lambda: float = 0.5
    risk_disc_beta: float = 1.0
    contrast_temp: float = 0.2

    seeds: list = field(default_factory=lambda: list(range(42, 52)))
    label_fracs: list = field(default_factory=lambda: [1.0])
    run_baselines: bool = True
    out_dir: str = "results_v2"
    smoke_test: bool = False


# ======================================================================
# 2) DATASET ADAPTERS
# ======================================================================

def _leakage_safe_tabular_prep(df, y, time_order_idx, cat_cols, cfg, graph_entity_cols=None):
    df = df.iloc[time_order_idx].reset_index(drop=True)
    y = y.iloc[time_order_idx].reset_index(drop=True).values.astype(np.int64)

    n = len(df)
    n_test = int(n * cfg.test_frac)
    train_slice = slice(0, n - n_test)

    graph_entity_cols = graph_entity_cols or []
    entity_train, entity_test = {}, {}
    for c in graph_entity_cols:
        if c not in df.columns:
            continue
        raw = df[c].astype(str).fillna("missing")
        codes, _ = pd.factorize(raw.values)
        codes = codes.astype(np.int64)
        codes[raw.values == "missing"] = -1
        entity_train[c] = codes[train_slice]
        entity_test[c] = codes[n - n_test:]

    miss = df.iloc[train_slice].isna().mean()
    keep = miss[miss <= cfg.max_missing_frac].index.tolist()
    df = df[keep]
    cat_cols = [c for c in cat_cols if c in keep]
    num_cols = [c for c in keep if c not in cat_cols]

    for c in cat_cols:
        col = df[c].astype(str).fillna("unknown")
        freq = col.iloc[train_slice].value_counts(normalize=True)
        df[c] = col.map(freq).fillna(0.0).astype(np.float32)

    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[num_cols] = df[num_cols].fillna(-1.0)
    mu = df[num_cols].iloc[train_slice].mean()
    sd = df[num_cols].iloc[train_slice].std().replace(0, 1.0)
    df[num_cols] = (df[num_cols] - mu) / sd
    df[num_cols] = df[num_cols].clip(lower=-20.0, upper=20.0)

    X = df.values.astype(np.float32)
    X_train, X_test = X[train_slice], X[n - n_test:]
    y_train, y_test = y[train_slice], y[n - n_test:]

    if hasattr(cfg, 'use_gnn'):
        return X_train, y_train, X_test, y_test, list(df.columns), entity_train, entity_test
    else:
        return X_train, y_train, X_test, y_test, list(df.columns)


def load_ieee_cis(cfg):
    cfg.data_dir = "D:/Datasets/ieee-fraud-detection"
    tt = pd.read_csv(os.path.join(cfg.data_dir, "train_transaction.csv"))
    ti_path = os.path.join(cfg.data_dir, "train_identity.csv")
    if os.path.exists(ti_path):
        ti = pd.read_csv(ti_path)
        df = tt.merge(ti, how="left", on="TransactionID")
    else:
        df = tt
    del tt

    order = np.argsort(df["TransactionDT"].values, kind="stable")
    y = df["isFraud"]

    df["hour"] = (df["TransactionDT"] / 3600.0) % 24
    df["dow"] = (df["TransactionDT"] / 86400.0) % 7
    df = df.drop(columns=["isFraud", "TransactionID", "TransactionDT"])

    cat_cols = [c for c in df.columns if df[c].dtype == object]
    cat_cols += [c for c in ["card1", "card2", "card3", "card5", "addr1", "addr2"]
                 if c in df.columns]

    if hasattr(cfg, 'use_gnn'):
        return _leakage_safe_tabular_prep(df, y, order, cat_cols, cfg,
                                          graph_entity_cols=getattr(cfg, 'graph_entity_cols', None))
    else:
        return _leakage_safe_tabular_prep(df, y, order, cat_cols, cfg)


def load_smoke(cfg, n=20000, d=40, fraud_rate=0.02, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(np.int64)
    X = rng.normal(0, 1, (n, d)).astype(np.float32)
    X[y == 1] += rng.normal(0.8, 0.3, (int(y.sum()), d)).astype(np.float32) * (rng.random(d) > 0.5)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(d)])

    if hasattr(cfg, 'use_gnn'):
        return _leakage_safe_tabular_prep(df, pd.Series(y), np.arange(n), [], cfg, graph_entity_cols=[])
    else:
        return _leakage_safe_tabular_prep(df, pd.Series(y), np.arange(n), [], cfg)


def load_baf(cfg):
    cfg.data_dir = "D:/Datasets/baf-dataset"
    df = pd.read_csv(os.path.join(cfg.data_dir, "Base.csv"))

    order = np.argsort(df["month"].values, kind="stable")
    y = df["fraud_bool"]

    df = df.drop(columns=["fraud_bool"])
    cat_cols = [c for c in df.columns if df[c].dtype == object]

    if hasattr(cfg, 'use_gnn'):
        cfg.graph_entity_cols = []
        return _leakage_safe_tabular_prep(df, y, order, cat_cols, cfg, graph_entity_cols=cfg.graph_entity_cols)
    else:
        return _leakage_safe_tabular_prep(df, y, order, cat_cols, cfg)


def load_paysim(cfg):
    cfg.data_dir = "D:/Datasets/paysim-dataset"
    df = pd.read_csv(os.path.join(cfg.data_dir, "PS_20174392719_1491204439457_log.csv"))

    # Establish full timeline order before touching any rows
    order = np.argsort(df["step"].values, kind="stable")
    df = df.iloc[order].reset_index(drop=True)

    n = len(df)
    n_test = int(n * cfg.test_frac)
    n_all_orig = n - n_test
    n_val = int(n_all_orig * cfg.val_frac)
    n_train = n_all_orig - n_val

    # Smart Downsampling: ONLY downsample the train set to prevent train/test distribution shift
    train_df = df.iloc[:n_train]
    fraud_train = train_df[train_df["isFraud"] == 1]
    legit_train = train_df[train_df["isFraud"] == 0].sample(frac=0.10, random_state=42)
    train_df_ds = pd.concat([fraud_train, legit_train]).sort_index()

    # Recombine downsampled train with untouched validation and test sets
    df = pd.concat([train_df_ds, df.iloc[n_train:]]).reset_index(drop=True)

    # Dynamically adjust fractions so _leakage_safe_tabular_prep & main cut at the exact same chronological boundaries
    new_n = len(df)
    cfg.test_frac = n_test / new_n
    new_n_all = len(train_df_ds) + n_val
    cfg.val_frac = n_val / new_n_all

    y = df["isFraud"]
    df = df.drop(columns=["isFraud", "isFlaggedFraud", "step"])
    cat_cols = ["type"]

    # Timeline is fully sorted and intact here
    new_order = np.arange(new_n)

    if hasattr(cfg, 'use_gnn'):
        cfg.graph_entity_cols = ["nameOrig", "nameDest"]
        return _leakage_safe_tabular_prep(df, y, new_order, cat_cols, cfg, graph_entity_cols=cfg.graph_entity_cols)
    else:
        return _leakage_safe_tabular_prep(df, y, new_order, cat_cols, cfg)


def load_home_credit(cfg):
    cfg.data_dir = "D:/Datasets/home-credit-default-risk"
    df = pd.read_csv(os.path.join(cfg.data_dir, "application_train.csv"))

    # Sort by SK_ID_CURR to approximate chronological order
    order = np.argsort(df["SK_ID_CURR"].values, kind="stable")
    y = df["TARGET"]

    df = df.drop(columns=["TARGET", "SK_ID_CURR"])
    cat_cols = [c for c in df.columns if df[c].dtype == object]

    if hasattr(cfg, 'use_gnn'):
        # For batch-local adjacency in Home Credit, group by shared categorical attributes
        cfg.graph_entity_cols = ["ORGANIZATION_TYPE", "NAME_HOUSING_TYPE"]
        return _leakage_safe_tabular_prep(df, y, order, cat_cols, cfg, graph_entity_cols=cfg.graph_entity_cols)
    else:
        return _leakage_safe_tabular_prep(df, y, order, cat_cols, cfg)


def load_cic_ids(cfg):
    cfg.data_dir = "D:/Datasets/cic_ids"
    # Concatenate all CSVs in the CIC-IDS-2017 directory
    all_files = glob.glob(os.path.join(cfg.data_dir, "*.csv"))
    df_list = []
    for f in all_files:
        temp_df = pd.read_csv(f)
        temp_df.columns = temp_df.columns.str.strip()
        df_list.append(temp_df)
    df = pd.concat(df_list, ignore_index=True)

    # Clean labels: group all attack types into '1', BENIGN into '0'
    y = (df['Label'] != 'BENIGN').astype(np.int64)
    df = df.drop(columns=['Label'])

    # Clean infinite/NaN values common in CIC-IDS
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # In CIC-IDS, chronological order is somewhat preserved within files, we approximate full order
    order = np.arange(len(df))

    cat_cols = [c for c in df.columns if df[c].dtype == object]

    if hasattr(cfg, 'use_gnn'):
        # For batch-local adjacency in CIC-IDS
        cfg.graph_entity_cols = ["Source IP", "Destination IP"] if "Source IP" in df.columns else []
        return _leakage_safe_tabular_prep(df, y, order, cat_cols, cfg, graph_entity_cols=cfg.graph_entity_cols)
    else:
        return _leakage_safe_tabular_prep(df, y, order, cat_cols, cfg)


ADAPTERS = {
    "ieee_cis": load_ieee_cis,
    "smoke": load_smoke,
    "baf": load_baf,
    "paysim": load_paysim,
    "home_credit": load_home_credit,
    "cic_ids": load_cic_ids
}


# ======================================================================
# 3) METRICS
# ======================================================================
def capture_at_top_k(y_true, probs, k_frac):
    n_top = max(1, int(len(probs) * k_frac))
    idx = np.argsort(-probs)[:n_top]
    return y_true[idx].sum() / max(1, y_true.sum())


def precision_at_top_k(y_true, probs, k_frac):
    n_top = max(1, int(len(probs) * k_frac))
    idx = np.argsort(-probs)[:n_top]
    return y_true[idx].mean()


METRIC_NAMES = ["AUROC", "PR-AUC", "Precision", "Recall", "F1", "Macro-F1",
                "MCC", "BalAcc", "Capture@1%", "Capture@5%", "Prec@1%"]


def compute_metrics(y_true, probs, thresh):
    preds = (probs >= thresh).astype(int)
    return np.array([
        roc_auc_score(y_true, probs),
        average_precision_score(y_true, probs),
        precision_score(y_true, preds, zero_division=0),
        recall_score(y_true, preds, zero_division=0),
        f1_score(y_true, preds, zero_division=0),
        f1_score(y_true, preds, average="macro", zero_division=0),
        matthews_corrcoef(y_true, preds),
        balanced_accuracy_score(y_true, preds),
        capture_at_top_k(y_true, probs, 0.01),
        capture_at_top_k(y_true, probs, 0.05),
        precision_at_top_k(y_true, probs, 0.01),
    ])


def f1_optimal_threshold(y_val, probs_val):
    p, r, t = precision_recall_curve(y_val, probs_val)
    f = (2 * p * r) / (p + r + 1e-8)
    ix = int(np.argmax(f))
    return float(t[ix]) if ix < len(t) else 0.5


# ======================================================================
# 4) MODEL (Attentive-SubTab + Graph)
# ======================================================================
class ResNetBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.lin1 = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.lin2 = nn.Linear(dim, dim)

    def forward(self, x):
        h = self.lin1(x)
        h = self.norm(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.lin2(h)
        return x + h


class Encoder(nn.Module):
    def __init__(self, in_dim, hidden, n_blocks=2, dropout=0.1):
        super().__init__()
        self.stem = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([ResNetBlock(hidden, dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden)
        self.act = nn.GELU()
        self.proj = nn.Linear(hidden, hidden // 2)

    def forward(self, x):
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        return self.proj(self.act(h))


class Decoder(nn.Module):
    def __init__(self, latent, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent, latent * 2), nn.BatchNorm1d(latent * 2), nn.LeakyReLU(),
            nn.Linear(latent * 2, out_dim))

    def forward(self, x): return self.net(x)


class AttentionFusion(nn.Module):
    def __init__(self, latent, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(latent, heads, batch_first=True)
        self.norm = nn.LayerNorm(latent)

    def forward(self, z_stack):
        a, w = self.attn(z_stack, z_stack, z_stack)
        return self.norm(z_stack + a).mean(dim=1), w


class MeanFusion(nn.Module):
    def forward(self, z_stack): return z_stack.mean(dim=1), None


def build_batch_edge_index(entity_cols_batch, max_group_size=64, device=DEVICE):
    if not entity_cols_batch:
        return torch.empty((2, 0), dtype=torch.long, device=device)

    B = len(entity_cols_batch[0])
    edges = set()
    for col in entity_cols_batch:
        col = col.numpy() if torch.is_tensor(col) else np.asarray(col)
        groups = {}
        for i in range(B):
            v = int(col[i])
            if v < 0:
                continue
            groups.setdefault(v, []).append(i)
        for idxs in groups.values():
            if len(idxs) < 2:
                continue
            if len(idxs) > max_group_size:
                idxs = idxs[:max_group_size]
            L = len(idxs)
            for a in range(L):
                ia = idxs[a]
                for b in range(a + 1, L):
                    edges.add((ia, idxs[b]))

    if not edges:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    e = np.array(list(edges), dtype=np.int64).T
    edge_index = np.concatenate([e, e[[1, 0]]], axis=1)
    return torch.from_numpy(edge_index).to(device)


class LightGraphSAGE(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.neigh_lin = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.act = nn.LeakyReLU(0.1)
        self.drop = nn.Dropout(dropout)

    def forward(self, z, edge_index):
        num_nodes = z.size(0)
        if edge_index is None or edge_index.numel() == 0:
            agg = torch.zeros_like(z)
        else:
            src, dst = edge_index[0], edge_index[1]
            neigh_sum = torch.zeros_like(z).index_add_(0, dst, z[src])
            ones = torch.ones(src.size(0), device=z.device, dtype=z.dtype)
            deg = torch.zeros(num_nodes, device=z.device, dtype=z.dtype).index_add_(0, dst, ones)
            deg = deg.clamp(min=1.0).unsqueeze(1)
            agg = neigh_sum / deg
        agg = self.drop(self.neigh_lin(agg))
        return self.act(self.norm(z + agg))


class GNNStack(nn.Module):
    def __init__(self, dim, n_layers=1, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([LightGraphSAGE(dim, dropout) for _ in range(n_layers)])

    def forward(self, z, edge_index):
        for layer in self.layers:
            z = layer(z, edge_index)
        return z


class ClassifierHead(nn.Module):
    def __init__(self, latent, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x): return self.net(x).squeeze(-1)


class FocalLoss(nn.Module):
    def __init__(self, alpha_pos=0.75, gamma=2.0):
        super().__init__()
        self.alpha_pos = alpha_pos
        self.gamma = gamma

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha_pos * targets + (1 - self.alpha_pos) * (1 - targets)
        loss = alpha_t * (1 - p_t).clamp(min=1e-6).pow(self.gamma) * ce
        return loss.mean()


def make_subsets(n_features, k, overlap):
    if k == 1: return [np.arange(n_features)]
    subset_size = int(np.ceil(n_features / (k * (1.0 - overlap))))
    subset_size = min(subset_size, n_features)
    stride = max(1, int(subset_size * (1.0 - overlap)))
    subsets, start = [], 0
    for _ in range(k):
        idx = (np.arange(start, start + subset_size)) % n_features
        subsets.append(np.unique(idx) if len(np.unique(idx)) == subset_size else idx)
        start += stride
    return subsets


def apply_swap_noise(x, ratio):
    if ratio <= 0: return x
    B, Fdim = x.shape
    mask = torch.rand((B, Fdim), device=x.device) < ratio
    if not mask.any(): return x
    rand_rows = torch.randint(0, B, (B, Fdim), device=x.device)
    cols = torch.arange(Fdim, device=x.device).unsqueeze(0).expand(B, Fdim)
    out = x.clone()
    out[mask] = x[rand_rows[mask], cols[mask]]
    return out


def risk_contrastive_loss(z1, z2, risk, temp, risk_beta=1.0):
    z1 = z1.float()
    z2 = z2.float()
    risk = risk.float()
    n = z1.size(0)
    z1n = F.normalize(z1, dim=1)
    z2n = F.normalize(z2, dim=1)
    z = torch.cat([z1n, z2n], dim=0)
    sim = (z @ z.T) / temp
    eye = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    sim.masked_fill_(eye, -6e4)

    pos_idx = torch.arange(2 * n, device=z.device)
    pos_idx = (pos_idx + n) % (2 * n)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    per_sample_loss = -log_prob[torch.arange(2 * n, device=z.device), pos_idx]

    w = (1.0 + risk_beta * risk).clamp(min=1e-3)
    w2 = torch.cat([w, w], dim=0)
    return (w2 * per_sample_loss).sum() / w2.sum()


# ======================================================================
# 5) TRAIN / EVAL ONE SEED
# ======================================================================
@torch.no_grad()
def predict(encoders, fusion, clf, X, subsets_t, gnn=None, entity=None, graph_cols=None,
            max_group_size=64, batch=4096, return_artifacts=False):
    encoders.eval();
    fusion.eval();
    clf.eval()
    if gnn is not None: gnn.eval()
    graph_cols = graph_cols or []
    out = []
    z_chunks = [] if return_artifacts else None
    w_chunks = [] if return_artifacts else None

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).float().to(DEVICE)
            zs = torch.stack([encoders[j](xb.index_select(1, s))
                              for j, s in enumerate(subsets_t)], dim=1)
            z, w = fusion(zs)
            if gnn is not None:
                if graph_cols and entity is not None:
                    ent_np = [entity[c][i:i + batch] for c in graph_cols]
                    edge_index = build_batch_edge_index(ent_np, max_group_size, device=DEVICE)
                else:
                    edge_index = torch.empty((2, 0), dtype=torch.long, device=DEVICE)
                z = gnn(z, edge_index)
            out.append(torch.sigmoid(clf(z)).cpu().numpy())
            if return_artifacts:
                z_chunks.append(z.cpu().numpy())
                w_chunks.append(w.cpu().numpy() if w is not None else None)

    probs = np.concatenate(out)
    probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    if not return_artifacts:
        return probs
    z_all = np.concatenate(z_chunks, axis=0)
    w_all = np.concatenate(w_chunks, axis=0) if w_chunks[0] is not None else None
    return probs, z_all, w_all


def run_one_seed(seed, X_tr, y_tr, X_val, y_val, X_test, y_test,
                 subsets, cfg, risk_scores=None, label_frac=1.0, capture_artifacts=False,
                 entity_tr=None, entity_val=None, entity_test=None, graph_cols=None):
    torch.manual_seed(seed);
    np.random.seed(seed)
    subsets_t = [torch.from_numpy(s).long().to(DEVICE) for s in subsets]
    latent = cfg.hidden_dim // 2

    graph_cols = graph_cols or []
    entity_tr = entity_tr or {}
    entity_val = entity_val or {}
    entity_test = entity_test or {}

    encoders = nn.ModuleList([Encoder(len(s), cfg.hidden_dim, cfg.n_resnet_blocks,
                                      cfg.resnet_dropout) for s in subsets]).to(DEVICE)
    decoders = nn.ModuleList([Decoder(latent, len(s)) for s in subsets]).to(DEVICE)
    fusion = (AttentionFusion(latent, cfg.attn_heads) if cfg.fusion == "attention"
              else MeanFusion()).to(DEVICE)
    gnn = GNNStack(latent, cfg.gnn_layers, cfg.gnn_dropout).to(DEVICE) if cfg.use_gnn else None
    clf = ClassifierHead(latent, cfg.clf_hidden, cfg.dropout).to(DEVICE)

    scaler_pre = torch.amp.GradScaler('cuda')
    scaler_ft = torch.amp.GradScaler('cuda')

    # --- PHASE 1: PRE-TRAINING ---
    if cfg.use_pretrain:
        print(f"    [Pre-training] Starting SSL on unlabeled data (Frac: {label_frac})...")
        t_pre_start = time.time()
        pre_tensors = [torch.from_numpy(X_tr).float()]
        if cfg.risk_guided:
            r = torch.from_numpy(risk_scores).float()
            pre_tensors += [r]
        else:
            pre_tensors += [torch.zeros(len(X_tr))]

        pre_loader = DataLoader(TensorDataset(*pre_tensors),
                                batch_size=cfg.batch_size, shuffle=True, drop_last=False,
                                num_workers=4, pin_memory=True)
        opt_pre = optim.AdamW(list(encoders.parameters()) + list(decoders.parameters())
                              + (list(fusion.parameters()) if cfg.risk_guided else []),
                              lr=cfg.lr, weight_decay=cfg.weight_decay)

        for ep in range(cfg.epochs_pretrain):
            ep_start = time.time()
            encoders.train();
            decoders.train();
            fusion.train()
            tot = 0.0
            for xb, rb in pre_loader:
                xb, rb = xb.to(DEVICE), rb.to(DEVICE)
                w = 1.0 + cfg.risk_recon_beta * rb if cfg.risk_guided else None

                opt_pre.zero_grad()
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    loss = xb.new_zeros(())
                    zs_a = []
                    zs_b = [] if cfg.risk_guided else None
                    for i, s in enumerate(subsets_t):
                        sub = xb.index_select(1, s)
                        noisy_a = apply_swap_noise(sub, cfg.masking_ratio) if cfg.use_swap_noise else sub
                        z_a = encoders[i](noisy_a)
                        zs_a.append(z_a)
                        err = (decoders[i](z_a).float() - sub.float()).pow(2).mean(dim=1)
                        loss = loss + ((w * err).mean() if w is not None else err.mean())
                        if cfg.risk_guided:
                            noisy_b = apply_swap_noise(sub, cfg.masking_ratio) if cfg.use_swap_noise else sub
                            zs_b.append(encoders[i](noisy_b))
                    if cfg.risk_guided:
                        zf_a, _ = fusion(torch.stack(zs_a, dim=1))
                        zf_b, _ = fusion(torch.stack(zs_b, dim=1))
                        loss = loss + cfg.risk_contrast_lambda * \
                               risk_contrastive_loss(zf_a, zf_b, rb, cfg.contrast_temp, cfg.risk_disc_beta)

                scaler_pre.scale(loss).backward()
                scaler_pre.unscale_(opt_pre)
                torch.nn.utils.clip_grad_norm_(
                    list(encoders.parameters()) + list(decoders.parameters()) + (
                        list(fusion.parameters()) if cfg.risk_guided else []),
                    max_norm=1.0
                )
                scaler_pre.step(opt_pre)
                scaler_pre.update()
                tot += loss.item()

            if ep == 0 or (ep + 1) % 5 == 0:
                print(
                    f"      Epoch {ep + 1:02d}/{cfg.epochs_pretrain} | Loss: {tot / len(pre_loader):.4f} | Time: {time.time() - ep_start:.1f}s")
        print(f"    [Pre-training] Completed in {time.time() - t_pre_start:.1f}s.")

    # --- PHASE 2: FINE-TUNING ---
    print(f"    [Fine-tuning] Supervised training on validation PR-AUC objective...")
    t_ft_start = time.time()
    if label_frac < 1.0:
        rng = np.random.default_rng(seed)
        pos, neg = np.where(y_tr == 1)[0], np.where(y_tr == 0)[0]
        sel = np.sort(np.concatenate([rng.choice(pos, max(2, int(len(pos) * label_frac)), replace=False),
                                      rng.choice(neg, max(2, int(len(neg) * label_frac)), replace=False)]))
        X_ft, y_ft = X_tr[sel], y_tr[sel]
        entity_ft = {c: v[sel] for c, v in entity_tr.items()}
    else:
        X_ft, y_ft = X_tr, y_tr
        entity_ft = entity_tr

    imb = (y_ft == 0).sum() / max(1, (y_ft == 1).sum())
    alpha_pos = (imb / (1.0 + imb)) if cfg.use_imb_weight else 0.5
    criterion = FocalLoss(alpha_pos=alpha_pos, gamma=cfg.focal_gamma)

    entity_tensors = [torch.from_numpy(entity_ft[c]).long() for c in graph_cols]
    ft_batch_size = min(cfg.batch_size, max(32, len(X_ft) // 10))
    ft_loader = DataLoader(TensorDataset(torch.from_numpy(X_ft).float(),
                                         torch.from_numpy(y_ft).float(),
                                         *entity_tensors),
                           batch_size=ft_batch_size, shuffle=True, drop_last=False,
                           num_workers=4, pin_memory=True)

    opt = optim.AdamW(list(encoders.parameters()) + list(fusion.parameters())
                      + (list(gnn.parameters()) if gnn is not None else [])
                      + list(clf.parameters()), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs_finetune),
                                                 eta_min=cfg.lr * 1e-3)

    best_prauc, best_state, best_thresh, since_best = -1.0, None, 0.5, 0
    for ep in range(cfg.epochs_finetune):
        ep_start = time.time()
        encoders.train();
        fusion.train();
        clf.train()
        if gnn is not None: gnn.train()
        for batch in ft_loader:
            xb, yb = batch[0].to(DEVICE), batch[1].to(DEVICE)
            ent_batch = batch[2:]

            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                zs = torch.stack([encoders[i](xb.index_select(1, s))
                                  for i, s in enumerate(subsets_t)], dim=1)
                z, _ = fusion(zs)
                if gnn is not None:
                    if graph_cols:
                        ent_np = [t.numpy() for t in ent_batch]
                        edge_index = build_batch_edge_index(ent_np, cfg.graph_max_group_size, device=DEVICE)
                    else:
                        edge_index = torch.empty((2, 0), dtype=torch.long, device=DEVICE)
                    z = gnn(z, edge_index)
                loss = criterion(clf(z), yb)

            scaler_ft.scale(loss).backward()
            scaler_ft.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                list(encoders.parameters()) + list(fusion.parameters()) + (
                    list(gnn.parameters()) if gnn is not None else []) + list(clf.parameters()),
                max_norm=1.0
            )
            scaler_ft.step(opt)
            scaler_ft.update()

        sched.step()

        probs_val = predict(encoders, fusion, clf, X_val, subsets_t, gnn, entity_val,
                            graph_cols, cfg.graph_max_group_size, batch=cfg.batch_size)
        val_prauc = average_precision_score(y_val, probs_val)
        if val_prauc > best_prauc:
            best_prauc, since_best = val_prauc, 0
            state_items = [("enc", encoders), ("fus", fusion), ("clf", clf)]
            if gnn is not None:
                state_items.append(("gnn", gnn))
            best_state = {m: copy.deepcopy(o.state_dict()) for m, o in state_items}
            best_thresh = f1_optimal_threshold(y_val, probs_val)
        else:
            since_best += 1
            if since_best >= cfg.early_stop_patience:
                print(f"      Early stop triggered at epoch {ep + 1}.")
                break
        if ep == 0 or (ep + 1) % 5 == 0:
            print(
                f"      Epoch {ep + 1:02d}/{cfg.epochs_finetune} | Val PR-AUC: {val_prauc:.4f} | LR: {sched.get_last_lr()[0]:.2e} | Time: {time.time() - ep_start:.1f}s")
    print(f"    [Fine-tuning] Completed in {time.time() - t_ft_start:.1f}s.")

    encoders.load_state_dict(best_state["enc"])
    if best_state["fus"]: fusion.load_state_dict(best_state["fus"])
    if gnn is not None: gnn.load_state_dict(best_state["gnn"])
    clf.load_state_dict(best_state["clf"])

    if capture_artifacts:
        probs_test, z_test, w_test = predict(encoders, fusion, clf, X_test, subsets_t,
                                             gnn, entity_test, graph_cols, cfg.graph_max_group_size,
                                             batch=cfg.batch_size, return_artifacts=True)
        artifacts = {"z": z_test, "w": w_test}
    else:
        probs_test = predict(encoders, fusion, clf, X_test, subsets_t, gnn, entity_test,
                             graph_cols, cfg.graph_max_group_size, batch=cfg.batch_size)
        artifacts = None
    return compute_metrics(y_test, probs_test, best_thresh), probs_test, artifacts


# ======================================================================
# 6) THRESHOLD-FAIR BASELINES (Strict Q1 Gauntlet)
# ======================================================================
def _nt_xent_loss(z1, z2, temp):
    z1 = z1.float()
    z2 = z2.float()
    n = z1.size(0)
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    sim = (z @ z.T) / temp
    eye = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    sim.masked_fill_(eye, -6e4)
    pos_idx = torch.arange(2 * n, device=z.device)
    pos_idx = (pos_idx + n) % (2 * n)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -log_prob[torch.arange(2 * n, device=z.device), pos_idx].mean()


def train_scarf_baseline(X_tr_full, y_tr_full, X_val, y_val, X_test, seed,
                         corrupt_rate=0.6, temp=0.5,
                         epochs_pretrain=30, epochs_finetune=30,
                         batch_size=4096, lr=1e-3, patience=10):
    torch.manual_seed(seed);
    np.random.seed(seed)
    in_features = X_tr_full.shape[1]

    encoder = nn.Sequential(
        nn.Linear(in_features, 1024), nn.BatchNorm1d(1024), nn.LeakyReLU(),
        nn.Linear(1024, 512), nn.LeakyReLU()
    ).to(DEVICE)
    proj_head = nn.Sequential(
        nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 128)
    ).to(DEVICE)

    scaler = torch.amp.GradScaler('cuda')
    t_pre_start = time.time()
    pre_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_full).float()),
                            batch_size=batch_size, shuffle=True, drop_last=False,
                            num_workers=4, pin_memory=True)
    opt_pre = optim.AdamW(list(encoder.parameters()) + list(proj_head.parameters()), lr=lr)

    best_pre_loss, since_best_pre = float("inf"), 0
    for ep in range(epochs_pretrain):
        ep_start = time.time()
        encoder.train();
        proj_head.train()
        tot = 0.0
        for (xb,) in pre_loader:
            xb = xb.to(DEVICE)
            xb_corrupt = apply_swap_noise(xb, corrupt_rate)

            opt_pre.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                z1 = proj_head(encoder(xb))
                z2 = proj_head(encoder(xb_corrupt))
                loss = _nt_xent_loss(z1, z2, temp)

            scaler.scale(loss).backward()
            scaler.unscale_(opt_pre)
            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(proj_head.parameters()),
                max_norm=1.0
            )
            scaler.step(opt_pre)
            scaler.update()
            tot += loss.item()

        avg_pre_loss = tot / len(pre_loader)
        if avg_pre_loss < best_pre_loss - 1e-5:
            best_pre_loss, since_best_pre = avg_pre_loss, 0
        else:
            since_best_pre += 1
        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"      [SCARF pretrain] Epoch {ep + 1:02d}/{epochs_pretrain} | "
                  f"Loss: {avg_pre_loss:.4f} | Time: {time.time() - ep_start:.1f}s")
        if since_best_pre >= patience:
            print(f"      [SCARF pretrain] Early stop triggered at epoch {ep + 1} (patience={patience}).")
            break
    print(f"    [SCARF] Contrastive pre-training completed in {time.time() - t_pre_start:.1f}s.")

    classifier = nn.Sequential(
        nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 1)
    ).to(DEVICE)

    imb = (y_tr_full == 0).sum() / max(1, (y_tr_full == 1).sum())
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([imb], device=DEVICE))
    opt_ft = optim.AdamW(list(encoder.parameters()) + list(classifier.parameters()), lr=lr)

    ft_batch_size = min(batch_size, max(32, len(X_tr_full) // 10))
    ft_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_full).float(),
                                         torch.from_numpy(y_tr_full).float()),
                           batch_size=ft_batch_size, shuffle=True, drop_last=False, num_workers=4, pin_memory=True)

    best_prauc, best_state, since_best_ft = -1.0, None, 0
    t_ft_start = time.time()
    for ep in range(epochs_finetune):
        ep_start = time.time()
        encoder.train();
        classifier.train()
        for xb, yb in ft_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            opt_ft.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = bce(classifier(encoder(xb)).squeeze(-1).float(), yb.float())

            scaler.scale(loss).backward()
            scaler.unscale_(opt_ft)
            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(classifier.parameters()),
                max_norm=1.0
            )
            scaler.step(opt_ft)
            scaler.update()

        encoder.eval();
        classifier.eval()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            v_probs = torch.sigmoid(classifier(encoder(
                torch.from_numpy(X_val).float().to(DEVICE)))).squeeze(-1).cpu().numpy()
            v_prauc = average_precision_score(y_val, v_probs)
            if v_prauc > best_prauc:
                best_prauc, since_best_ft = v_prauc, 0
                best_state = {"enc": copy.deepcopy(encoder.state_dict()),
                              "clf": copy.deepcopy(classifier.state_dict())}
            else:
                since_best_ft += 1
        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"      [SCARF finetune] Epoch {ep + 1:02d}/{epochs_finetune} | "
                  f"Val PR-AUC: {v_prauc:.4f} | Time: {time.time() - ep_start:.1f}s")
        if since_best_ft >= patience:
            print(f"      [SCARF finetune] Early stop triggered at epoch {ep + 1} (patience={patience}).")
            break
    print(f"    [SCARF] Fine-tuning completed in {time.time() - t_ft_start:.1f}s.")

    encoder.load_state_dict(best_state["enc"])
    classifier.load_state_dict(best_state["clf"])
    encoder.eval();
    classifier.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        val_probs = torch.sigmoid(classifier(encoder(
            torch.from_numpy(X_val).float().to(DEVICE)))).squeeze(-1).cpu().numpy()
        test_probs = torch.sigmoid(classifier(encoder(
            torch.from_numpy(X_test).float().to(DEVICE)))).squeeze(-1).cpu().numpy()

    return val_probs, test_probs


def train_vime_baseline(X_tr_full, y_tr_full, X_val, y_val, X_test, seed,
                        mask_rate=0.3, alpha=2.0,
                        epochs_pretrain=30, epochs_finetune=30,
                        batch_size=4096, lr=1e-3, patience=10):
    """VIME (Value Imputation and Mask Estimator): canonical tabular SSL."""
    torch.manual_seed(seed);
    np.random.seed(seed)
    in_features = X_tr_full.shape[1]

    def apply_vime_noise(x, ratio):
        B, Fdim = x.shape
        mask = torch.rand((B, Fdim), device=x.device) < ratio
        rand_rows = torch.randint(0, B, (B, Fdim), device=x.device)
        cols = torch.arange(Fdim, device=x.device).unsqueeze(0).expand(B, Fdim)
        out = x.clone()
        out[mask] = x[rand_rows[mask], cols[mask]]
        return out, mask.float()

    encoder = nn.Sequential(
        nn.Linear(in_features, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
        nn.Linear(1024, 512), nn.ReLU()
    ).to(DEVICE)

    mask_estimator = nn.Linear(512, in_features).to(DEVICE)
    feature_estimator = nn.Linear(512, in_features).to(DEVICE)

    scaler = torch.amp.GradScaler('cuda')
    t_pre_start = time.time()
    pre_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_full).float()),
                            batch_size=batch_size, shuffle=True, drop_last=False,
                            num_workers=4, pin_memory=True)
    opt_pre = optim.AdamW(
        list(encoder.parameters()) + list(mask_estimator.parameters()) + list(feature_estimator.parameters()), lr=lr)

    best_pre_loss, since_best_pre = float("inf"), 0
    for ep in range(epochs_pretrain):
        ep_start = time.time()
        encoder.train();
        mask_estimator.train();
        feature_estimator.train()
        tot = 0.0
        for (xb,) in pre_loader:
            xb = xb.to(DEVICE)
            xb_corrupt, m_true = apply_vime_noise(xb, mask_rate)

            opt_pre.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                h = encoder(xb_corrupt)
                m_pred = mask_estimator(h)
                x_pred = feature_estimator(h)
                loss_mask = F.binary_cross_entropy_with_logits(m_pred, m_true)
                loss_feat = F.mse_loss(x_pred, xb)
                loss = loss_mask + alpha * loss_feat

            scaler.scale(loss).backward()
            scaler.unscale_(opt_pre)
            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(mask_estimator.parameters()) + list(feature_estimator.parameters()),
                max_norm=1.0
            )
            scaler.step(opt_pre)
            scaler.update()
            tot += loss.item()

        avg_pre_loss = tot / len(pre_loader)
        if avg_pre_loss < best_pre_loss - 1e-5:
            best_pre_loss, since_best_pre = avg_pre_loss, 0
        else:
            since_best_pre += 1
        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"      [VIME pretrain] Epoch {ep + 1:02d}/{epochs_pretrain} | "
                  f"Loss: {avg_pre_loss:.4f} | Time: {time.time() - ep_start:.1f}s")
        if since_best_pre >= patience:
            print(f"      [VIME pretrain] Early stop triggered at epoch {ep + 1}.")
            break
    print(f"    [VIME] Contrastive pre-training completed in {time.time() - t_pre_start:.1f}s.")

    classifier = nn.Sequential(
        nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 1)
    ).to(DEVICE)

    imb = (y_tr_full == 0).sum() / max(1, (y_tr_full == 1).sum())
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([imb], device=DEVICE))
    opt_ft = optim.AdamW(list(encoder.parameters()) + list(classifier.parameters()), lr=lr)

    ft_batch_size = min(batch_size, max(32, len(X_tr_full) // 10))
    ft_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_full).float(),
                                         torch.from_numpy(y_tr_full).float()),
                           batch_size=ft_batch_size, shuffle=True, drop_last=False, num_workers=4, pin_memory=True)

    best_prauc, best_state, since_best_ft = -1.0, None, 0
    t_ft_start = time.time()
    for ep in range(epochs_finetune):
        ep_start = time.time()
        encoder.train();
        classifier.train()
        for xb, yb in ft_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            opt_ft.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = bce(classifier(encoder(xb)).squeeze(-1).float(), yb.float())

            scaler.scale(loss).backward()
            scaler.unscale_(opt_ft)
            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(classifier.parameters()),
                max_norm=1.0
            )
            scaler.step(opt_ft)
            scaler.update()

        encoder.eval();
        classifier.eval()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            v_probs = torch.sigmoid(classifier(encoder(
                torch.from_numpy(X_val).float().to(DEVICE)))).squeeze(-1).cpu().numpy()
            v_prauc = average_precision_score(y_val, v_probs)
            if v_prauc > best_prauc:
                best_prauc, since_best_ft = v_prauc, 0
                best_state = {"enc": copy.deepcopy(encoder.state_dict()),
                              "clf": copy.deepcopy(classifier.state_dict())}
            else:
                since_best_ft += 1
        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"      [VIME finetune] Epoch {ep + 1:02d}/{epochs_finetune} | "
                  f"Val PR-AUC: {v_prauc:.4f} | Time: {time.time() - ep_start:.1f}s")
        if since_best_ft >= patience:
            print(f"      [VIME finetune] Early stop triggered at epoch {ep + 1}.")
            break
    print(f"    [VIME] Fine-tuning completed in {time.time() - t_ft_start:.1f}s.")

    encoder.load_state_dict(best_state["enc"])
    classifier.load_state_dict(best_state["clf"])
    encoder.eval();
    classifier.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        val_probs = torch.sigmoid(classifier(encoder(
            torch.from_numpy(X_val).float().to(DEVICE)))).squeeze(-1).cpu().numpy()
        test_probs = torch.sigmoid(classifier(encoder(
            torch.from_numpy(X_test).float().to(DEVICE)))).squeeze(-1).cpu().numpy()

    return val_probs, test_probs


def train_nn_baseline(model, X_tr, y_tr, X_val, y_val, X_test, seed, epochs=30, batch_size=4096, lr=1e-3, patience=10):
    t_base_start = time.time()
    torch.manual_seed(seed);
    np.random.seed(seed)
    model = model.to(DEVICE)
    imb = (y_tr == 0).sum() / max(1, (y_tr == 1).sum())
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([imb], device=DEVICE))
    opt = optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler('cuda')

    ft_batch_size = min(batch_size, max(32, len(X_tr) // 10))
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).float()),
                              batch_size=ft_batch_size, shuffle=True, drop_last=False, num_workers=4, pin_memory=True)

    best_prauc, best_state, since_best = -1.0, None, 0
    for ep in range(epochs):
        ep_start = time.time()
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = bce(model(xb).squeeze(-1).float(), yb.float())

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()

        model.eval()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            v_probs = torch.sigmoid(model(torch.from_numpy(X_val).float().to(DEVICE))).squeeze(-1).cpu().numpy()
            v_prauc = average_precision_score(y_val, v_probs)
            if v_prauc > best_prauc:
                best_prauc, since_best = v_prauc, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                since_best += 1
        if ep == 0 or (ep + 1) % 5 == 0:
            print(
                f"      Epoch {ep + 1:02d}/{epochs} | Val PR-AUC: {v_prauc:.4f} | Time: {time.time() - ep_start:.1f}s")
        if since_best >= patience:
            print(f"      [Baseline NN] Early stop triggered at epoch {ep + 1} (patience={patience}).")
            break
    print(f"    [Baseline NN] Training completed in {time.time() - t_base_start:.1f}s.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        val_probs = torch.sigmoid(model(torch.from_numpy(X_val).float().to(DEVICE))).squeeze(-1).cpu().numpy()
        test_probs = torch.sigmoid(model(torch.from_numpy(X_test).float().to(DEVICE))).squeeze(-1).cpu().numpy()

    return val_probs, test_probs


def run_baseline(name, seed, X_tr_full, y_tr_full, X_val, y_val, X_test, y_test, label_frac=1.0):
    if label_frac < 1.0:
        rng = np.random.default_rng(seed)
        pos, neg = np.where(y_tr_full == 1)[0], np.where(y_tr_full == 0)[0]
        sel = np.sort(np.concatenate(
            [rng.choice(pos, max(2, int(len(pos) * label_frac)), replace=False),
             rng.choice(neg, max(2, int(len(neg) * label_frac)), replace=False)]))
        X_tr, y_tr = X_tr_full[sel], y_tr_full[sel]
    else:
        X_tr, y_tr = X_tr_full, y_tr_full

    spw = (y_tr == 0).sum() / max(1, (y_tr == 1).sum())
    in_features = X_tr.shape[1]

    if name == "xgboost":
        import xgboost as xgb
        t_xgb_start = time.time()
        model = xgb.XGBClassifier(
            n_estimators=1000, learning_rate=0.05, max_depth=8,
            subsample=0.9, colsample_bytree=0.9, tree_method="hist",
            device="cuda", scale_pos_weight=spw, eval_metric="aucpr",
            early_stopping_rounds=50, random_state=seed)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        print(f"    [XGBoost] Training completed in {time.time() - t_xgb_start:.1f}s.")
        probs_val = model.predict_proba(X_val)[:, 1]
        probs_test = model.predict_proba(X_test)[:, 1]

    elif name == "lightgbm":
        import lightgbm as lgb
        t_lgb_start = time.time()
        model = lgb.LGBMClassifier(
            n_estimators=1000, learning_rate=0.05, num_leaves=63,
            subsample=0.9, colsample_bytree=0.9, scale_pos_weight=spw,
            random_state=seed, n_jobs=-1, verbose=-1)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        print(f"    [LightGBM] Training completed in {time.time() - t_lgb_start:.1f}s.")
        probs_val = model.predict_proba(X_val)[:, 1]
        probs_test = model.predict_proba(X_test)[:, 1]

    elif name == "catboost":
        from catboost import CatBoostClassifier
        t_cat_start = time.time()
        model = CatBoostClassifier(
            iterations=1000, learning_rate=0.05, depth=8,
            scale_pos_weight=spw, random_seed=seed,
            task_type="GPU" if torch.cuda.is_available() else "CPU",
            early_stopping_rounds=50, verbose=0)
        model.fit(X_tr, y_tr, eval_set=(X_val, y_val))
        print(f"    [CatBoost] Training completed in {time.time() - t_cat_start:.1f}s.")
        probs_val = model.predict_proba(X_val)[:, 1]
        probs_test = model.predict_proba(X_test)[:, 1]

    elif name == "hyphatia":
        class HyphatiaModel(nn.Module):
            def __init__(self, in_features):
                super().__init__()
                n_subsets = 2
                subset_overlap = 0.5
                subset_size = int(np.ceil(in_features / (n_subsets * (1.0 - subset_overlap))))
                subset_size = min(subset_size, in_features)
                stride = max(1, int(subset_size * (1.0 - subset_overlap)))
                self.subsets = []
                start = 0
                for _ in range(n_subsets):
                    idx = (np.arange(start, start + subset_size)) % in_features
                    self.subsets.append(torch.from_numpy(idx).long().to(DEVICE))
                    start += stride
                self.encoders = nn.ModuleList([
                    nn.Sequential(
                        nn.Linear(len(self.subsets[i]), 1024),
                        nn.BatchNorm1d(1024),
                        nn.LeakyReLU()
                    ) for i in range(n_subsets)
                ])
                self.classifier = nn.Sequential(
                    nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 1)
                )

            def forward(self, x):
                latents = [self.encoders[i](x.index_select(1, s)) for i, s in enumerate(self.subsets)]
                stacked = torch.stack(latents, dim=1)
                z = stacked.mean(dim=1)
                return self.classifier(z)

        hyphatia_model = HyphatiaModel(in_features)
        probs_val, probs_test = train_nn_baseline(
            hyphatia_model, X_tr, y_tr, X_val, y_val, X_test, seed,
            epochs=50, batch_size=4096, lr=1e-4
        )

    elif name == "tabnet":
        from pytorch_tabnet.tab_model import TabNetClassifier
        t_tab_start = time.time()
        model = TabNetClassifier(
            n_d=32, n_a=32, n_steps=5, gamma=1.5,
            seed=seed, verbose=0,
            device_name="cuda" if torch.cuda.is_available() else "cpu"
        )
        tab_batch = min(4096, max(32, len(X_tr) // 10))
        tab_vbatch = min(256, max(8, tab_batch // 4))
        model.fit(
            X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric=["auc"],
            max_epochs=100, patience=15, batch_size=tab_batch, virtual_batch_size=tab_vbatch,
            weights=1
        )
        print(f"    [TabNet] Training completed in {time.time() - t_tab_start:.1f}s.")
        probs_val = model.predict_proba(X_val)[:, 1]
        probs_test = model.predict_proba(X_test)[:, 1]

    elif name == "scarf":
        t_scarf_start = time.time()
        probs_val, probs_test = train_scarf_baseline(
            X_tr_full, y_tr_full, X_val, y_val, X_test, seed,
            corrupt_rate=0.6, temp=0.5,
            epochs_pretrain=30, epochs_finetune=30,
            batch_size=4096, lr=1e-3
        )
        print(f"    [SCARF] Total training completed in {time.time() - t_scarf_start:.1f}s.")

    elif name == "vime":
        t_vime_start = time.time()
        probs_val, probs_test = train_vime_baseline(
            X_tr_full, y_tr_full, X_val, y_val, X_test, seed,
            mask_rate=0.3, alpha=2.0,
            epochs_pretrain=30, epochs_finetune=30,
            batch_size=4096, lr=1e-3
        )
        print(f"    [VIME] Total training completed in {time.time() - t_vime_start:.1f}s.")

    else:
        raise ValueError(name)

    thresh = f1_optimal_threshold(y_val, probs_val)
    return compute_metrics(y_test, probs_test, thresh), probs_test


# ======================================================================
# 7) ORCHESTRATION
# ======================================================================
def summarize(name, rows):
    arr = np.array(rows)
    return {"model": name,
            **{m: f"{arr[:, i].mean():.4f} ± {arr[:, i].std():.4f}"
               for i, m in enumerate(METRIC_NAMES)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ieee_cis", choices=list(ADAPTERS))
    ap.add_argument("--data-dir", default="D:/Datasets/ieee-fraud-detection")
    ap.add_argument("--out-dir", default="results_v2")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)))
    ap.add_argument("--label-fracs", type=float, nargs="+", default=[1.0])
    ap.add_argument("--risk-guided", action="store_true")
    ap.add_argument("--fusion", default="attention", choices=["attention", "mean"])
    ap.add_argument("--arch", default="subtab", choices=["subtab", "monolithic"])
    ap.add_argument("--no-pretrain", action="store_true")
    ap.add_argument("--no-swap-noise", action="store_true")
    ap.add_argument("--no-imb-weight", action="store_true")
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--epochs-pretrain", type=int, default=15)
    ap.add_argument("--epochs-finetune", type=int, default=50)
    ap.add_argument("--hidden-dim", type=int, default=1024)
    ap.add_argument("--n-resnet-blocks", type=int, default=2)
    ap.add_argument("--resnet-dropout", type=float, default=0.1)
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--risk-disc-beta", type=float, default=1.0)
    ap.add_argument("--no-gnn", action="store_true")
    ap.add_argument("--gnn-layers", type=int, default=1)
    ap.add_argument("--gnn-dropout", type=float, default=0.1)
    ap.add_argument("--graph-max-group-size", type=int, default=64)
    ap.add_argument("--graph-entity-cols", nargs="+", default=["card1", "card2", "addr1"])
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--models", nargs="+", default=["all"],
                    help="Specific models to run: all, ours, xgboost, lightgbm, catboost, tabnet, scarf, vime, hyphatia")
    a = ap.parse_args()

    cfg = Config(dataset="smoke" if a.smoke_test else a.dataset, data_dir=a.data_dir,
                 out_dir=a.out_dir, seeds=a.seeds, label_fracs=a.label_fracs,
                 risk_guided=a.risk_guided, fusion=a.fusion, arch=a.arch,
                 use_pretrain=not a.no_pretrain, use_swap_noise=not a.no_swap_noise,
                 use_imb_weight=not a.no_imb_weight, run_baselines=not a.no_baselines,
                 epochs_pretrain=a.epochs_pretrain, epochs_finetune=a.epochs_finetune,
                 hidden_dim=a.hidden_dim, n_resnet_blocks=a.n_resnet_blocks,
                 resnet_dropout=a.resnet_dropout, focal_gamma=a.focal_gamma,
                 risk_disc_beta=a.risk_disc_beta, smoke_test=a.smoke_test,
                 use_gnn=not a.no_gnn, gnn_layers=a.gnn_layers, gnn_dropout=a.gnn_dropout,
                 graph_max_group_size=a.graph_max_group_size,
                 graph_entity_cols=a.graph_entity_cols)

    if cfg.smoke_test:
        cfg.seeds, cfg.epochs_pretrain, cfg.epochs_finetune, cfg.hidden_dim = [42, 43], 2, 4, 128
        cfg.early_stop_patience = 4
        cfg.batch_size = 128

    os.makedirs(cfg.out_dir, exist_ok=True)
    print("-" * 60)
    print(f"Device: {DEVICE} | dataset={cfg.dataset} | risk_guided={cfg.risk_guided}")
    print(f"fusion={cfg.fusion} | arch={cfg.arch} | use_gnn={cfg.use_gnn} "
          f"(layers={cfg.gnn_layers}, entity_cols={cfg.graph_entity_cols})")
    print("-" * 60)

    print("\n--- [Phase 0] Data Preparation & Loading ---")
    t_data_start = time.time()
    X_all, y_all, X_test, y_test, feat_names, entity_train_all, entity_test = ADAPTERS[cfg.dataset](cfg)
    n_val = int(len(X_all) * cfg.val_frac)
    X_tr, y_tr = X_all[:-n_val], y_all[:-n_val]
    X_val, y_val = X_all[-n_val:], y_all[-n_val:]
    entity_tr = {c: v[:-n_val] for c, v in entity_train_all.items()}
    entity_val = {c: v[-n_val:] for c, v in entity_train_all.items()}
    graph_cols = list(entity_train_all.keys())
    print(f"    Train={len(X_tr)} ({y_tr.mean():.4%} fraud)")
    print(f"    Val={len(X_val)} ({y_val.mean():.4%} fraud)")
    print(f"    Test={len(X_test)} ({y_test.mean():.4%} fraud)")
    print(f"    Features={X_tr.shape[1]}")
    if cfg.use_gnn:
        print(f"    Graph entity columns available: "
              f"{graph_cols if graph_cols else 'NONE (GNN will run with empty batch adjacency)'}")
    print(f"--- Data Preparation Completed in {time.time() - t_data_start:.1f}s ---\n")

    k = 1 if cfg.arch == "monolithic" else cfg.n_subsets
    subsets = make_subsets(X_tr.shape[1], k, cfg.subset_overlap)

    risk = None
    if cfg.risk_guided:
        print("--- [Phase 0.5] Fitting IsolationForest Risk Estimator ---")
        t_risk_start = time.time()
        iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=-1,
                              max_samples=min(len(X_tr), 100_000)).fit(X_tr)
        s = -iso.score_samples(X_tr)
        lo, hi = np.percentile(s, [1, 99])
        s_clipped = np.clip(s, lo, hi)
        risk = ((s_clipped - lo) / max(hi - lo, 1e-6)).astype(np.float32)
        print(f"    Risk score stats: min={risk.min():.4f} median={np.median(risk):.4f} "
              f"mean={risk.mean():.4f} max={risk.max():.4f}")
        print(f"--- Risk Estimation Completed in {time.time() - t_risk_start:.1f}s ---\n")

    # --- STATE LOADING LOGIC ---
    res_path = os.path.join(cfg.out_dir, "results_summary.csv")
    stats_path = os.path.join(cfg.out_dir, "significance_tests.csv")
    json_path = os.path.join(cfg.out_dir, "per_seed_raw.json")
    npz_path = os.path.join(cfg.out_dir, "plot_data.npz")

    per_seed = {}
    plot_data = {"y_test": y_test}

    if os.path.exists(json_path):
        print(f"[*] Found existing checkpoint at {json_path}. Loading state...")
        with open(json_path, "r") as f:
            saved_state = json.load(f)
            raw = saved_state.get("per_seed", {})
            for k_str, v in raw.items():
                name, frac_str = k_str.split("|frac=")
                per_seed[(name, float(frac_str))] = v

    if os.path.exists(npz_path):
        with np.load(npz_path, allow_pickle=True) as loaded_npz:
            for file_k in loaded_npz.files:
                plot_data[file_k] = loaded_npz[file_k]

    def save_state():
        # 1. Save JSON
        raw_out = {f"{kk[0]}|frac={kk[1]}": np.array(v).tolist() for kk, v in per_seed.items()}
        with open(json_path, "w") as f:
            json.dump({"config": asdict(cfg), "metric_names": METRIC_NAMES, "per_seed": raw_out}, f, indent=1)

        # 2. Save NPZ Plot Data
        np.savez_compressed(npz_path, **plot_data)

        # 3. Save Summary CSV
        all_rows = []
        for (m_name, f_), rows in per_seed.items():
            all_rows.append({"label_frac": f_, "seeds_completed": len(rows), **summarize(m_name, rows)})
        pd.DataFrame(all_rows).to_csv(res_path, index=False)

        # 4. Save Significance Tests
        stats = []
        for f_val in cfg.label_fracs:
            ours_key = next((kk for kk in per_seed if kk[1] == f_val and "Attentive-SubTab" in kk[0]), None)
            if ours_key is None: continue
            ours = np.array(per_seed[ours_key])
            for (m_name, f2_), rows in per_seed.items():
                if f2_ != f_val or m_name == ours_key[0]: continue
                other = np.array(rows)
                min_len = min(len(ours), len(other))
                if min_len < 3: continue

                for mi, mname in [(1, "PR-AUC"), (8, "Capture@1%"), (3, "Recall")]:
                    try:
                        p = wilcoxon(ours[:min_len, mi], other[:min_len, mi]).pvalue
                    except ValueError:
                        p = 1.0
                    stats.append({"label_frac": f_val, "vs": m_name, "metric": mname, "n_seeds": min_len,
                                  "ours_mean": round(ours[:min_len, mi].mean(), 4),
                                  "theirs_mean": round(other[:min_len, mi].mean(), 4),
                                  "wilcoxon_p": round(p, 5)})
        if len(stats) > 0:
            pd.DataFrame(stats).to_csv(stats_path, index=False)

    # --- EXECUTION ---
    target_models = [m.lower() for m in a.models]
    run_all = "all" in target_models

    for frac in cfg.label_fracs:
        ours_name = ("RiskGuided-" if cfg.risk_guided else "") + \
                    ("Graph-" if cfg.use_gnn else "") + "Attentive-SubTab" \
                    + ("" if cfg.fusion == "attention" else "(mean-pool)") \
                    + ("" if cfg.arch == "subtab" else "(monolithic)")

        if run_all or "ours" in target_models or "attentive-subtab" in target_models:
            for seed_idx, seed in enumerate(cfg.seeds):
                if (ours_name, frac) in per_seed and len(per_seed[(ours_name, frac)]) > seed_idx:
                    print(f"    [Skipping] {ours_name} (Seed {seed}) already completed.")
                    continue

                t0 = time.time()
                print("=" * 60)
                print(f"=== {ours_name} | Label Frac: {frac} | Seed: {seed} ===")
                print("=" * 60)
                capture = (frac == cfg.label_fracs[0]) and (seed == cfg.seeds[0])
                m, probs, artifacts = run_one_seed(seed, X_tr, y_tr, X_val, y_val, X_test, y_test,
                                                   subsets, cfg, risk, frac, capture_artifacts=capture,
                                                   entity_tr=entity_tr, entity_val=entity_val,
                                                   entity_test=entity_test, graph_cols=graph_cols)

                per_seed.setdefault((ours_name, frac), []).append(m)
                plot_data[f"{ours_name}_frac{frac}_seed{seed}"] = probs

                if capture and artifacts is not None:
                    expl_path = os.path.join(cfg.out_dir, f"explainability_seed{seed}.npz")
                    expl_payload = {"z": artifacts["z"], "y_test": y_test}
                    if artifacts["w"] is not None:
                        expl_payload["w"] = artifacts["w"]
                    np.savez_compressed(expl_path, **expl_payload)
                    print(f"    [Explainability] Saved -> {expl_path}")

                save_state()  # SAVE CHECKPOINT
                print(f"\n>>> Total Seed {seed} Time: {time.time() - t0:.1f}s")
                print(f">>> Result -> PR-AUC: {m[1]:.4f} | AUROC: {m[0]:.4f} | Capture@1%: {m[8]:.4f}\n")

        if cfg.run_baselines:
            print("\n" + "=" * 60)
            print(f"=== EVALUATING BASELINES | Label Frac: {frac} ===")
            print("=" * 60)
            baseline_list = ["xgboost", "lightgbm", "catboost", "tabnet", "scarf", "vime", "hyphatia"]

            for bl in baseline_list:
                if run_all or bl in target_models:
                    for seed_idx, seed in enumerate(cfg.seeds):
                        if (bl, frac) in per_seed and len(per_seed[(bl, frac)]) > seed_idx:
                            print(f"    [Skipping] {bl} (Seed {seed}) already completed.")
                            continue

                        try:
                            t_bl_start = time.time()
                            print(f"\n  Starting {bl} (Seed: {seed})...")
                            m, probs = run_baseline(bl, seed, X_tr, y_tr, X_val, y_val, X_test, y_test, frac)

                            per_seed.setdefault((bl, frac), []).append(m)
                            plot_data[f"{bl}_frac{frac}_seed{seed}"] = probs
                            save_state()  # SAVE CHECKPOINT
                            print(
                                f"  {bl} (Seed {seed}) Finished in {time.time() - t_bl_start:.1f}s. PR-AUC: {m[1]:.4f}")
                        except Exception as e:
                            print(f"  [ERROR] baseline {bl} failed: {e}")
                            break  # Skip remaining seeds for this baseline

                    if (bl, frac) in per_seed:
                        mm = np.array(per_seed[(bl, frac)])
                        print(f"\n[{bl} Summary | Frac={frac} | Seeds={len(mm)}] -> PR-AUC={mm[:, 1].mean():.4f}\n")

    print("\n" + "=" * 60)
    print("===== FINAL RESULTS SAVED TO DISK =====")
    print("=" * 60)
    print(f"Check {res_path} for full aggregated metrics.\n")


if __name__ == "__main__":
    main()