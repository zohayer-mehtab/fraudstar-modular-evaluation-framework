# -*- coding: utf-8 -*-
"""
q1_operational_experiments.py
==============================

Operational-superiority proofs for the Q1 journal pivot:

  Experiment 1 — Adversarial Missingness ("Sensor Failure")
      Zero out an entire raw-feature subset in the TEST set only (simulating
      an upstream feature-provider / API outage at inference time) and
      compare the PR-AUC drop of Attentive-SubTab (Attention Fusion) against
      XGBoost (static axis-aligned splits).

  Experiment 2 — Interpretable Triage ("Case-Study Profiler")
      Load the exported explainability artifacts (z, w, y_test) for seed 42,
      isolate the True Positive fraud cases, and cluster their 4x4
      subset-attention matrices into 3-4 distinct "Attention Profiles" so an
      analyst can see that the model attends to different feature subsets
      for different fraud modi operandi.

Design notes / constraints honored
-----------------------------------
* No model architecture is redefined. Encoder / Decoder / AttentionFusion /
  MeanFusion / ClassifierHead / FocalLoss / risk_contrastive_loss /
  apply_swap_noise / make_subsets / predict / compute_metrics /
  f1_optimal_threshold / METRIC_NAMES / Config / ADAPTERS are all imported
  directly from the main pipeline file.
* The main pipeline (run_one_seed / run_baseline) trains models and returns
  only metrics + probs — it never persists the trained model objects to
  disk, and never returns them to the caller. Since this script needs live
  model objects at inference time (to corrupt the test set and re-predict),
  it reproduces the SAME training loop as run_one_seed/run_baseline's
  xgboost branch, calling out to the exact imported components, and adds
  simple checkpointing (torch .pt / xgboost .json) so repeat runs of this
  script don't retrain from scratch.
* Experiment 2 needs predicted probabilities alongside (z, w, y_test) to
  determine which cases are True Positives. explainability_seed42.npz only
  stores (z, w, y_test) — it does NOT store probs. This script therefore
  also reads plot_data.npz (saved by the main script in the same --out-dir)
  and pulls out the matching `Attentive-SubTab_frac1.0_seed42` probability
  vector. If plot_data.npz / that key isn't available, it falls back to
  training (or loading a cached checkpoint of) Attentive-SubTab itself and
  recomputing test-set probabilities directly, so the experiment still runs
  standalone.

Usage
-----
    python q1_operational_experiments.py --data-dir D:/Datasets/ieee-fraud-detection --out-dir results_v2

    # quick functional smoke test (synthetic data, tiny epochs)
    python q1_operational_experiments.py --smoke-test --out-dir results_v2_smoke

    # pick a different subset to "fail" in Experiment 1 (0-indexed, default 2)
    python q1_operational_experiments.py --corrupt-subset 1
"""

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

# ----------------------------------------------------------------------
# Import EXISTING components from the main pipeline. Nothing about the
# model architecture is redefined here.
# ----------------------------------------------------------------------
from attentive_subtab_v2_core import (
    ADAPTERS,
    Config,
    DEVICE,
    Encoder,
    Decoder,
    AttentionFusion,
    MeanFusion,
    ClassifierHead,
    FocalLoss,
    apply_swap_noise,
    risk_contrastive_loss,
    make_subsets,
    predict,
    compute_metrics,
    f1_optimal_threshold,
    METRIC_NAMES,
)

SEED = 42  # matches the seed the main pipeline uses to export explainability_seed42.npz
OURS_NAME = "Attentive-SubTab"  # naming convention used by main.py for fusion=attention, arch=subtab, non risk-guided


# ======================================================================
# Shared data loading (mirrors main.py's Phase 0 exactly, so splits match)
# ======================================================================
def load_data(cfg):
    X_all, y_all, X_test, y_test, feat_names = ADAPTERS[cfg.dataset](cfg)
    n_val = int(len(X_all) * cfg.val_frac)
    X_tr, y_tr = X_all[:-n_val], y_all[:-n_val]
    X_val, y_val = X_all[-n_val:], y_all[-n_val:]
    return X_tr, y_tr, X_val, y_val, X_test, y_test, feat_names


# ======================================================================
# Train (or load a checkpoint of) Attentive-SubTab and return the LIVE
# model objects — reusing run_one_seed's exact training logic, just
# exposing (encoders, fusion, clf, subsets_t) instead of discarding them.
# ======================================================================
def train_or_load_attentive_subtab(cfg, X_tr, y_tr, X_val, y_val, subsets, ckpt_path, force_retrain=False):
    subsets_t = [torch.from_numpy(s).long().to(DEVICE) for s in subsets]
    latent = cfg.hidden_dim // 2

    encoders = nn.ModuleList([Encoder(len(s), cfg.hidden_dim, cfg.n_resnet_blocks,
                                       cfg.resnet_dropout) for s in subsets]).to(DEVICE)
    fusion = (AttentionFusion(latent, cfg.attn_heads) if cfg.fusion == "attention"
              else MeanFusion()).to(DEVICE)
    clf = ClassifierHead(latent, cfg.clf_hidden, cfg.dropout).to(DEVICE)

    if os.path.exists(ckpt_path) and not force_retrain:
        print(f"    [Attentive-SubTab] Loading cached checkpoint -> {ckpt_path}")
        state = torch.load(ckpt_path, map_location=DEVICE)
        encoders.load_state_dict(state["enc"])
        if state.get("fus") is not None:
            fusion.load_state_dict(state["fus"])
        clf.load_state_dict(state["clf"])
        best_thresh = state["thresh"]
        return encoders, fusion, clf, subsets_t, best_thresh

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    decoders = nn.ModuleList([Decoder(latent, len(s)) for s in subsets]).to(DEVICE)

    # ---- Phase 1: pre-training (identical logic to run_one_seed) ----
    if cfg.use_pretrain:
        print("    [Attentive-SubTab] Pre-training (SSL)...")
        pre_tensors = [torch.from_numpy(X_tr).float(), torch.zeros(len(X_tr))]
        pre_loader = DataLoader(TensorDataset(*pre_tensors), batch_size=cfg.batch_size,
                                 shuffle=True, drop_last=True)
        opt_pre = optim.AdamW(list(encoders.parameters()) + list(decoders.parameters()),
                               lr=cfg.lr, weight_decay=cfg.weight_decay)
        for ep in range(cfg.epochs_pretrain):
            encoders.train(); decoders.train()
            for xb, rb in pre_loader:
                xb = xb.to(DEVICE)
                loss = xb.new_zeros(())
                for i, s in enumerate(subsets_t):
                    sub = xb.index_select(1, s)
                    noisy = apply_swap_noise(sub, cfg.masking_ratio) if cfg.use_swap_noise else sub
                    z = encoders[i](noisy)
                    loss = loss + (decoders[i](z) - sub).pow(2).mean(dim=1).mean()
                opt_pre.zero_grad(); loss.backward(); opt_pre.step()
            if ep == 0 or (ep + 1) % 5 == 0:
                print(f"      pretrain epoch {ep+1}/{cfg.epochs_pretrain}")

    # ---- Phase 2: fine-tuning (identical logic to run_one_seed) ----
    print("    [Attentive-SubTab] Fine-tuning (supervised)...")
    imb = (y_tr == 0).sum() / max(1, (y_tr == 1).sum())
    alpha_pos = (imb / (1.0 + imb)) if cfg.use_imb_weight else 0.5
    criterion = FocalLoss(alpha_pos=alpha_pos, gamma=cfg.focal_gamma)
    ft_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).float()),
                            batch_size=cfg.batch_size, shuffle=True)
    opt = optim.AdamW(list(encoders.parameters()) + list(fusion.parameters()) + list(clf.parameters()),
                       lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs_finetune), eta_min=cfg.lr * 1e-3)

    best_prauc, best_state, best_thresh, since_best = -1.0, None, 0.5, 0
    for ep in range(cfg.epochs_finetune):
        encoders.train(); fusion.train(); clf.train()
        for xb, yb in ft_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            zs = torch.stack([encoders[i](xb.index_select(1, s)) for i, s in enumerate(subsets_t)], dim=1)
            z, _ = fusion(zs)
            loss = criterion(clf(z), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

        probs_val = predict(encoders, fusion, clf, X_val, subsets_t)
        val_prauc = average_precision_score(y_val, probs_val)
        if val_prauc > best_prauc:
            best_prauc, since_best = val_prauc, 0
            best_state = {"enc": copy.deepcopy(encoders.state_dict()),
                          "fus": copy.deepcopy(fusion.state_dict()) if cfg.fusion == "attention" else None,
                          "clf": copy.deepcopy(clf.state_dict())}
            best_thresh = f1_optimal_threshold(y_val, probs_val)
        else:
            since_best += 1
            if since_best >= cfg.early_stop_patience:
                print(f"      early stop at epoch {ep+1}")
                break
        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"      finetune epoch {ep+1}/{cfg.epochs_finetune} | val PR-AUC: {val_prauc:.4f}")

    encoders.load_state_dict(best_state["enc"])
    if best_state["fus"] is not None:
        fusion.load_state_dict(best_state["fus"])
    clf.load_state_dict(best_state["clf"])

    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save({"enc": encoders.state_dict(),
               "fus": fusion.state_dict() if cfg.fusion == "attention" else None,
               "clf": clf.state_dict(),
               "thresh": best_thresh}, ckpt_path)
    print(f"    [Attentive-SubTab] Saved checkpoint -> {ckpt_path}")

    return encoders, fusion, clf, subsets_t, best_thresh


# ======================================================================
# Train (or load a checkpoint of) XGBoost — mirrors run_baseline's
# "xgboost" branch exactly, just persisted + returning the model object.
# ======================================================================
def train_or_load_xgboost(X_tr, y_tr, X_val, y_val, ckpt_path, force_retrain=False):
    import xgboost as xgb

    spw = (y_tr == 0).sum() / max(1, (y_tr == 1).sum())
    model = xgb.XGBClassifier(
        n_estimators=1000, learning_rate=0.05, max_depth=8,
        subsample=0.9, colsample_bytree=0.9, tree_method="hist",
        scale_pos_weight=spw, eval_metric="aucpr",
        early_stopping_rounds=50, random_state=SEED)

    if os.path.exists(ckpt_path) and not force_retrain:
        print(f"    [XGBoost] Loading cached checkpoint -> {ckpt_path}")
        model.load_model(ckpt_path)
    else:
        print("    [XGBoost] Training...")
        try:
            model.set_params(device="cuda")
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        except Exception:
            model.set_params(device="cpu")
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        model.save_model(ckpt_path)
        print(f"    [XGBoost] Saved checkpoint -> {ckpt_path}")

    probs_val = model.predict_proba(X_val)[:, 1]
    best_thresh = f1_optimal_threshold(y_val, probs_val)
    return model, best_thresh


# ======================================================================
# EXPERIMENT 1 — Adversarial Missingness
# ======================================================================
def experiment_1_adversarial_missingness(cfg, subsets, corrupt_idx,
                                          ours_bundle, xgb_bundle,
                                          X_test, y_test, out_dir):
    print("\n" + "=" * 70)
    print(f"EXPERIMENT 1 — Adversarial Missingness (zeroing Subset {corrupt_idx})")
    print("=" * 70)

    encoders, fusion, clf, subsets_t, ours_thresh = ours_bundle
    xgb_model, xgb_thresh = xgb_bundle

    corrupt_cols = subsets[corrupt_idx]
    print(f"    Subset {corrupt_idx} spans {len(corrupt_cols)} raw feature columns "
          f"({100*len(corrupt_cols)/X_test.shape[1]:.1f}% of all features).")

    X_test_corrupt = X_test.copy()
    X_test_corrupt[:, corrupt_cols] = 0.0

    rows = []
    for label, X_eval in [("clean", X_test), ("corrupted", X_test_corrupt)]:
        ours_probs = predict(encoders, fusion, clf, X_eval, subsets_t)
        ours_prauc = average_precision_score(y_test, ours_probs)

        xgb_probs = xgb_model.predict_proba(X_eval)[:, 1]
        xgb_prauc = average_precision_score(y_test, xgb_probs)

        rows.append({"condition": label, "Attentive-SubTab_PR-AUC": ours_prauc,
                     "XGBoost_PR-AUC": xgb_prauc})
        print(f"    [{label:9s}] Attentive-SubTab PR-AUC = {ours_prauc:.4f} | "
              f"XGBoost PR-AUC = {xgb_prauc:.4f}")

    ours_clean, ours_corrupt = rows[0]["Attentive-SubTab_PR-AUC"], rows[1]["Attentive-SubTab_PR-AUC"]
    xgb_clean, xgb_corrupt = rows[0]["XGBoost_PR-AUC"], rows[1]["XGBoost_PR-AUC"]
    ours_drop_pct = 100 * (ours_clean - ours_corrupt) / max(ours_clean, 1e-8)
    xgb_drop_pct = 100 * (xgb_clean - xgb_corrupt) / max(xgb_clean, 1e-8)

    print("\n    --- Summary ---")
    print(f"    Attentive-SubTab PR-AUC drop: {ours_clean:.4f} -> {ours_corrupt:.4f}  "
          f"({ours_drop_pct:+.1f}%)")
    print(f"    XGBoost           PR-AUC drop: {xgb_clean:.4f} -> {xgb_corrupt:.4f}  "
          f"({xgb_drop_pct:+.1f}%)")
    if ours_drop_pct < xgb_drop_pct:
        print(f"    -> Attentive-SubTab degrades {xgb_drop_pct - ours_drop_pct:.1f} points LESS "
              f"than XGBoost under subset failure.")
    else:
        print("    -> XGBoost degraded less than Attentive-SubTab on this run; "
              "no robustness advantage observed for this subset.")

    import pandas as pd
    df = pd.DataFrame(rows)
    df["Attentive-SubTab_drop_pct"] = [0.0, ours_drop_pct]
    df["XGBoost_drop_pct"] = [0.0, xgb_drop_pct]
    out_path = os.path.join(out_dir, "exp1_adversarial_missingness.csv")
    df.to_csv(out_path, index=False)
    print(f"    Saved -> {out_path}")
    return df


# ======================================================================
# EXPERIMENT 2 — Interpretable Triage / Case-Study Profiler
# ======================================================================
def _find_probs_in_plot_data(plot_data, frac=1.0, seed=SEED):
    """Search plot_data.npz keys for the matching Attentive-SubTab probability
    vector, robust to exact frac-string formatting."""
    candidates = [k for k in plot_data.files
                  if OURS_NAME in k and f"seed{seed}" in k and "frac" in k]
    # prefer an exact frac==1.0 match if present
    exact = [k for k in candidates if f"frac{frac}" in k]
    if exact:
        return plot_data[exact[0]], exact[0]
    if candidates:
        return plot_data[candidates[0]], candidates[0]
    return None, None


def experiment_2_interpretable_triage(cfg, out_dir, ours_bundle, X_test, n_profiles=4):
    print("\n" + "=" * 70)
    print("EXPERIMENT 2 — Interpretable Triage (Case-Study Profiler)")
    print("=" * 70)

    expl_path = os.path.join(out_dir, f"explainability_seed{SEED}.npz")
    if not os.path.exists(expl_path):
        raise FileNotFoundError(
            f"Could not find {expl_path}. Run the main pipeline first "
            f"(it exports this file automatically for seed {SEED}, frac 1.0), "
            f"or point --out-dir at the directory that contains it.")

    expl = np.load(expl_path)
    if "w" not in expl.files:
        raise RuntimeError(
            f"{expl_path} was captured with fusion='mean' (no attention weights). "
            f"Re-run the main pipeline with --fusion attention to enable Experiment 2.")
    z = expl["z"]                      # (N, latent) — not needed for the profiling itself, kept for reference
    w = expl["w"]                      # (N, K, K) subset-attention matrices
    y_test = expl["y_test"]            # (N,)
    n, k1, k2 = w.shape
    print(f"    Loaded {expl_path}: {n} test cases, {k1}x{k2} attention matrices.")

    # --- get matching prediction probabilities ---
    plot_data_path = os.path.join(out_dir, "plot_data.npz")
    probs = None
    if os.path.exists(plot_data_path):
        plot_data = np.load(plot_data_path)
        probs, key = _find_probs_in_plot_data(plot_data)
        if probs is not None:
            print(f"    Loaded matching probabilities from plot_data.npz -> key '{key}'")

    if probs is None:
        print("    plot_data.npz missing or no matching key found; "
              "recomputing test-set probabilities from the live Attentive-SubTab model.")
        encoders, fusion, clf, subsets_t, _ = ours_bundle
        probs = predict(encoders, fusion, clf, X_test, subsets_t)

    if len(probs) != n:
        raise RuntimeError(
            f"Probability vector length ({len(probs)}) does not match "
            f"explainability array length ({n}); they must come from the same test split.")

    thresh = f1_optimal_threshold(y_test, probs)
    preds = (probs >= thresh).astype(int)
    tp_mask = (preds == 1) & (y_test == 1)
    tp_idx = np.where(tp_mask)[0]
    print(f"    Threshold (F1-optimal) = {thresh:.4f} | True Positives found: {len(tp_idx)}")

    if len(tp_idx) < n_profiles:
        raise RuntimeError(f"Only {len(tp_idx)} True Positive cases available; "
                            f"need at least {n_profiles} to form distinct profiles.")

    w_tp = w[tp_idx]                              # (n_tp, K, K)
    probs_tp = probs[tp_idx]

    # Profile signature per case: mean attention *received* by each subset
    # (column-average of the attention matrix), i.e. "how much overall
    # representational weight subset s contributed to this transaction's
    # fused embedding."
    profile_vecs = w_tp.mean(axis=1)               # (n_tp, K)

    n_clusters = min(n_profiles, len(tp_idx))
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=SEED)
    cluster_ids = km.fit_predict(profile_vecs)

    print(f"\n    Identified {n_clusters} distinct Attention Profiles among {len(tp_idx)} "
          f"True Positive fraud cases:\n")

    profile_records = []
    for c in range(n_clusters):
        members = np.where(cluster_ids == c)[0]
        centroid = km.cluster_centers_[c]
        dominant_subset = int(np.argmax(centroid))
        # representative case = highest-confidence member of this cluster
        rep_local = members[np.argmax(probs_tp[members])]
        rep_global_idx = int(tp_idx[rep_local])
        rep_conf = float(probs_tp[rep_local])
        rep_matrix = w_tp[rep_local]

        label = chr(ord("A") + c)
        print(f"    --- Profile {label} (n={len(members)}, dominant subset = Subset {dominant_subset}) ---")
        print(f"        Centroid attention-received vector (by subset): "
              f"{np.round(centroid, 3).tolist()}")
        print(f"        Representative case -> test index {rep_global_idx} | "
              f"confidence P(fraud)={rep_conf:.4f}")
        print(f"        Full {k1}x{k2} attention matrix:")
        for row in rep_matrix:
            print("          " + "  ".join(f"{v:.3f}" for v in row))
        print()

        profile_records.append({
            "profile": label,
            "n_members": int(len(members)),
            "dominant_subset": dominant_subset,
            "test_index": rep_global_idx,
            "confidence": rep_conf,
            "centroid_attention_received": centroid.tolist(),
            "attention_matrix": rep_matrix.tolist(),
        })

    out_json = os.path.join(out_dir, "exp2_attention_profiles.json")
    with open(out_json, "w") as f:
        json.dump(profile_records, f, indent=2)
    print(f"    Saved -> {out_json}")

    import pandas as pd
    summary_df = pd.DataFrame([{k: v for k, v in r.items() if k != "attention_matrix"
                               and k != "centroid_attention_received"} for r in profile_records])
    out_csv = os.path.join(out_dir, "exp2_attention_profiles_summary.csv")
    summary_df.to_csv(out_csv, index=False)
    print(f"    Saved -> {out_csv}")

    return profile_records


# ======================================================================
# ORCHESTRATION
# ======================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ieee_cis", choices=list(ADAPTERS))
    ap.add_argument("--data-dir", default="D:/Datasets/ieee-fraud-detection")
    ap.add_argument("--out-dir", default="results_v2",
                     help="Same --out-dir the main pipeline was run with; used both to read "
                          "explainability_seed42.npz / plot_data.npz and to cache checkpoints.")
    ap.add_argument("--corrupt-subset", type=int, default=2,
                     help="0-indexed feature subset to zero out in Experiment 1.")
    ap.add_argument("--n-profiles", type=int, default=4,
                     help="Number of Attention Profiles to extract in Experiment 2 (3-4 typical).")
    ap.add_argument("--force-retrain", action="store_true",
                     help="Ignore any cached checkpoints and retrain both models from scratch.")
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()

    cfg = Config(dataset="smoke" if a.smoke_test else a.dataset, data_dir=a.data_dir,
                out_dir=a.out_dir)
    if a.smoke_test:
        cfg.seeds, cfg.epochs_pretrain, cfg.epochs_finetune, cfg.hidden_dim = [SEED], 2, 4, 128
        cfg.early_stop_patience = 4

    os.makedirs(cfg.out_dir, exist_ok=True)
    print("-" * 70)
    print(f"Device: {DEVICE} | dataset={cfg.dataset} | out_dir={cfg.out_dir}")
    print("-" * 70)

    print("\n--- Loading data (100% label fraction, same split as main pipeline) ---")
    t0 = time.time()
    X_tr, y_tr, X_val, y_val, X_test, y_test, feat_names = load_data(cfg)
    print(f"    Train={len(X_tr)} | Val={len(X_val)} | Test={len(X_test)} | Features={X_tr.shape[1]} "
          f"({time.time()-t0:.1f}s)")

    subsets = make_subsets(X_tr.shape[1], cfg.n_subsets, cfg.subset_overlap)
    if not (0 <= a.corrupt_subset < len(subsets)):
        raise ValueError(f"--corrupt-subset must be in [0, {len(subsets)-1}]")

    ours_ckpt = os.path.join(cfg.out_dir, "checkpoints", f"attentive_subtab_seed{SEED}_frac1.0.pt")
    xgb_ckpt = os.path.join(cfg.out_dir, "checkpoints", f"xgboost_seed{SEED}_frac1.0.json")

    print("\n--- Preparing Attentive-SubTab (100% labels, seed=42) ---")
    ours_bundle = train_or_load_attentive_subtab(
        cfg, X_tr, y_tr, X_val, y_val, subsets, ours_ckpt, force_retrain=a.force_retrain)

    print("\n--- Preparing XGBoost (100% labels, seed=42) ---")
    xgb_bundle = train_or_load_xgboost(
        X_tr, y_tr, X_val, y_val, xgb_ckpt, force_retrain=a.force_retrain)

    experiment_1_adversarial_missingness(
        cfg, subsets, a.corrupt_subset, ours_bundle, xgb_bundle, X_test, y_test, cfg.out_dir)

    experiment_2_interpretable_triage(
        cfg, cfg.out_dir, ours_bundle, X_test, n_profiles=a.n_profiles)

    print("\n" + "=" * 70)
    print("DONE. Operational proofs written to:", cfg.out_dir)
    print("  -> exp1_adversarial_missingness.csv")
    print("  -> exp2_attention_profiles.json")
    print("  -> exp2_attention_profiles_summary.csv")
    print("=" * 70)


if __name__ == "__main__":
    main()
