import os
import math
import random
from pathlib import Path
import json

import mne
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold #, StratifiedGroupKFold # is currently ignored since my current dataset only has unique eeg_id and no patient_id
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_curve
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


# Configurations
MANIFEST_CSV = "/IESS/manifest.csv"  # path to your manifest.csv file
OUTPUT_DIR = "/IESS/output"  # path to your output directory
CACHE_DIR = "/IESS/cache"  # path to your cache directory
N_SPLITS = 5
N_REPEATS = 3 # for repeated stratified group k-fold, set to 0 or 1 for regular stratified group k-fold
RANDOM_STATE = 42

TARGET_SFREQ = 256
L_FREQ = 0.5
H_FREQ = 70.0

WINDOW_SEC = 8.0
STRIDE_SEC = 4.0

TRIM_START_SEC = 30.0
TRIM_END_SEC = 30.0

EPOCHS = 50
LR = 1e-4
WEIGHT_DECAY = 5e-4
BATCH_SIZE = 1
TOPK_FRAC = 0.05 # fraction of top windows to use for MIL pooling, set to 0 to use all windows (mean pooling)

USE_NOTCH = False
NOTCH_FREQ = 60.0

PATIENCE = 8
MIN_SPEC_FOR_SELECTION = 0.70
SENS_WEIGHT = 0.7
SPEC_WEIGHT = 0.3
USE_WEIGHTED_SAMPLER = True

USE_SCHEDULER = True
SCHED_FACTOR = 0.5
SCHED_PATIENCE = 5
SCHED_MIN_LR = 1e-6

# using standard 10-20 system 19-channel 
TARGET_CHANNELS = ['FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
                   'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'FZ', 'CZ', 'PZ'
]

# alias map for naming consistency
# ALIAS_MAP = {
#     'Fp1': ['Fp1', 'Fp1-A1', 'Fp1-A2'],
#     'Fp2': ['Fp2', 'Fp2-A1', 'Fp2-A2'],
#     'F3': ['F3', 'F3-A1', 'F3-A2'],
#     'F4': ['F4', 'F4-A1', 'F4-A2'],
#     'C3': ['C3', 'C3-A1', 'C3-A2'],
#     'C4': ['C4', 'C4-A1', 'C4-A2'],
#     'P3': ['P3', 'P3-A1', 'P3-A2'],
#     'P4': ['P4', 'P4-A1', 'P4-A2'],
#     'O1': ['O1', 'O1-A1', 'O1-A2'],
#     'O2': ['O2', 'O2-A1', 'O2-A2'],
#     'F7': ['F7', 'F7-A1', 'F7-A2'],
#     'F8': ['F8', 'F8-A1', 'F8-A2'],
#     'T3': ['T3', 'T3-A1', 'T3-A2'],
#     'T4': ['T4', 'T4-A1', 'T4-A2'],
#     'T5': ['T5', 'T5-A1', 'T5-A2'],
#     'T6': ['T6', 'T6-A1', 'T6-A2'],
#     'Fz': ['Fz', 'Fz-A1', 'Fz-A2'],
#     'Cz': ['Cz', 'Cz-A1', 'Cz-A2'],
#     'Pz': ['Pz', 'Pz-A1', 'Pz-A2']
# }
ALIAS_MAP = {
    "T7": "T3",
    "T8": "T4",
    "P7": "T5",
    "P8": "T6",
    "Fz": "FZ",
    "Cz": "CZ",
    "Pz": "PZ",
    "Fp1": "FP1",
    "Fp2": "FP2",
}

# tools

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)

# I keep this out of the loop since my current EEG files are already inspected and have 19 standard channels.
# for further datasets, we may need to sanitize channel names to ensure consistency with TARGET_CHANNELS.
# def sanitize_channel_names(ch_names):
#     sanitized = []
#     for ch in ch_names:
#         if ch in TARGET_CHANNELS:
#             sanitized.append(ch)
#         elif ch in ALIAS_MAP:
#             alias = ALIAS_MAP[ch]
#             if alias in TARGET_CHANNELS:
#                 sanitized.append(alias)
#             else:
#                 sanitized.append(ch)  # keep original if alias not in target
#         else:
#             sanitized.append(ch)  # keep original if no match
#     return sanitized

def load_raw(file_path:Path):
    raw = mne.io.read_raw(file_path, preload=True, verbose=False)
    # If sanitization is needed
    # raw = sanitize_channel_names(raw)
    return raw

def preprocess_raw(raw, target_channels=TARGET_CHANNELS, target_sfreq=TARGET_SFREQ, 
                   l_freq=L_FREQ, h_freq=H_FREQ, notch_freq=NOTCH_FREQ, use_notch=USE_NOTCH, 
                   trim_start_sec=TRIM_START_SEC, trim_end_sec=TRIM_END_SEC):
    raw = raw.copy()

    total_dur = raw.times[-1]
    tmin = trim_start_sec
    tmax = total_dur - trim_end_sec
    if tmax > tmin + 5:
        raw.crop(tmin=tmin, tmax=tmax)
    
    raw.resample(target_sfreq, npad="auto")
    raw.filter(l_freq, h_freq, fir_design='firwin', skip_by_annotation='edge')
    if use_notch:
        raw.notch_filter(notch_freq, fir_design='firwin')
    
    # the following line could be removed since it is addressed by the for loop below, but it is kept here for efficiency since my files already have the 19 channels.
    # raw.pick_channels(target_channels)

    data = raw.get_data()
    ch_names = [ch.upper() for ch in raw.ch_names]

    out = np.zeros((len(target_channels), data.shape[1]), dtype=np.float32)
    
    for i, ch in enumerate(target_channels):
        if ch in ch_names:
            idx = ch_names.index(ch)
            out[i] = data[idx]
        else:
            # missing channels are left as zeros
            pass

    # per_channel normalization
    mean = out.mean(axis=1, keepdims=True)
    std = out.std(axis=1, keepdims=True) + 1e-8
    out = (out - mean) / std

    return out

def make_windows(data, window_sec=WINDOW_SEC, stride_sec=STRIDE_SEC, sfreq=TARGET_SFREQ):
    window = int(window_sec * sfreq)
    stride = int(stride_sec * sfreq)
    
    n_channels, n_samples = data.shape
    windows = []

    if n_samples < window:
        # pad with zeros if too short
        padded = np.zeros((n_channels, window), dtype=np.float32)
        padded[:, :n_samples] = data
        return np.stack([padded], axis=0)

    for start in range(0, n_samples - window + 1, stride):
        end = start + window
        windows.append(data[:, start:end].astype(np.float32))

    return np.stack(windows, axis=0) # [W, C, T]

# add cache to precompute once and speeed up subsequent epochs. This is really helpful since I have a heavy preprocessing pipeline.
def build_cache(manifest_csv=MANIFEST_CSV, cache_dir=CACHE_DIR):
    ensure_dir(cache_dir)
    bags_dir = os.path.join(cache_dir, "bags")
    ensure_dir(bags_dir)

    df = pd.read_csv(manifest_csv)
    rows = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Caching EEGs"):
        eeg_id = row["eeg_id"]
        file_path = row["file_path"]
        label = int(row["label"])

        bag_path = os.path.join(bags_dir, f"{eeg_id}.npy")

        # skip if already cached
        if not os.path.exists(bag_path):
            raw = load_raw(file_path)
            data = preprocess_raw(raw)
            windows = make_windows(data)   # [W, C, T]
            np.save(bag_path, windows.astype(np.float32))

        rows.append({
            "eeg_id": eeg_id,
            "bag_path": bag_path,
            "label": label
        })

    cached_manifest = pd.DataFrame(rows)
    cached_manifest_path = os.path.join(cache_dir, "cached_manifest.csv")
    cached_manifest.to_csv(cached_manifest_path, index=False)

    meta = {
        "target_channels": TARGET_CHANNELS,
        "target_sfreq": TARGET_SFREQ,
        "window_sec": WINDOW_SEC,
        "stride_sec": STRIDE_SEC,
        "trim_start_sec": TRIM_START_SEC,
        "trim_end_sec": TRIM_END_SEC,
        "l_freq": L_FREQ,
        "h_freq": H_FREQ,
    }
    with open(os.path.join(cache_dir, "cache_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved cached manifest to: {cached_manifest_path}")

# Dataset

class CachedEEGBagDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        windows = np.load(row["bag_path"], mmap_mode=None).astype(np.float32)  # ensure contiguous for PyTorch


        return {
            "windows": torch.tensor(windows, dtype=torch.float32),
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "eeg_id": row["eeg_id"]
        }
    

# Model

class WindowEncoder(nn.Module):
    def __init__(self, n_channels=19, feat_dim=128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )

        self.proj = nn.Linear(128, feat_dim)

    def forward(self, x):
        # x: [W, C, T]
        x = self.net(x)            # [W, 128, 1]
        x = x.squeeze(-1)          # [W, 128]
        x = self.proj(x)           # [W, feat_dim]
        return x


class MILTopKClassifier(nn.Module):
    def __init__(self, n_channels=19, feat_dim=128, topk_frac=0.2):
        super().__init__()
        self.encoder = WindowEncoder(n_channels=n_channels, feat_dim=feat_dim)
        self.instance_head = nn.Linear(feat_dim, 1)
        self.topk_frac = topk_frac

    def forward(self, windows):
        # windows: [W, C, T]
        feats = self.encoder(windows)                    # [W, D]
        window_logits = self.instance_head(feats).squeeze(1)  # [W]

        if self.topk_frac <= 0:
            eeg_logit = window_logits.mean()
        else:
            k = max(1, math.ceil(len(window_logits) * self.topk_frac))
            topk_vals = torch.topk(window_logits, k=k).values
            eeg_logit = topk_vals.mean()

        return eeg_logit, window_logits
    
# Training / Evaluation

def collate_single(batch):
    # batch_size is 1, so just unwrap
    return batch[0]


def compute_metrics(y_true, y_prob, threshold):
    y_pred = [1 if p >= threshold else 0 for p in y_prob]

    auc = roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else np.nan
    acc = accuracy_score(y_true, y_pred)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    return {
        "auc": auc,
        "acc": acc,
        "sensitivity": sens,
        "specificity": spec,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp
    }


def run_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    losses = []

    for batch in tqdm(loader, leave=False):
        windows = batch["windows"].to(device, non_blocking=True)   # [W, C, T]
        label = batch["label"].to(device, non_blocking=True).view(1)

        optimizer.zero_grad()
        eeg_logit, _ = model(windows)
        loss = criterion(eeg_logit.view(1), label)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    return float(np.mean(losses))


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    losses = []
    y_true, y_prob, ids = [], [], []

    for batch in tqdm(loader, leave=False):
        windows = batch["windows"].to(device, non_blocking=True)   # [W, C, T]
        label = batch["label"].to(device, non_blocking=True).view(1)

        eeg_logit, _ = model(windows)
        loss = criterion(eeg_logit.view(1), label)

        prob = torch.sigmoid(eeg_logit).item()

        losses.append(loss.item())
        y_true.append(int(label.item()))
        y_prob.append(prob)
        ids.append(batch["eeg_id"])

    # I will find the best threshold after all folds are done, --- IGNORE --- for now we can just compute metrics at 0.5 threshold for monitoring.
    # metrics = compute_metrics(y_true, y_prob, threshold=0.5)
    # metrics["loss"] = float(np.mean(losses))
    
    return y_true, y_prob, ids, float(np.mean(losses)) # metrics, y_true, y_prob, ids; --- IGNORE --- since I will find the best threshold after all folds are done, I will return the raw metrics without sensitivity and specificity for now, and compute them later with the best threshold.

def find_best_threshold(y_true, y_prob, min_spec=0.70, sens_weight=0.7, spec_weight=0.3):
    thresholds = np.arange(0.10, 0.91, 0.02)

    best_thr = 0.5
    best_metrics = None
    best_score = -1.0

    # first try thresholds that satisfy minimum specificity
    for thr in thresholds:
        metrics = compute_metrics(y_true, y_prob, threshold=thr)
        if metrics["specificity"] >= min_spec:
            score = sens_weight * metrics["sensitivity"] + spec_weight * metrics["specificity"]
            if score > best_score:
                best_score = score
                best_thr = thr
                best_metrics = metrics

    # fallback if none satisfy min specificity
    if best_metrics is None:
        for thr in thresholds:
            metrics = compute_metrics(y_true, y_prob, threshold=thr)
            score = sens_weight * metrics["sensitivity"] + spec_weight * metrics["specificity"]
            if score > best_score:
                best_score = score
                best_thr = thr
                best_metrics = metrics

    return best_thr, best_metrics, best_score

def main():
    seed_everything(RANDOM_STATE)
    ensure_dir(CACHE_DIR)
    ensure_dir(OUTPUT_DIR)
    ensure_dir(os.path.join(OUTPUT_DIR, "checkpoints"))
    ensure_dir(os.path.join(OUTPUT_DIR, "predictions"))

    build_cache()  # build cache before loading manifest

    cached_manifest_path = os.path.join(CACHE_DIR, "cached_manifest.csv")
    df = pd.read_csv(cached_manifest_path)
    assert {"eeg_id", "bag_path", "label"}.issubset(df.columns)

    # if you have a patient_id column, use that instead
    # groups = df["eeg_id"].values --- IGNORE --- because each eeg_id is a unique recording and I wanted to use stratified K-fold without grouping.
    y = df["label"].values

    if N_REPEATS > 1:
        splitter = RepeatedStratifiedKFold(
            n_splits=N_SPLITS, 
            n_repeats=N_REPEATS, 
            random_state=RANDOM_STATE)
    else:
        splitter = StratifiedKFold(
            n_splits=N_SPLITS, 
            shuffle=True, 
            random_state=RANDOM_STATE) # since I am now use repeated stratified k-fold, it is ignored.

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    all_fold_metrics = []
    all_preds = []

    # class weighting
    n_pos = int(df["label"].sum())
    n_neg = len(df) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(device)

    for split_idx, (train_idx, val_idx) in enumerate(splitter.split(df, y), start=1):
        repeat = (split_idx - 1) // N_SPLITS + 1
        fold = (split_idx - 1) % N_SPLITS + 1
        print(f"\n===== Repeat {repeat}/{N_REPEATS} | Fold {fold}/{N_SPLITS} =====")

        train_df = df.iloc[train_idx].copy()
        val_df = df.iloc[val_idx].copy()

        train_ds = CachedEEGBagDataset(train_df)
        val_ds = CachedEEGBagDataset(val_df)

        if USE_WEIGHTED_SAMPLER:
            # compute sample weights for training set
            train_labels = train_df["label"]
            class_counts = train_labels.value_counts().sort_index().to_dict()  # [neg_count, pos_count]
            sample_weights = train_df["label"].map(lambda x: 1.0 / (class_counts[x] + 1e-8)).to_numpy(copy=True, dtype=np.float64)
            sampler = WeightedRandomSampler(
                weights = torch.as_tensor(sample_weights, dtype=torch.double),
                num_samples=len(sample_weights), 
                replacement=True)
        else:
            sampler = None

        train_loader = DataLoader(train_ds, 
                                  batch_size=BATCH_SIZE, 
                                  shuffle=(sampler is None),
                                  sampler=sampler,
                                  collate_fn=collate_single, 
                                  pin_memory=(device.type == "cuda"),
                                  num_workers=4,
                                  persistent_workers=True)
        
        val_loader = DataLoader(val_ds, 
                                batch_size=BATCH_SIZE, 
                                shuffle=False, 
                                collate_fn=collate_single, 
                                pin_memory=(device.type == "cuda"),
                                num_workers=4,
                                persistent_workers=True)


        model = MILTopKClassifier(
            n_channels=len(TARGET_CHANNELS),
            feat_dim=128,
            topk_frac=TOPK_FRAC
        ).to(device)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

        if USE_SCHEDULER:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 
                mode="max", 
                factor=SCHED_FACTOR, 
                patience=SCHED_PATIENCE, 
                min_lr=SCHED_MIN_LR)
        else:
            scheduler = None

        best_score = -1.0
        best_auc = -1.0
        best_path = os.path.join(OUTPUT_DIR, "checkpoints", f"best_repeat{repeat}_fold{fold}.pt")
        epochs_without_improve = 0

        for epoch in range(1, EPOCHS + 1):
            train_loss = run_one_epoch(model, train_loader, optimizer, criterion, device)
            y_true, y_prob, ids, val_loss = evaluate(model, val_loader, criterion, device)

            # TODO(final): Prefer one global decision threshold selected once from pooled OOF validation predictions.
            # Current training-time selection is fold-specific and mainly for monitoring/model selection.
            best_thr, val_metrics, current_score = find_best_threshold(
                y_true, y_prob,
                min_spec=MIN_SPEC_FOR_SELECTION,
                sens_weight=SENS_WEIGHT,
                spec_weight=SPEC_WEIGHT
            )
            val_metrics["loss"] = val_loss

            print(
                f"Repeat {repeat}/{N_REPEATS} | Fold {fold}/{N_SPLITS} | Epoch {epoch:02d} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | "
                f"val_auc={val_metrics['auc']:.4f} | "
                f"sens={val_metrics['sensitivity']:.3f} | "
                f"spec={val_metrics['specificity']:.3f} | "
                f"thr={best_thr:.2f}"
            )

            if scheduler is not None:
                scheduler.step(current_score)

            if current_score > best_score:
                best_score = current_score
                best_auc = val_metrics["auc"]
                epochs_without_improve = 0

            # ignore the following condition for now since I will select the best model based on the best score which is a combination of sensitivity and specificity, rather than just AUC.
            # if val_metrics["auc"] > best_auc:
            #   best_auc = val_metrics["auc"]
                
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "target_channels": TARGET_CHANNELS,
                    "target_sfreq": TARGET_SFREQ,
                    "window_sec": WINDOW_SEC,
                    "stride_sec": STRIDE_SEC,
                    "trim_start_sec": TRIM_START_SEC,
                    "trim_end_sec": TRIM_END_SEC,
                    "l_freq": L_FREQ,
                    "h_freq": H_FREQ,
                    "topk_frac": TOPK_FRAC,
                    "best_threshold": best_thr,
                    "best_score": best_score,
                    "best_auc": best_auc
                }, best_path)
            else:
                epochs_without_improve += 1
            
            if epochs_without_improve >= PATIENCE:
                print(f"Early stopping at epoch {epoch} due to no improvement for {PATIENCE} epochs.")
                break

        # reload best and save fold predictions
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)

        # TODO(final): Replace per-fold threshold usage with a single global threshold in final reporting.
        best_threshold = checkpoint.get("best_threshold", 0.5)

        y_true, y_prob, ids, val_loss = evaluate(model, val_loader, criterion, device)
        val_metrics = compute_metrics(y_true, y_prob, threshold=best_threshold)
        val_metrics["loss"] = val_loss
        val_metrics["repeat"] = repeat
        val_metrics["fold"] = fold
        val_metrics["threshold"] = best_threshold

        all_fold_metrics.append(val_metrics)

        fold_pred_df = pd.DataFrame({
            "repeat": repeat,
            "fold": fold,
            "eeg_id": ids,
            "y_true": y_true,
            "y_prob": y_prob,
            "threshold": best_threshold
        })
        all_preds.append(fold_pred_df)

    metrics_df = pd.DataFrame(all_fold_metrics)
    preds_df = pd.concat(all_preds, ignore_index=True)

    metrics_df.to_csv(os.path.join(OUTPUT_DIR, "cv_metrics.csv"), index=False)
    preds_df.to_csv(os.path.join(OUTPUT_DIR, "predictions", "cv_predictions.csv"), index=False)

    print("\n===== Cross-validation summary =====")
    print(metrics_df[["fold", "auc", "acc", "sensitivity", "specificity"]])
    print("\nMean metrics:")
    print(metrics_df[["auc", "acc", "sensitivity", "specificity"]].mean())

torch.backends.cudnn.benchmark = True

if __name__ == "__main__":
    main()
