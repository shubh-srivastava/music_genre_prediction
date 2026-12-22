"""Train and evaluate the Audio CRNN (2D CNN + CoordConv + BiGRU + Attention Pooling).

Uses pre-cached 3-channel float16 Log-Mel spectrograms from:
  python extract_features.py --manifest-csv data_manifest.csv --mode mel --max-gb 50

Features:
  - Leakage-free per-fold channel mean/std normalization (computed strictly on train fold)
  - On-the-fly SpecAugment (Freq + Time masking), Mixup (alpha=0.4), random 8s crops,
    random high-frequency rolloff (prevents bitrate/bandwidth shortcuts), and gain jitter
  - Multi-task hierarchical loss (Level-1 macro-genres + Leaf sub-genres)
  - True song-level validation via soft probability averaging across all K windows per song
  - Supports single fold (--fold 0, faster on CPU) or full 5-fold CV (--fold all)
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import DEFAULT_CHECKPOINT_DIR, DEFAULT_FEATURES_DIR, DEFAULT_MANIFEST_CSV, DEFAULT_REPORT_DIR, GENRE_HIERARCHY
from crnn_model import AudioCRNN
from utils import ensure_dir, set_seed, write_json


def compute_channel_stats(mel_paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Compute global per-channel mean & std strictly over training-fold songs."""
    ch_sum = np.zeros(3, dtype=np.float64)
    ch_sq = np.zeros(3, dtype=np.float64)
    count = 0
    for p in mel_paths:
        arr = np.load(p)["mels"].astype(np.float32)  # [K, 3, 128, T]
        ch_sum += arr.sum(axis=(0, 2, 3))
        ch_sq += (arr * arr).sum(axis=(0, 2, 3))
        count += arr.shape[0] * arr.shape[2] * arr.shape[3]
    mean = (ch_sum / max(1, count)).astype(np.float32)
    var = np.maximum(ch_sq / max(1, count) - mean * mean, 1e-6)
    std = np.sqrt(var).astype(np.float32)
    return mean, std


def augment_spectrogram(spec: np.ndarray, rng: np.random.Generator, crop_frames: int = 344) -> np.ndarray:
    """On-the-fly audio spectrogram augmentations: random crop, gain, SpecAugment, random HF rolloff."""
    # spec: [3, 128, T]
    _, f_bins, t_frames = spec.shape

    # 1. Random 8s time crop from 10s window
    if t_frames > crop_frames:
        start = int(rng.integers(0, t_frames - crop_frames + 1))
        spec = spec[:, :, start : start + crop_frames].copy()
    else:
        spec = spec.copy()

    # 2. Random slight gain shift
    if rng.random() < 0.7:
        spec += float(rng.uniform(-0.25, 0.25))

    # 3. Random high-frequency rolloff (blocks vintage/MP3 bitrate shortcuts)
    if rng.random() < 0.25:
        cutoff = int(rng.integers(72, 116))
        atten = np.linspace(0.0, float(rng.uniform(0.6, 1.8)), f_bins - cutoff, dtype=np.float32)
        spec[:, cutoff:, :] -= atten[None, :, None]

    # 4. SpecAugment: Frequency masking (up to 2 bands)
    for _ in range(2):
        if rng.random() < 0.75:
            width = int(rng.integers(4, 17))
            f0 = int(rng.integers(0, max(1, f_bins - width)))
            spec[:, f0 : f0 + width, :] = 0.0

    # 5. SpecAugment: Time masking (up to 2 bands)
    cur_t = spec.shape[2]
    for _ in range(2):
        if rng.random() < 0.75:
            width = int(rng.integers(10, 42))
            t0 = int(rng.integers(0, max(1, cur_t - width)))
            spec[:, :, t0 : t0 + width] = 0.0

    return spec


class MelWindowDataset(Dataset):
    """Samples random active windows per song during training (natural epoch-level augmentation)."""

    def __init__(
        self,
        records: list[dict],
        mel_dir: Path,
        l1_to_idx: dict[str, int],
        leaf_to_idx: dict[str, int],
        ch_mean: np.ndarray,
        ch_std: np.ndarray,
        windows_per_song: int = 2,
        crop_frames: int = 344,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.mel_dir = mel_dir
        self.l1_to_idx = l1_to_idx
        self.leaf_to_idx = leaf_to_idx
        self.ch_mean = ch_mean.reshape(3, 1, 1)
        self.ch_std = ch_std.reshape(3, 1, 1)
        self.windows_per_song = windows_per_song
        self.crop_frames = crop_frames
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records) * self.windows_per_song

    def __getitem__(self, index: int):
        rec = self.records[index % len(self.records)]
        mels = np.load(self.mel_dir / f"{rec['song_id']}.npz")["mels"].astype(np.float32)  # [K, 3, 128, T]
        w_idx = int(self.rng.integers(0, len(mels)))
        spec = (mels[w_idx] - self.ch_mean) / self.ch_std
        spec = augment_spectrogram(spec, self.rng, crop_frames=self.crop_frames)
        y_l1 = self.l1_to_idx[rec["parent_genre"]]
        y_leaf = self.leaf_to_idx[rec["sub_genre"]]
        return torch.from_numpy(spec), torch.tensor(y_l1, dtype=torch.long), torch.tensor(y_leaf, dtype=torch.long)


def soft_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor, class_weights: torch.Tensor | None = None) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=1)
    if class_weights is not None:
        loss = -(soft_targets * log_probs * class_weights.unsqueeze(0)).sum(dim=1)
    else:
        loss = -(soft_targets * log_probs).sum(dim=1)
    return loss.mean()


def make_smooth_onehot(targets: torch.Tensor, num_classes: int, smoothing: float) -> torch.Tensor:
    oh = torch.full((targets.size(0), num_classes), smoothing / num_classes, device=targets.device)
    oh.scatter_(1, targets.unsqueeze(1), 1.0 - smoothing + smoothing / num_classes)
    return oh


def train_one_epoch(
    model: AudioCRNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_l1: int,
    num_leaf: int,
    w_l1: torch.Tensor,
    w_leaf: torch.Tensor,
    mixup_alpha: float,
    label_smoothing: float,
) -> float:
    model.train()
    total_loss = 0.0
    total_n = 0

    for x, y_l1, y_leaf in tqdm(loader, leave=False, desc="  train"):
        x = x.to(device)
        y_l1 = y_l1.to(device)
        y_leaf = y_leaf.to(device)

        t_l1 = make_smooth_onehot(y_l1, num_l1, label_smoothing)
        t_leaf = make_smooth_onehot(y_leaf, num_leaf, label_smoothing)

        # Mixup augmentation
        if mixup_alpha > 0.0 and x.size(0) > 1 and np.random.random() < 0.7:
            lam = float(np.random.beta(mixup_alpha, mixup_alpha))
            perm = torch.randperm(x.size(0), device=device)
            x = lam * x + (1.0 - lam) * x[perm]
            t_l1 = lam * t_l1 + (1.0 - lam) * t_l1[perm]
            t_leaf = lam * t_leaf + (1.0 - lam) * t_leaf[perm]

        optimizer.zero_grad(set_to_none=True)
        out_l1, out_leaf = model(x)
        loss = 0.4 * soft_cross_entropy(out_l1, t_l1, w_l1) + 0.6 * soft_cross_entropy(out_leaf, t_leaf, w_leaf)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs

    return total_loss / max(1, total_n)


@torch.inference_mode()
def evaluate_songs(
    model: AudioCRNN,
    records: list[dict],
    mel_dir: Path,
    l1_classes: list[str],
    leaf_classes: list[str],
    ch_mean: np.ndarray,
    ch_std: np.ndarray,
    device: torch.device,
) -> dict[str, object]:
    """Song-level evaluation via soft probability averaging across all K active windows per song."""
    model.eval()
    mean_b = ch_mean.reshape(1, 3, 1, 1)
    std_b = ch_std.reshape(1, 3, 1, 1)

    y_l1_true: list[str] = []
    y_l1_pred: list[str] = []
    y_leaf_true: list[str] = []
    y_leaf_pred: list[str] = []
    probs_l1_all: list[np.ndarray] = []
    probs_leaf_all: list[np.ndarray] = []

    for rec in records:
        mels = np.load(mel_dir / f"{rec['song_id']}.npz")["mels"].astype(np.float32)  # [K, 3, 128, T]
        x = torch.from_numpy((mels - mean_b) / std_b).to(device)
        out_l1, out_leaf = model(x)
        p_l1 = torch.softmax(out_l1, dim=1).mean(dim=0).cpu().numpy()
        p_leaf = torch.softmax(out_leaf, dim=1).mean(dim=0).cpu().numpy()

        y_l1_true.append(rec["parent_genre"])
        y_l1_pred.append(l1_classes[int(np.argmax(p_l1))])
        y_leaf_true.append(rec["sub_genre"])
        y_leaf_pred.append(leaf_classes[int(np.argmax(p_leaf))])
        probs_l1_all.append(p_l1)
        probs_leaf_all.append(p_leaf)

    return {
        "y_l1_true": y_l1_true,
        "y_l1_pred": y_l1_pred,
        "y_leaf_true": y_leaf_true,
        "y_leaf_pred": y_leaf_pred,
        "l1_acc": float(accuracy_score(y_l1_true, y_l1_pred)),
        "l1_f1": float(f1_score(y_l1_true, y_l1_pred, average="macro")),
        "leaf_acc": float(accuracy_score(y_leaf_true, y_leaf_pred)),
        "leaf_f1": float(f1_score(y_leaf_true, y_leaf_pred, average="macro")),
        "probs_l1": np.stack(probs_l1_all, axis=0),
        "probs_leaf": np.stack(probs_leaf_all, axis=0),
    }


def save_cm(y_true: list[str], y_pred: list[str], labels: list[str], title: str, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 0.95), max(6, len(labels) * 0.8)))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=DEFAULT_MANIFEST_CSV)
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--fold", default="0", help="Fold index (0..4) or 'all' for full 5-fold CV.")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--windows-per-song", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--mixup-alpha", type=float, default=0.4)
    parser.add_argument("--label-smoothing", type=float, default=0.08)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)

    threads = args.torch_threads or max(1, (os.cpu_count() or 4) - 2)
    torch.set_num_threads(threads)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )

    mel_dir = args.features_dir / "mel_cache"
    if not mel_dir.exists():
        raise SystemExit(
            f"Missing Mel spectrogram cache: {mel_dir}\n"
            "Run: python extract_features.py --manifest-csv data_manifest.csv --mode mel --max-gb 50"
        )

    ensure_dir(args.checkpoint_dir)
    ensure_dir(args.report_dir)

    df = pd.read_csv(args.manifest_csv)
    records = [r for r in df.to_dict(orient="records") if (mel_dir / f"{r['song_id']}.npz").exists()]
    if not records:
        raise SystemExit("No cached .npz Mel spectrograms matched data_manifest.csv.")

    l1_classes = sorted({r["parent_genre"] for r in records})
    leaf_classes = sorted({r["sub_genre"] for r in records})
    l1_to_idx = {c: i for i, c in enumerate(l1_classes)}
    leaf_to_idx = {c: i for i, c in enumerate(leaf_classes)}

    all_folds = sorted({int(r["fold"]) for r in records})
    target_folds = all_folds if str(args.fold).lower() == "all" else [int(args.fold)]

    print(f"Audio CRNN Training | device={device} | songs={len(records)} | L1={len(l1_classes)} | Leaf={len(leaf_classes)}")
    print(f"Folds to run: {target_folds}")

    log_rows: list[dict[str, object]] = []
    oof_l1_true: list[str] = []
    oof_l1_pred: list[str] = []
    oof_leaf_true: list[str] = []
    oof_leaf_pred: list[str] = []

    for fold in target_folds:
        t_fold = time.perf_counter()
        tr_recs = [r for r in records if int(r["fold"]) != fold]
        va_recs = [r for r in records if int(r["fold"]) == fold]

        print(f"\n================ CRNN FOLD {fold} (train={len(tr_recs)}, val={len(va_recs)}) ================")
        ch_mean, ch_std = compute_channel_stats([mel_dir / f"{r['song_id']}.npz" for r in tr_recs])

        # Class weights strictly from train fold
        l1_counts = np.bincount([l1_to_idx[r["parent_genre"]] for r in tr_recs], minlength=len(l1_classes)).astype(np.float32)
        leaf_counts = np.bincount([leaf_to_idx[r["sub_genre"]] for r in tr_recs], minlength=len(leaf_classes)).astype(np.float32)
        w_l1 = torch.from_numpy(l1_counts.sum() / (len(l1_classes) * np.maximum(l1_counts, 1.0))).to(device)
        w_leaf = torch.from_numpy(leaf_counts.sum() / (len(leaf_classes) * np.maximum(leaf_counts, 1.0))).to(device)

        train_ds = MelWindowDataset(
            tr_recs,
            mel_dir,
            l1_to_idx,
            leaf_to_idx,
            ch_mean,
            ch_std,
            windows_per_song=args.windows_per_song,
            seed=args.seed + fold,
        )
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

        set_seed(args.seed + fold)
        model = AudioCRNN(num_level1_classes=len(l1_classes), num_leaf_classes=len(leaf_classes)).to(device)
        if fold == target_folds[0]:
            n_params = sum(p.numel() for p in model.parameters())
            print(f"AudioCRNN parameters: {n_params:,}")

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_leaf_f1 = -1.0
        best_eval: dict[str, object] | None = None
        stale = 0
        ckpt_path = args.checkpoint_dir / f"crnn_best_fold{fold}.pt"

        for epoch in range(1, args.epochs + 1):
            t_ep = time.perf_counter()
            tr_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                len(l1_classes),
                len(leaf_classes),
                w_l1,
                w_leaf,
                mixup_alpha=args.mixup_alpha,
                label_smoothing=args.label_smoothing,
            )
            scheduler.step()
            ev = evaluate_songs(model, va_recs, mel_dir, l1_classes, leaf_classes, ch_mean, ch_std, device)
            ep_sec = time.perf_counter() - t_ep

            marker = ""
            if float(ev["leaf_f1"]) > best_leaf_f1 + 1e-4:
                best_leaf_f1 = float(ev["leaf_f1"])
                best_eval = ev
                stale = 0
                marker = "  *BEST*"
                torch.save(
                    {
                        "fold": fold,
                        "epoch": epoch,
                        "model_state": model.state_dict(),
                        "level1_classes": l1_classes,
                        "leaf_classes": leaf_classes,
                        "hierarchy": GENRE_HIERARCHY,
                        "ch_mean": ch_mean,
                        "ch_std": ch_std,
                        "val_l1_acc": ev["l1_acc"],
                        "val_l1_f1": ev["l1_f1"],
                        "val_leaf_acc": ev["leaf_acc"],
                        "val_leaf_f1": ev["leaf_f1"],
                    },
                    ckpt_path,
                )
            else:
                stale += 1

            print(
                f"  epoch={epoch:02d}/{args.epochs} loss={tr_loss:.4f} | "
                f"val_L1_f1={ev['l1_f1']:.4f} (acc={ev['l1_acc']:.4f}) | "
                f"val_Leaf_f1={ev['leaf_f1']:.4f} (acc={ev['leaf_acc']:.4f}) | "
                f"{ep_sec:.1f}s{marker}"
            )
            log_rows.append(
                {
                    "fold": fold,
                    "epoch": epoch,
                    "train_loss": f"{tr_loss:.5f}",
                    "val_l1_acc": f"{ev['l1_acc']:.4f}",
                    "val_l1_f1": f"{ev['l1_f1']:.4f}",
                    "val_leaf_acc": f"{ev['leaf_acc']:.4f}",
                    "val_leaf_f1": f"{ev['leaf_f1']:.4f}",
                    "epoch_seconds": f"{ep_sec:.2f}",
                }
            )
            if args.patience > 0 and stale >= args.patience:
                print(f"  Early stopping at epoch {epoch} (no leaf F1 gain for {args.patience} epochs).")
                break

        assert best_eval is not None
        print(
            f"Fold {fold} Best ({time.perf_counter() - t_fold:.1f}s): "
            f"L1 F1={best_eval['l1_f1']:.4f} (acc={best_eval['l1_acc']:.4f}) | "
            f"Leaf F1={best_eval['leaf_f1']:.4f} (acc={best_eval['leaf_acc']:.4f}) -> {ckpt_path}"
        )
        oof_l1_true.extend(best_eval["y_l1_true"])      # type: ignore[arg-type]
        oof_l1_pred.extend(best_eval["y_l1_pred"])      # type: ignore[arg-type]
        oof_leaf_true.extend(best_eval["y_leaf_true"])  # type: ignore[arg-type]
        oof_leaf_pred.extend(best_eval["y_leaf_pred"])  # type: ignore[arg-type]

    # Save training log & confusion matrices
    log_csv = args.report_dir / "crnn_training_log.csv"
    if log_rows:
        with log_csv.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(log_rows[0].keys()))
            writer.writeheader()
            writer.writerows(log_rows)

    l1_acc = float(accuracy_score(oof_l1_true, oof_l1_pred))
    l1_f1 = float(f1_score(oof_l1_true, oof_l1_pred, average="macro"))
    leaf_acc = float(accuracy_score(oof_leaf_true, oof_leaf_pred))
    leaf_f1 = float(f1_score(oof_leaf_true, oof_leaf_pred, average="macro"))

    print("\n================ AUDIO CRNN SUMMARY ================")
    print(f"Level-1 (6 classes): acc={l1_acc:.4f} | macro_f1={l1_f1:.4f}")
    print(classification_report(oof_l1_true, oof_l1_pred, target_names=l1_classes, digits=4))
    print(f"Leaf ({len(leaf_classes)} classes): acc={leaf_acc:.4f} | macro_f1={leaf_f1:.4f}")
    print(classification_report(oof_leaf_true, oof_leaf_pred, target_names=leaf_classes, digits=4))

    save_cm(
        oof_l1_true,
        oof_l1_pred,
        l1_classes,
        f"Audio CRNN Level-1 (F1={l1_f1:.3f}, Acc={l1_acc:.3f})",
        args.report_dir / "confusion_matrix_crnn_level1.png",
    )
    save_cm(
        oof_leaf_true,
        oof_leaf_pred,
        leaf_classes,
        f"Audio CRNN Leaf Genres (F1={leaf_f1:.3f}, Acc={leaf_acc:.3f})",
        args.report_dir / "confusion_matrix_crnn_leaf.png",
    )
    write_json(
        args.checkpoint_dir / "crnn_model_card.json",
        {
            "folds_evaluated": target_folds,
            "num_songs": len(oof_leaf_true),
            "level1_acc": round(l1_acc, 4),
            "level1_macro_f1": round(l1_f1, 4),
            "leaf_acc": round(leaf_acc, 4),
            "leaf_macro_f1": round(leaf_f1, 4),
        },
    )


if __name__ == "__main__":
    main()
