"""Predict music genre for an unseen audio file using a trained Audio CRNN checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from config import DEFAULT_CHECKPOINT_DIR
from crnn_model import AudioCRNN
from extract_features import (
    _mel_filterbank,
    clean_and_normalize_audio,
    compute_3ch_log_mel_windows,
    extract_active_windows,
)


def predict_crnn(audio_path: Path, checkpoint_path: Path, max_windows: int = 6) -> dict:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"CRNN checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    l1_classes: list[str] = ckpt["level1_classes"]
    leaf_classes: list[str] = ckpt["leaf_classes"]
    ch_mean = np.asarray(ckpt["ch_mean"], dtype=np.float32).reshape(1, 3, 1, 1)
    ch_std = np.asarray(ckpt["ch_std"], dtype=np.float32).reshape(1, 3, 1, 1)

    model = AudioCRNN(num_level1_classes=len(l1_classes), num_leaf_classes=len(leaf_classes)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    sr = 22_050
    y = clean_and_normalize_audio(audio_path, sample_rate=sr)
    windows = extract_active_windows(y, sample_rate=sr, window_seconds=10.0, max_windows=max_windows)
    if not windows:
        raise RuntimeError(f"Audio has too little active sound: {audio_path}")

    mel_fb = _mel_filterbank(sr=sr, n_fft=2048, n_mels=128)
    mels = compute_3ch_log_mel_windows(windows, sr=sr, mel_fb=mel_fb).astype(np.float32)
    x = torch.from_numpy((mels - ch_mean) / ch_std).to(device)

    with torch.inference_mode():
        out_l1, out_leaf = model(x)
        p_l1 = torch.softmax(out_l1, dim=1).mean(dim=0).cpu().numpy()
        p_leaf = torch.softmax(out_leaf, dim=1).mean(dim=0).cpu().numpy()

    l1_probs = dict(sorted({c: float(p_l1[i]) for i, c in enumerate(l1_classes)}.items(), key=lambda kv: kv[1], reverse=True))
    leaf_probs = dict(sorted({c: float(p_leaf[i]) for i, c in enumerate(leaf_classes)}.items(), key=lambda kv: kv[1], reverse=True))
    pred_l1 = next(iter(l1_probs))
    pred_leaf = next(iter(leaf_probs))

    return {
        "file": str(audio_path),
        "active_seconds": len(y) / sr,
        "windows": len(mels),
        "parent_genre": pred_l1,
        "parent_confidence": l1_probs[pred_l1],
        "leaf_genre": pred_leaf,
        "leaf_confidence": leaf_probs[pred_leaf],
        "level1_probabilities": l1_probs,
        "leaf_probabilities": leaf_probs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_file", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_DIR / "crnn_best_fold0.pt")
    args = parser.parse_args()

    res = predict_crnn(args.audio_file, args.checkpoint)
    print(f"\n=== Audio CRNN Prediction: {args.audio_file.name} ({res['active_seconds']:.1f}s active, {res['windows']} windows) ===")
    print(f"  Level-1 Macro-Genre : {res['parent_genre']} ({res['parent_confidence']:.2%})")
    print(f"  Leaf Genre          : {res['leaf_genre']} ({res['leaf_confidence']:.2%})")
    top3 = list(res["leaf_probabilities"].items())[:3]
    print("  Top-3 Leaf Probs    : " + ", ".join(f"{k}: {v:.2%}" for k, v in top3))


if __name__ == "__main__":
    main()
