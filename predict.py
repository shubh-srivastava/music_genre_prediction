"""Hierarchical music genre prediction CLI & reusable predictor (MERT-v1-95M + Whisper).

Supports predicting a single audio file or an entire folder of audio files.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import torch

import modeling
from config import AUDIO_EXTENSIONS, DEFAULT_CHECKPOINT_DIR
from extract_features import (
    _chroma_filterbank,
    _mel_filterbank,
    clean_and_normalize_audio,
    compute_mir_features,
    extract_active_windows,
)

DEFAULT_MODEL_BUNDLE = DEFAULT_CHECKPOINT_DIR / "hierarchical_model.joblib"


def _load_bundle_compat(bundle_path: Path) -> dict[str, Any]:
    """Load joblib bundle even if pickled when train_hierarchical.py ran as __main__."""
    main_mod = sys.modules.get("__main__")
    injected: list[str] = []
    if main_mod is not None:
        for attr in ("ModalityBlockPreprocessor", "TorchMLPClassifier", "_MLPNet"):
            if not hasattr(main_mod, attr):
                setattr(main_mod, attr, getattr(modeling, attr))
                injected.append(attr)
    try:
        return joblib.load(bundle_path)
    finally:
        if main_mod is not None:
            for attr in injected:
                delattr(main_mod, attr)


class HierarchicalGenrePredictor:
    """Loads the saved hierarchical bundle and only the audio encoders it needs."""

    def __init__(
        self,
        bundle_path: Path = DEFAULT_MODEL_BUNDLE,
        torch_threads: int | None = None,
        max_windows: int = 6,
    ) -> None:
        if not bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found: {bundle_path}")

        threads = torch_threads or max(1, (os.cpu_count() or 4) - 2)
        torch.set_num_threads(threads)

        self.bundle_path = bundle_path
        self.max_windows = max_windows
        self.bundle = _load_bundle_compat(bundle_path)
        self.hierarchy: dict[str, list[str]] = self.bundle["hierarchy"]

        # Determine exact modalities required across Level 1 + all Level 2 models
        needed: set[str] = set(self.bundle["level1"]["modalities"])
        for sp in self.bundle["level2"].values():
            needed.update(sp["modalities"])
        self.needed_modalities = sorted(needed)

        self._mert_processor = None
        self._mert_model = None
        self._mert_sr = 24_000

        self._whisper_extractor = None
        self._whisper_encoder = None

        self._mir_mel_fb = None
        self._mir_chroma_fb = None
        self._mir_freqs = None

    def load_encoders(self, progress_callback: Callable[[str], None] | None = None) -> None:
        def log(msg: str) -> None:
            if progress_callback:
                progress_callback(msg)

        if "mert" in self.needed_modalities and self._mert_model is None:
            from transformers import AutoModel, Wav2Vec2FeatureExtractor

            name = self.bundle.get("mert_model_name", "m-a-p/MERT-v1-95M")
            log(f"Loading MERT music encoder: {name}")
            try:
                self._mert_processor = Wav2Vec2FeatureExtractor.from_pretrained(
                    name, trust_remote_code=True, local_files_only=True
                )
                self._mert_model = AutoModel.from_pretrained(name, trust_remote_code=True, local_files_only=True)
            except Exception:
                self._mert_processor = Wav2Vec2FeatureExtractor.from_pretrained(name, trust_remote_code=True)
                self._mert_model = AutoModel.from_pretrained(name, trust_remote_code=True)
            self._mert_model.eval()
            self._mert_sr = int(getattr(self._mert_processor, "sampling_rate", 24_000))

        if "whisper" in self.needed_modalities and self._whisper_encoder is None:
            from transformers import WhisperFeatureExtractor, WhisperModel

            name = self.bundle.get("whisper_model_name", "openai/whisper-base")
            log(f"Loading Whisper vocal encoder: {name}")
            try:
                self._whisper_extractor = WhisperFeatureExtractor.from_pretrained(name, local_files_only=True)
                full_w = WhisperModel.from_pretrained(name, local_files_only=True)
            except Exception:
                self._whisper_extractor = WhisperFeatureExtractor.from_pretrained(name)
                full_w = WhisperModel.from_pretrained(name)
            self._whisper_encoder = full_w.get_encoder()
            self._whisper_encoder.eval()

        if "mir" in self.needed_modalities and self._mir_mel_fb is None:
            log("Initializing MIR filterbanks")
            self._mir_mel_fb = _mel_filterbank(sr=22_050, n_fft=2048, n_mels=64)
            self._mir_chroma_fb = _chroma_filterbank(sr=22_050, n_fft=2048)
            self._mir_freqs = np.fft.rfftfreq(2048, d=1.0 / 22_050).astype(np.float32)

    def _extract_mert(self, audio_path: Path) -> tuple[np.ndarray, float, int]:
        assert self._mert_processor is not None and self._mert_model is not None
        y = clean_and_normalize_audio(audio_path, sample_rate=self._mert_sr)
        active_sec = len(y) / self._mert_sr
        windows = extract_active_windows(y, sample_rate=self._mert_sr, window_seconds=10.0, max_windows=self.max_windows)
        if not windows:
            raise RuntimeError(f"Audio has too little active sound (<3s): {audio_path}")

        hook_layer_means: list[np.ndarray] = []
        hook_handles = []
        encoder_layers = getattr(getattr(self._mert_model, "encoder", None), "layers", None)
        if encoder_layers is not None:
            for layer in encoder_layers:
                def _make_hook():
                    def _hook(_mod, _inp, out):
                        tensor = out[0] if isinstance(out, tuple) else out
                        if tensor.ndim == 3:
                            vec = tensor.squeeze(0).mean(dim=0) if tensor.shape[0] == 1 else tensor.squeeze(1).mean(dim=0)
                            hook_layer_means.append(vec.detach().cpu().numpy().astype(np.float32))
                    return _hook
                hook_handles.append(layer.register_forward_hook(_make_hook()))

        win_layer_embs: list[np.ndarray] = []
        try:
            with torch.inference_mode():
                for w in windows:
                    hook_layer_means.clear()
                    inputs = self._mert_processor(w, sampling_rate=self._mert_sr, return_tensors="pt")
                    outputs = self._mert_model(**inputs, return_dict=True)
                    if outputs.hidden_states is not None:
                        hs = torch.stack(outputs.hidden_states, dim=0).squeeze(1)
                        layer_means = hs.mean(dim=1).cpu().numpy().astype(np.float32)
                    elif hook_layer_means:
                        layer_means = np.stack(hook_layer_means, axis=0)
                    else:
                        last = outputs.last_hidden_state.squeeze(0).mean(dim=0).cpu().numpy().astype(np.float32)
                        layer_means = last[None, :]
                    win_layer_embs.append(layer_means)
        finally:
            for h in hook_handles:
                h.remove()

        arr = np.stack(win_layer_embs, axis=0)  # [K, L, 768]
        top4 = arr[:, -4:, :].mean(axis=1)      # [K, 768]
        song_emb = np.concatenate([top4.mean(axis=0), top4.std(axis=0)], axis=0).astype(np.float32)
        all_layers_mean = arr.mean(axis=0).astype(np.float32)
        if all_layers_mean.shape[0] >= 8:
            mid_mean = all_layers_mean[4:8].mean(axis=0).astype(np.float32)
            mert_vec = np.concatenate([song_emb, mid_mean], axis=0)
        else:
            mert_vec = song_emb
        return mert_vec[None, :], active_sec, len(windows)

    def _extract_whisper(self, audio_path: Path) -> tuple[np.ndarray, float, int]:
        assert self._whisper_extractor is not None and self._whisper_encoder is not None
        sr = 16_000
        y = clean_and_normalize_audio(audio_path, sample_rate=sr)
        active_sec = len(y) / sr
        windows = extract_active_windows(y, sample_rate=sr, window_seconds=20.0, max_windows=min(3, self.max_windows))
        if not windows:
            raise RuntimeError(f"Audio has too little active sound (<3s): {audio_path}")

        win_embs: list[np.ndarray] = []
        with torch.inference_mode():
            for w in windows:
                feats = self._whisper_extractor(w, sampling_rate=sr, return_tensors="pt")
                enc_out = self._whisper_encoder(feats.input_features).last_hidden_state.squeeze(0)
                valid_frames = max(1, min(enc_out.shape[0], int((len(w) / sr) / 0.02)))
                valid_hs = enc_out[:valid_frames]
                emb = torch.cat([valid_hs.mean(dim=0), valid_hs.std(dim=0)], dim=0).cpu().numpy().astype(np.float32)
                win_embs.append(emb)

        arr = np.stack(win_embs, axis=0)
        return arr.mean(axis=0, keepdims=True).astype(np.float32), active_sec, len(windows)

    def _extract_mir(self, audio_path: Path) -> np.ndarray:
        sr = 22_050
        y = clean_and_normalize_audio(audio_path, sample_rate=sr)
        windows = extract_active_windows(y, sample_rate=sr, window_seconds=10.0, max_windows=self.max_windows)
        feats = compute_mir_features(windows, sr=sr, mel_fb=self._mir_mel_fb, chroma_fb=self._mir_chroma_fb, freqs=self._mir_freqs)
        cols = self.bundle["mir_feature_columns"]
        vec = np.array([feats.get(c, 0.0) for c in cols], dtype=np.float32)
        return vec[None, :]

    def predict(
        self,
        audio_path: Path,
        progress_callback: Callable[[str], None] | None = None,
        l2_confidence_threshold: float = 0.60,
    ) -> dict[str, Any]:
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        def log(msg: str) -> None:
            if progress_callback:
                progress_callback(msg)

        self.load_encoders(progress_callback=log)

        blocks: dict[str, np.ndarray] = {}
        active_sec = 0.0
        mert_windows = 0
        whisper_windows = 0

        if "mert" in self.needed_modalities:
            log("Cleaning audio & extracting MERT-v1-95M music embeddings...")
            blocks["mert"], active_sec, mert_windows = self._extract_mert(audio_path)

        if "whisper" in self.needed_modalities:
            log("Extracting Whisper vocal/language embeddings...")
            blocks["whisper"], w_sec, whisper_windows = self._extract_whisper(audio_path)
            if active_sec == 0.0:
                active_sec = w_sec

        if "mir" in self.needed_modalities:
            log("Extracting classical MIR features...")
            blocks["mir"] = self._extract_mir(audio_path)

        log("Running Level-1 & Level-2 hierarchical classifiers...")
        l1 = self.bundle["level1"]
        X_l1 = l1["preprocessor"].transform(blocks)
        l1_probs_arr = l1["model"].predict_proba(X_l1)[0]
        l1_classes: list[str] = list(l1["classes"])
        l1_probs = {c: float(l1_probs_arr[i]) for i, c in enumerate(l1_classes)}
        l1_best_idx = int(np.argmax(l1_probs_arr))
        pred_parent = l1_classes[l1_best_idx]
        pred_parent_conf = float(l1_probs_arr[l1_best_idx])

        # Compute cascaded 9-class leaf probabilities across all parents
        leaf_probs: dict[str, float] = {}
        l2_conditional_by_parent: dict[str, dict[str, float]] = {}

        for parent, p_prob in l1_probs.items():
            children = self.hierarchy[parent]
            if len(children) == 1:
                leaf_probs[children[0]] = p_prob
            else:
                sp = self.bundle["level2"][parent]
                X_sp = sp["preprocessor"].transform(blocks)
                sp_probs_arr = sp["model"].predict_proba(X_sp)[0]
                sp_classes: list[str] = list(sp["classes"])
                cond = {c: float(sp_probs_arr[i]) for i, c in enumerate(sp_classes)}
                l2_conditional_by_parent[parent] = cond
                for c, c_prob in cond.items():
                    leaf_probs[c] = p_prob * c_prob

        # Winning leaf & conditional Level-2 sub-genre inside predicted parent
        pred_leaf = max(leaf_probs, key=leaf_probs.get)
        pred_leaf_conf = leaf_probs[pred_leaf]

        l2_conditional = l2_conditional_by_parent.get(pred_parent)
        if l2_conditional is not None:
            pred_sub = max(l2_conditional, key=l2_conditional.get)
            pred_sub_conf = l2_conditional[pred_sub]
            has_nested = True
        else:
            pred_sub = pred_parent
            pred_sub_conf = pred_parent_conf
            has_nested = False

        warning_msg = ""
        if active_sec < 15.0:
            warning_msg = f"Short active audio ({active_sec:.1f}s); prediction confidence may be lower."
        elif has_nested and pred_sub_conf < l2_confidence_threshold:
            warning_msg = (
                f"Macro-genre '{pred_parent}' is clear ({pred_parent_conf:.0%}), "
                f"but nested sub-genre is close ({pred_sub}: {pred_sub_conf:.0%})."
            )

        return {
            "file": str(audio_path),
            "active_seconds": active_sec,
            "mert_windows": mert_windows,
            "whisper_windows": whisper_windows,
            "parent_genre": pred_parent,
            "parent_confidence": pred_parent_conf,
            "has_nested_subgenres": has_nested,
            "sub_genre": pred_sub,
            "sub_confidence": pred_sub_conf,
            "leaf_genre": pred_leaf,
            "leaf_confidence": pred_leaf_conf,
            "level1_probabilities": dict(sorted(l1_probs.items(), key=lambda kv: kv[1], reverse=True)),
            "level2_conditional_probabilities": (
                dict(sorted(l2_conditional.items(), key=lambda kv: kv[1], reverse=True)) if l2_conditional else {}
            ),
            "leaf_probabilities": dict(sorted(leaf_probs.items(), key=lambda kv: kv[1], reverse=True)),
            "warning": warning_msg,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Path to an audio file or a folder of audio files.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL_BUNDLE)
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional CSV output path (useful for folders).")
    parser.add_argument("--torch-threads", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.target.exists():
        raise SystemExit(f"Target does not exist: {args.target}")

    if args.target.is_dir():
        files = sorted(p for p in args.target.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)
        if not files:
            raise SystemExit(f"No supported audio files found under {args.target}")
    else:
        files = [args.target]

    predictor = HierarchicalGenrePredictor(bundle_path=args.checkpoint, torch_threads=args.torch_threads)
    predictor.load_encoders(progress_callback=print)

    csv_rows: list[dict[str, object]] = []
    for path in files:
        res = predictor.predict(path)
        print(f"\n=== {path.name} ({res['active_seconds']:.1f}s active) ===")
        print(f"  Level-1 Macro-Genre : {res['parent_genre']} ({res['parent_confidence']:.2%})")
        if res["has_nested_subgenres"]:
            print(f"  Level-2 Sub-Genre   : {res['sub_genre']} ({res['sub_confidence']:.2%} within {res['parent_genre']})")
        print(f"  Final Leaf Genre    : {res['leaf_genre']} ({res['leaf_confidence']:.2%})")
        if res["warning"]:
            print(f"  Note                : {res['warning']}")
        top3 = list(res["leaf_probabilities"].items())[:3]
        print("  Top-3 Leaf Probs    : " + ", ".join(f"{k}: {v:.2%}" for k, v in top3))

        row: dict[str, object] = {
            "file": str(path),
            "active_seconds": f"{res['active_seconds']:.1f}",
            "parent_genre": res["parent_genre"],
            "parent_confidence": f"{res['parent_confidence']:.4f}",
            "sub_genre": res["sub_genre"],
            "sub_confidence": f"{res['sub_confidence']:.4f}",
            "leaf_genre": res["leaf_genre"],
            "leaf_confidence": f"{res['leaf_confidence']:.4f}",
        }
        for k, v in sorted(res["leaf_probabilities"].items()):
            row[f"prob_{k}"] = f"{v:.4f}"
        csv_rows.append(row)

    if args.output_csv and csv_rows:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nSaved predictions CSV: {args.output_csv}")


if __name__ == "__main__":
    main()
