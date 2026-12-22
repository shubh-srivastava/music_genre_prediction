"""Resumable local-CPU preprocessing & feature extraction pipeline.

Uses fast, deadlock-free soundfile + scipy + numpy + torchaudio audio IO (no numba/soxr hangs).

Per-song audio cleaning:
  1. Mono float32 load & rational polyphase resampling
  2. Leading/trailing silence trim (top_db=30)
  3. RMS loudness normalization (-20 dBFS, peak-safe) — NO zero-padding
  4. Active 10-second window sampling (up to K=6 evenly-spaced non-silent windows)

Supported feature tracks (cached incrementally per song, resumable):
  - mir     : Classical MIR tabular features (MFCC+deltas, Spectral Contrast, Chroma, HPSS, onset/tempo, bands)
  - mert    : Frozen m-a-p/MERT-v1-95M music embeddings (mean + std pooled across active windows)
  - whisper : Frozen Whisper encoder-only vocal/language embeddings (mean + std pooled across active windows)
  - mel     : 3-channel float16 Log-Mel spectrograms [Full, Harmonic, Percussive] for Audio CRNN training

Enforces a hard disk safety cap (default 50 GB) across data_raw/ and features/.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.fft import dct
from scipy.ndimage import median_filter
from scipy.signal import resample_poly
from tqdm import tqdm


BYTES_PER_GB = 1024 ** 3


def directory_size_bytes(paths: list[Path]) -> int:
    total = 0
    for root in paths:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    return total


def trim_silence(y: np.ndarray, top_db: float = 30.0, frame_len: int = 2048, hop: int = 512) -> np.ndarray:
    if len(y) < frame_len:
        return y
    n_frames = (len(y) - frame_len) // hop + 1
    frames = np.lib.stride_tricks.as_strided(
        y,
        shape=(n_frames, frame_len),
        strides=(y.strides[0] * hop, y.strides[0]),
    )
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    ref = float(np.max(rms)) + 1e-12
    db = 20.0 * np.log10(rms / ref)
    non_silent = np.where(db > -top_db)[0]
    if len(non_silent) == 0:
        return y
    start = int(non_silent[0] * hop)
    end = int(min(len(y), non_silent[-1] * hop + frame_len))
    return y[start:end]


def clean_and_normalize_audio(path: Path, sample_rate: int, target_dbfs: float = -20.0) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1, dtype=np.float32)
    if sr != sample_rate:
        g = math.gcd(sr, sample_rate)
        y = resample_poly(y, sample_rate // g, sr // g).astype(np.float32, copy=False)
    y = np.ascontiguousarray(y, dtype=np.float32)

    trimmed = trim_silence(y, top_db=30.0)
    if len(trimmed) < sample_rate * 5:
        trimmed = y

    rms = float(np.sqrt(np.mean(trimmed * trimmed)) + 1e-8)
    target_rms = 10.0 ** (target_dbfs / 20.0)
    normalized = trimmed * (target_rms / rms)
    peak = float(np.max(np.abs(normalized)) + 1e-8)
    if peak > 0.99:
        normalized = normalized * (0.99 / peak)
    return np.ascontiguousarray(normalized, dtype=np.float32)


def extract_active_windows(
    signal: np.ndarray,
    sample_rate: int,
    window_seconds: float = 10.0,
    max_windows: int = 6,
) -> list[np.ndarray]:
    win_len = int(sample_rate * window_seconds)
    n = len(signal)
    if n < win_len:
        return [signal] if n >= sample_rate * 3 else []

    if n > sample_rate * 120:
        margin = int(n * 0.05)
        body = signal[margin : n - margin]
    else:
        body = signal

    if len(body) < win_len:
        body = signal

    starts = list(range(0, len(body) - win_len + 1, win_len)) or [0]
    candidates = [body[s : s + win_len] for s in starts]
    energies = np.array([float(np.sqrt(np.mean(w * w))) for w in candidates], dtype=np.float32)
    med_e = float(np.median(energies)) if len(energies) else 0.0
    active = [w for w, e in zip(candidates, energies) if e >= max(1e-4, 0.10 * med_e)]
    if not active:
        active = candidates

    if len(active) <= max_windows:
        return active

    indices = np.linspace(0, len(active) - 1, max_windows, dtype=int)
    return [active[i] for i in indices]


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 64, fmin: float = 20.0, fmax: float | None = None) -> np.ndarray:
    fmax = fmax or (sr / 2.0)
    mels = np.linspace(_hz_to_mel(np.array([fmin]))[0], _hz_to_mel(np.array([fmax]))[0], n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


def _chroma_filterbank(sr: int, n_fft: int) -> np.ndarray:
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    fb = np.zeros((12, len(freqs)), dtype=np.float32)
    valid = freqs >= 32.7  # C1 and above
    midi = np.zeros_like(freqs)
    midi[valid] = 69.0 + 12.0 * np.log2(freqs[valid] / 440.0)
    pitch_class = np.round(midi).astype(int) % 12
    for b in np.where(valid)[0]:
        fb[pitch_class[b], b] = 1.0
    row_sum = fb.sum(axis=1, keepdims=True) + 1e-8
    return fb / row_sum


def _delta(mat: np.ndarray) -> np.ndarray:
    return np.gradient(mat, axis=1).astype(np.float32)


def compute_mir_features(
    windows: list[np.ndarray],
    sr: int,
    mel_fb: np.ndarray,
    chroma_fb: np.ndarray,
    freqs: np.ndarray,
) -> dict[str, float]:
    """Compute fast pure-NumPy/SciPy song-level MIR features aggregated across active windows."""
    n_fft = 2048
    hop = 512
    hann = np.hanning(n_fft).astype(np.float32)
    win_dicts: list[dict[str, float]] = []

    band_masks = [
        ("sub_bass_20_80", (freqs >= 20.0) & (freqs < 80.0)),
        ("bass_80_250", (freqs >= 80.0) & (freqs < 250.0)),
        ("mid_250_2000", (freqs >= 250.0) & (freqs < 2000.0)),
        ("high_mid_2k_6k", (freqs >= 2000.0) & (freqs < 6000.0)),
        ("brilliance_6k_11k", (freqs >= 6000.0) & (freqs <= 11025.0)),
    ]
    # 7 octave-like bands for spectral contrast
    contrast_edges = [20.0, 200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0, sr / 2.0]
    contrast_masks = [(freqs >= contrast_edges[i]) & (freqs < contrast_edges[i + 1]) for i in range(7)]

    for y in windows:
        if len(y) < n_fft:
            continue
        n_frames = (len(y) - n_fft) // hop + 1
        frames = np.lib.stride_tricks.as_strided(
            y, shape=(n_frames, n_fft), strides=(y.strides[0] * hop, y.strides[0])
        )
        mag = np.abs(np.fft.rfft(frames * hann, axis=1)).astype(np.float32)  # [T, F]
        power = mag * mag
        mag_T = mag.T  # [F, T]
        pow_T = power.T  # [F, T]

        feats: dict[str, float] = {}

        # MFCCs (20) + delta + delta2
        mel_spec = np.dot(mel_fb, pow_T) + 1e-8  # [M, T]
        log_mel = np.log(mel_spec)
        mfcc = dct(log_mel, type=2, axis=0, norm="ortho")[:20].astype(np.float32)
        d1 = _delta(mfcc)
        d2 = _delta(d1)
        for prefix, mat in [("mfcc", mfcc), ("dmfcc", d1), ("d2mfcc", d2)]:
            means = np.mean(mat, axis=1)
            stds = np.std(mat, axis=1)
            for i in range(20):
                feats[f"{prefix}_{i:02d}_mean"] = float(means[i])
                feats[f"{prefix}_{i:02d}_std"] = float(stds[i])

        # Spectral stats
        mag_sum = np.sum(mag, axis=1) + 1e-8
        centroid = np.sum(mag * freqs[None, :], axis=1) / mag_sum
        bandwidth = np.sqrt(np.sum(mag * ((freqs[None, :] - centroid[:, None]) ** 2), axis=1) / mag_sum)
        csum = np.cumsum(mag, axis=1)
        tot = csum[:, -1:] + 1e-8
        ro85 = freqs[np.argmax(csum >= 0.85 * tot, axis=1)]
        ro95 = freqs[np.argmax(csum >= 0.95 * tot, axis=1)]
        flatness = np.exp(np.mean(np.log(power + 1e-10), axis=1)) / (np.mean(power, axis=1) + 1e-10)
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        zcr = np.mean(np.abs(np.diff(np.signbit(frames), axis=1)), axis=1).astype(np.float32)

        for name, arr in [
            ("spec_centroid", centroid),
            ("spec_bandwidth", bandwidth),
            ("spec_rolloff85", ro85),
            ("spec_rolloff95", ro95),
            ("spec_flatness", flatness),
            ("rms", rms),
            ("zcr", zcr),
        ]:
            feats[f"{name}_mean"] = float(np.mean(arr))
            feats[f"{name}_std"] = float(np.std(arr))
            feats[f"{name}_p10"] = float(np.percentile(arr, 10))
            feats[f"{name}_p90"] = float(np.percentile(arr, 90))

        # 7-band Spectral Contrast (peak vs valley dB difference per band)
        for bi, bmask in enumerate(contrast_masks):
            sub_mag = mag[:, bmask]
            if sub_mag.shape[1] >= 2:
                hi = np.percentile(sub_mag, 90, axis=1) + 1e-8
                lo = np.percentile(sub_mag, 10, axis=1) + 1e-8
                c_db = 20.0 * np.log10(hi / lo)
                feats[f"spec_contrast_{bi}_mean"] = float(np.mean(c_db))
                feats[f"spec_contrast_{bi}_std"] = float(np.std(c_db))
            else:
                feats[f"spec_contrast_{bi}_mean"] = 0.0
                feats[f"spec_contrast_{bi}_std"] = 0.0

        # HPSS via median filtering on magnitude spectrogram (Fitzgerald 2010)
        harm_mag = median_filter(mag_T, size=(1, 17))
        perc_mag = median_filter(mag_T, size=(17, 1))
        e_harm = float(np.mean(harm_mag * harm_mag) + 1e-10)
        e_perc = float(np.mean(perc_mag * perc_mag) + 1e-10)
        feats["hpss_harm_ratio"] = e_harm / (e_harm + e_perc)
        feats["hpss_perc_ratio"] = e_perc / (e_harm + e_perc)
        feats["hpss_log_ratio"] = float(np.log10(e_harm / e_perc))

        # 12-bin Chroma on harmonic component
        chroma = np.dot(chroma_fb, harm_mag * harm_mag)
        chroma = chroma / (np.sum(chroma, axis=0, keepdims=True) + 1e-8)
        for ci in range(12):
            feats[f"chroma_{ci:02d}_mean"] = float(np.mean(chroma[ci]))
            feats[f"chroma_{ci:02d}_std"] = float(np.std(chroma[ci]))

        # Spectral flux / onset strength & autocorrelation tempo estimate
        log_perc = np.log1p(perc_mag)
        flux = np.maximum(0.0, np.diff(log_perc, axis=1)).mean(axis=0)
        feats["onset_mean"] = float(np.mean(flux))
        feats["onset_std"] = float(np.std(flux))
        feats["onset_p90"] = float(np.percentile(flux, 90))
        if len(flux) > 40:
            f_zero = flux - np.mean(flux)
            ac = np.correlate(f_zero, f_zero, mode="full")[len(f_zero) - 1 :]
            fps = sr / hop
            min_lag = max(1, int(fps * 60.0 / 200.0))  # 200 BPM
            max_lag = min(len(ac) - 1, int(fps * 60.0 / 50.0))  # 50 BPM
            if max_lag > min_lag:
                best_lag = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
                feats["tempo_bpm"] = float(60.0 * fps / best_lag)
            else:
                feats["tempo_bpm"] = 0.0
        else:
            feats["tempo_bpm"] = 0.0

        # 5 Frequency-band energy ratios
        total_energy = float(np.sum(power) + 1e-10)
        for bname, bmask in band_masks:
            feats[f"band_{bname}"] = float(np.sum(power[:, bmask]) / total_energy)

        win_dicts.append(feats)

    keys = list(win_dicts[0].keys())
    song_feats: dict[str, float] = {}
    for k in keys:
        vals = np.array([d[k] for d in win_dicts], dtype=np.float32)
        song_feats[f"{k}__wmean"] = float(np.mean(vals))
        song_feats[f"{k}__wstd"] = float(np.std(vals))
    return song_feats


def run_mir_track(
    rows: list[dict[str, str]],
    features_dir: Path,
    watched_dirs: list[Path],
    max_bytes: int,
    max_windows: int,
    workers: int = 8,
) -> None:
    cache_dir = features_dir / "mir_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    sr = 22_050
    mel_fb = _mel_filterbank(sr=sr, n_fft=2048, n_mels=64)
    chroma_fb = _chroma_filterbank(sr=sr, n_fft=2048)
    freqs = np.fft.rfftfreq(2048, d=1.0 / sr).astype(np.float32)

    pending = [r for r in rows if not (cache_dir / f"{r['song_id']}.npz").exists()]
    if pending:
        stop_event = threading.Event()
        size_lock = threading.Lock()
        processed_since_check = 0

        def _process_one(row: dict[str, str]) -> str:
            nonlocal processed_since_check
            if stop_event.is_set():
                return "aborted"
            song_id = row["song_id"]
            cache_path = cache_dir / f"{song_id}.npz"
            if cache_path.exists():
                return "skipped"
            with size_lock:
                processed_since_check += 1
                if processed_since_check % 25 == 1:
                    if directory_size_bytes(watched_dirs) >= max_bytes:
                        stop_event.set()
                        return "aborted"
            y = clean_and_normalize_audio(Path(row["path"]), sample_rate=sr)
            windows = extract_active_windows(y, sample_rate=sr, window_seconds=10.0, max_windows=max_windows)
            if not windows:
                return "empty"
            feats = compute_mir_features(windows, sr=sr, mel_fb=mel_fb, chroma_fb=chroma_fb, freqs=freqs)
            keys = np.array(list(feats.keys()))
            vals = np.array([feats[k] for k in keys], dtype=np.float32)
            np.savez_compressed(cache_path, keys=keys, values=vals)
            return "ok"

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_process_one, row) for row in pending]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Extracting MIR features"):
                if fut.result() == "aborted":
                    stop_event.set()

        if stop_event.is_set():
            print("STOPPED MIR EXTRACTION: 50 GB disk cap reached.", file=sys.stderr)
            sys.exit(2)

    records: list[dict[str, object]] = []
    for row in rows:
        cache_path = cache_dir / f"{row['song_id']}.npz"
        if not cache_path.exists():
            continue
        data = np.load(cache_path, allow_pickle=False)
        rec: dict[str, object] = {
            "song_id": row["song_id"],
            "parent_genre": row["parent_genre"],
            "sub_genre": row["sub_genre"],
            "fold": int(row["fold"]),
        }
        for k, v in zip(data["keys"].tolist(), data["values"].tolist()):
            rec[k] = float(v)
        records.append(rec)

    if records:
        df = pd.DataFrame(records)
        out_parquet = features_dir / "mir_features.parquet"
        df.to_parquet(out_parquet, index=False)
        print(f"Saved compiled MIR features: {out_parquet} shape={df.shape}")


def run_mert_track(
    rows: list[dict[str, str]],
    features_dir: Path,
    watched_dirs: list[Path],
    max_bytes: int,
    max_windows: int,
    model_name: str,
) -> None:
    import torch
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    cache_dir = features_dir / "mert_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading MERT encoder on CPU: {model_name}")
    try:
        processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)
    except Exception:
        processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    model.eval()
    sr = int(getattr(processor, "sampling_rate", 24_000))

    # Capture per-layer means via forward hooks (works reliably across transformers v4 and v5)
    hook_layer_means: list[np.ndarray] = []
    hook_handles = []
    encoder_layers = getattr(getattr(model, "encoder", None), "layers", None)
    if encoder_layers is not None:
        for layer in encoder_layers:
            def _make_hook():
                def _hook(_mod, _inp, out):
                    tensor = out[0] if isinstance(out, tuple) else out
                    # tensor shape is [1, T, 768] or [T, 1, 768]
                    if tensor.ndim == 3:
                        if tensor.shape[0] == 1:
                            vec = tensor.squeeze(0).mean(dim=0)
                        else:
                            vec = tensor.squeeze(1).mean(dim=0)
                        hook_layer_means.append(vec.detach().cpu().numpy().astype(np.float32))
                return _hook
            hook_handles.append(layer.register_forward_hook(_make_hook()))

    try:
        with torch.inference_mode():
            for row in tqdm(rows, desc="Extracting MERT embeddings"):
                song_id = row["song_id"]
                cache_path = cache_dir / f"{song_id}.npz"
                if cache_path.exists():
                    continue
                if directory_size_bytes(watched_dirs) >= max_bytes:
                    print("STOPPED MERT EXTRACTION: 50 GB disk cap reached.", file=sys.stderr)
                    sys.exit(2)

                y = clean_and_normalize_audio(Path(row["path"]), sample_rate=sr)
                windows = extract_active_windows(y, sample_rate=sr, window_seconds=10.0, max_windows=max_windows)
                if not windows:
                    continue

                win_layer_embs: list[np.ndarray] = []
                for w in windows:
                    hook_layer_means.clear()
                    inputs = processor(w, sampling_rate=sr, return_tensors="pt")
                    outputs = model(**inputs, return_dict=True)
                    if outputs.hidden_states is not None:
                        hs = torch.stack(outputs.hidden_states, dim=0).squeeze(1)
                        layer_means = hs.mean(dim=1).cpu().numpy().astype(np.float32)
                    elif hook_layer_means:
                        layer_means = np.stack(hook_layer_means, axis=0)  # [L, 768]
                    else:
                        last = outputs.last_hidden_state.squeeze(0).mean(dim=0).cpu().numpy().astype(np.float32)
                        layer_means = last[None, :]
                    win_layer_embs.append(layer_means)

                arr = np.stack(win_layer_embs, axis=0)  # [K, L, 768]
                # Average upper-middle layers (top 4 layers) per window, then concat(mean, std) across windows
                top4 = arr[:, -4:, :].mean(axis=1)  # [K, 768]
                song_emb = np.concatenate([top4.mean(axis=0), top4.std(axis=0)], axis=0).astype(np.float32)
                all_layers_mean = arr.mean(axis=0).astype(np.float32)
                np.savez_compressed(
                    cache_path,
                    song_emb=song_emb,
                    window_embs=top4.astype(np.float32),
                    all_layers_mean=all_layers_mean,
                )
    finally:
        for h in hook_handles:
            h.remove()

    print(f"Finished MERT embedding cache in {cache_dir}")


def run_whisper_track(
    rows: list[dict[str, str]],
    features_dir: Path,
    watched_dirs: list[Path],
    max_bytes: int,
    max_windows: int,
    model_name: str,
) -> None:
    import torch
    from transformers import WhisperFeatureExtractor, WhisperModel

    cache_dir = features_dir / "whisper_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Whisper encoder-only on CPU: {model_name}")
    try:
        extractor = WhisperFeatureExtractor.from_pretrained(model_name, local_files_only=True)
        full_model = WhisperModel.from_pretrained(model_name, local_files_only=True)
    except Exception:
        extractor = WhisperFeatureExtractor.from_pretrained(model_name)
        full_model = WhisperModel.from_pretrained(model_name)
    encoder = full_model.get_encoder()
    encoder.eval()
    sr = 16_000
    whisper_windows = min(3, max_windows)

    with torch.inference_mode():
        for row in tqdm(rows, desc="Extracting Whisper encoder embeddings"):
            song_id = row["song_id"]
            cache_path = cache_dir / f"{song_id}.npz"
            if cache_path.exists():
                continue
            if directory_size_bytes(watched_dirs) >= max_bytes:
                print("STOPPED WHISPER EXTRACTION: 50 GB disk cap reached.", file=sys.stderr)
                sys.exit(2)

            y = clean_and_normalize_audio(Path(row["path"]), sample_rate=sr)
            windows = extract_active_windows(y, sample_rate=sr, window_seconds=20.0, max_windows=whisper_windows)
            if not windows:
                continue

            win_embs: list[np.ndarray] = []
            for w in windows:
                feats = extractor(w, sampling_rate=sr, return_tensors="pt")
                enc_out = encoder(feats.input_features).last_hidden_state.squeeze(0)  # [1500, D]
                valid_frames = max(1, min(enc_out.shape[0], int((len(w) / sr) / 0.02)))
                valid_hs = enc_out[:valid_frames]
                emb = torch.cat([valid_hs.mean(dim=0), valid_hs.std(dim=0)], dim=0).cpu().numpy().astype(np.float32)
                win_embs.append(emb)

            arr = np.stack(win_embs, axis=0)  # [Kw, 2*D]
            song_emb = arr.mean(axis=0).astype(np.float32)
            np.savez_compressed(cache_path, song_emb=song_emb, window_embs=arr)

    print(f"Finished Whisper encoder embedding cache in {cache_dir}")


def compute_3ch_log_mel_windows(
    windows: list[np.ndarray],
    sr: int,
    mel_fb: np.ndarray,
    n_fft: int = 2048,
    hop: int = 512,
    target_frames: int = 431,
) -> np.ndarray:
    """Compute [K, 3, 128, target_frames] float16 tensor: [Full, Harmonic, Percussive] Log-Mel."""
    hann = np.hanning(n_fft).astype(np.float32)
    out: list[np.ndarray] = []

    for y in windows:
        if len(y) < n_fft:
            continue
        n_frames = (len(y) - n_fft) // hop + 1
        frames = np.lib.stride_tricks.as_strided(
            y, shape=(n_frames, n_fft), strides=(y.strides[0] * hop, y.strides[0])
        )
        mag = np.abs(np.fft.rfft(frames * hann, axis=1)).astype(np.float32)  # [T, F]
        mag_T = mag.T  # [F, T]

        harm_mag = median_filter(mag_T, size=(1, 17))
        perc_mag = median_filter(mag_T, size=(17, 1))

        ch_full = np.log(np.dot(mel_fb, mag_T * mag_T) + 1e-6)
        ch_harm = np.log(np.dot(mel_fb, harm_mag * harm_mag) + 1e-6)
        ch_perc = np.log(np.dot(mel_fb, perc_mag * perc_mag) + 1e-6)
        spec = np.stack([ch_full, ch_harm, ch_perc], axis=0).astype(np.float32)  # [3, 128, T]

        t = spec.shape[2]
        if t >= target_frames:
            spec = spec[:, :, :target_frames]
        else:
            # Repeat-pad only on rare <10s edge tracks (never zero-pad)
            reps = (target_frames // max(1, t)) + 1
            spec = np.tile(spec, (1, 1, reps))[:, :, :target_frames]

        out.append(spec.astype(np.float16))

    if not out:
        return np.zeros((0, 3, mel_fb.shape[0], target_frames), dtype=np.float16)
    return np.stack(out, axis=0)


def run_mel_track(
    rows: list[dict[str, str]],
    features_dir: Path,
    watched_dirs: list[Path],
    max_bytes: int,
    max_windows: int,
    workers: int = 8,
) -> None:
    cache_dir = features_dir / "mel_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    sr = 22_050
    mel_fb = _mel_filterbank(sr=sr, n_fft=2048, n_mels=128)

    pending = [r for r in rows if not (cache_dir / f"{r['song_id']}.npz").exists()]
    if not pending:
        print(f"Mel cache already complete in {cache_dir}")
        return

    stop_event = threading.Event()
    size_lock = threading.Lock()
    processed_since_check = 0

    def _process_one(row: dict[str, str]) -> str:
        nonlocal processed_since_check
        if stop_event.is_set():
            return "aborted"
        song_id = row["song_id"]
        cache_path = cache_dir / f"{song_id}.npz"
        if cache_path.exists():
            return "skipped"
        with size_lock:
            processed_since_check += 1
            if processed_since_check % 25 == 1:
                if directory_size_bytes(watched_dirs) >= max_bytes:
                    stop_event.set()
                    return "aborted"
        y = clean_and_normalize_audio(Path(row["path"]), sample_rate=sr)
        windows = extract_active_windows(y, sample_rate=sr, window_seconds=10.0, max_windows=max_windows)
        if not windows:
            return "empty"
        mels = compute_3ch_log_mel_windows(windows, sr=sr, mel_fb=mel_fb)
        if len(mels) == 0:
            return "empty"
        np.savez_compressed(cache_path, mels=mels)
        return "ok"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_process_one, row) for row in pending]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Extracting 3-ch Log-Mel spectrograms"):
            if fut.result() == "aborted":
                stop_event.set()

    if stop_event.is_set():
        print("STOPPED MEL EXTRACTION: 50 GB disk cap reached.", file=sys.stderr)
        sys.exit(2)
    print(f"Finished 3-channel Log-Mel cache in {cache_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", type=Path, default=Path("data_manifest.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data_raw"))
    parser.add_argument("--features-dir", type=Path, default=Path("features"))
    parser.add_argument("--mode", choices=["mir", "mert", "whisper", "mel", "all"], default="all")
    parser.add_argument("--max-windows", type=int, default=6)
    parser.add_argument("--mert-model", default="m-a-p/MERT-v1-95M")
    parser.add_argument("--whisper-model", default="openai/whisper-base")
    parser.add_argument("--max-gb", type=float, default=50.0)
    parser.add_argument("--torch-threads", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    import torch

    args = build_parser().parse_args(argv)
    if not args.manifest_csv.exists():
        raise SystemExit(f"Missing manifest: {args.manifest_csv}. Run create_splits.py first.")

    threads = args.torch_threads or max(1, (os.cpu_count() or 4) - 2)
    torch.set_num_threads(threads)
    print(f"Using local CPU with torch_threads={torch.get_num_threads()}")

    with args.manifest_csv.open("r", newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))

    args.features_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = int(args.max_gb * BYTES_PER_GB)
    watched_dirs = [args.data_root, args.features_dir]

    if args.mode in {"mir", "all"}:
        run_mir_track(rows, args.features_dir, watched_dirs, max_bytes, args.max_windows)
    if args.mode in {"mert", "all"}:
        run_mert_track(rows, args.features_dir, watched_dirs, max_bytes, args.max_windows, args.mert_model)
    if args.mode in {"whisper", "all"}:
        run_whisper_track(rows, args.features_dir, watched_dirs, max_bytes, args.max_windows, args.whisper_model)
    if args.mode in {"mel", "all"}:
        run_mel_track(rows, args.features_dir, watched_dirs, max_bytes, args.max_windows)


if __name__ == "__main__":
    main()
