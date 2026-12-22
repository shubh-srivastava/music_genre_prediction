"""Audit downloaded audio dataset for blocking errors and non-blocking warnings.

Uses fast, deadlock-free soundfile + scipy + numpy audio decoding (zero librosa/numba hangs).

Blocking errors (exit non-zero unless --no-fail):
  - Corrupt / unreadable audio files
  - Exact MD5 duplicates across or within genres
  - Active non-silent duration < 15 seconds

Non-blocking warnings (logged to reports/audit_warnings.csv):
  - Artist concentration (>10% of any leaf sub-genre)
  - Near-duplicate titles across genres
  - High silence ratio (>30% near-silent frames)
  - Spectral rolloff (95%) bandwidth skew across genres
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

from config import AUDIO_EXTENSIONS


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_title(text: str) -> str:
    text = re.sub(r"^[A-Za-z0-9_-]{11}__", "", text)
    text = text.lower()
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_mono_resampled(path: Path, target_sr: int) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1, dtype=np.float32)
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        y = resample_poly(y, target_sr // g, sr // g).astype(np.float32, copy=False)
    return np.ascontiguousarray(y, dtype=np.float32)


def frame_rms_and_trim(y: np.ndarray, top_db: float = 30.0, frame_len: int = 2048, hop: int = 512) -> tuple[np.ndarray, np.ndarray]:
    if len(y) < frame_len:
        rms = np.array([float(np.sqrt(np.mean(y ** 2) + 1e-12))], dtype=np.float32)
        return y, rms
    n_frames = (len(y) - frame_len) // hop + 1
    frames = np.lib.stride_tricks.as_strided(
        y,
        shape=(n_frames, frame_len),
        strides=(y.strides[0] * hop, y.strides[0]),
    )
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12).astype(np.float32)
    ref = float(np.max(rms)) + 1e-12
    db = 20.0 * np.log10(rms / ref)
    non_silent = np.where(db > -top_db)[0]
    if len(non_silent) == 0:
        return y[:0], rms
    start = int(non_silent[0] * hop)
    end = int(min(len(y), non_silent[-1] * hop + frame_len))
    return y[start:end], rms


def spectral_rolloff_95(snippet: np.ndarray, sr: int, frame_len: int = 2048, hop: int = 512) -> float:
    if len(snippet) < frame_len:
        return 0.0
    n_frames = (len(snippet) - frame_len) // hop + 1
    frames = np.lib.stride_tricks.as_strided(
        snippet,
        shape=(n_frames, frame_len),
        strides=(snippet.strides[0] * hop, snippet.strides[0]),
    )
    win = np.hanning(frame_len).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * win, axis=1))
    csum = np.cumsum(mag, axis=1)
    totals = csum[:, -1:]
    valid = (totals[:, 0] > 1e-8)
    if not np.any(valid):
        return 0.0
    idx = np.argmax(csum[valid] >= 0.95 * totals[valid], axis=1)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
    return float(np.median(freqs[idx]))


def discover_hierarchical_audio(data_root: Path) -> list[tuple[Path, str, str]]:
    records: list[tuple[Path, str, str]] = []
    for path in sorted(data_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        rel = path.relative_to(data_root)
        parts = rel.parts
        if len(parts) >= 3:
            parent_genre, sub_genre = parts[0], parts[1]
        elif len(parts) == 2:
            parent_genre, sub_genre = parts[0], parts[0]
        else:
            continue
        records.append((path, parent_genre, sub_genre))
    return records


def audit_one(item: tuple[Path, str, str], target_sr: int) -> dict[str, object]:
    path, parent, sub = item
    file_hash = md5_file(path)
    try:
        y = load_mono_resampled(path, target_sr)
        total_sec = len(y) / target_sr
        trimmed, rms = frame_rms_and_trim(y, top_db=30.0)
        active_sec = len(trimmed) / target_sr
        med_rms = float(np.median(rms)) if len(rms) else 0.0
        silence_ratio = float(np.mean(rms < max(1e-4, 0.05 * med_rms))) if len(rms) else 1.0
        center_len = min(len(trimmed), target_sr * 20)
        start = max(0, (len(trimmed) - center_len) // 2)
        ro95 = spectral_rolloff_95(trimmed[start : start + center_len], target_sr)
        return {
            "ok": True,
            "path": path,
            "parent": parent,
            "sub": sub,
            "md5": file_hash,
            "total_sec": total_sec,
            "active_sec": active_sec,
            "silence_ratio": silence_ratio,
            "ro95": ro95,
            "error": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "path": path,
            "parent": parent,
            "sub": sub,
            "md5": file_hash,
            "error": str(exc)[:250],
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data_raw"))
    parser.add_argument("--plan-csv", type=Path, default=Path("data_plan.csv"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--sample-rate", type=int, default=22_050)
    parser.add_argument("--min-active-seconds", type=float, default=15.0)
    parser.add_argument("--artist-warn-threshold", type=float, default=0.10)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--no-fail", action="store_true", help="Exit 0 even if blocking errors are found.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.data_root.exists():
        raise SystemExit(f"Data root does not exist: {args.data_root}")

    args.report_dir.mkdir(parents=True, exist_ok=True)

    meta_by_vid: dict[str, dict[str, str]] = {}
    if args.plan_csv.exists():
        with args.plan_csv.open("r", newline="", encoding="utf-8") as fp:
            for row in csv.DictReader(fp):
                meta_by_vid[row.get("video_id", "").strip()] = row

    files = discover_hierarchical_audio(args.data_root)
    if not files:
        raise SystemExit(f"No audio files found under {args.data_root}")

    raw_results: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(audit_one, item, args.sample_rate) for item in files]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Auditing audio"):
            raw_results.append(fut.result())

    # Deterministic ordering by path
    raw_results.sort(key=lambda r: str(r["path"]))

    seen_md5: dict[str, str] = {}
    seen_titles: dict[str, tuple[str, str]] = {}
    blocking_errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    inventory: list[dict[str, object]] = []
    rolloffs_by_sub: dict[str, list[float]] = defaultdict(list)
    artists_by_sub: dict[str, Counter[str]] = defaultdict(Counter)

    for res in raw_results:
        path: Path = res["path"]  # type: ignore[assignment]
        parent = str(res["parent"])
        sub = str(res["sub"])
        file_hash = str(res["md5"])

        stem = path.stem
        video_id = stem.split("__", 1)[0] if "__" in stem else stem
        plan_meta = meta_by_vid.get(video_id, {})
        title = plan_meta.get("title") or (stem.split("__", 1)[1] if "__" in stem else stem)
        artist = plan_meta.get("artist_or_channel", "")

        if not res["ok"]:
            blocking_errors.append({"type": "corrupt_unreadable", "path": str(path), "detail": str(res["error"])})
            continue

        if file_hash in seen_md5:
            blocking_errors.append(
                {"type": "exact_duplicate_md5", "path": str(path), "detail": f"Matches {seen_md5[file_hash]}"}
            )
            continue
        seen_md5[file_hash] = str(path)

        total_sec = float(res["total_sec"])
        active_sec = float(res["active_sec"])
        silence_ratio = float(res["silence_ratio"])
        rolloff_95 = float(res["ro95"])

        if active_sec < args.min_active_seconds:
            blocking_errors.append(
                {
                    "type": "too_short_active_audio",
                    "path": str(path),
                    "detail": f"active={active_sec:.1f}s < {args.min_active_seconds:.1f}s (total={total_sec:.1f}s)",
                }
            )
            continue

        if silence_ratio > 0.30:
            warnings.append(
                {"type": "high_silence_ratio", "sub_genre": sub, "path": str(path), "detail": f"silence_ratio={silence_ratio:.2%}"}
            )

        rolloffs_by_sub[sub].append(rolloff_95)

        nt = normalize_title(title)
        if nt and nt in seen_titles and seen_titles[nt][0] != sub:
            warnings.append(
                {
                    "type": "cross_genre_title_overlap",
                    "sub_genre": sub,
                    "path": str(path),
                    "detail": f"Similar title in {seen_titles[nt][0]}: {seen_titles[nt][1]}",
                }
            )
        elif nt:
            seen_titles[nt] = (sub, str(path))

        if artist:
            artists_by_sub[sub][artist] += 1

        inventory.append(
            {
                "song_id": f"{sub}__{video_id}",
                "video_id": video_id,
                "parent_genre": parent,
                "sub_genre": sub,
                "path": str(path),
                "title": title,
                "artist_or_channel": artist,
                "total_seconds": f"{total_sec:.2f}",
                "active_seconds": f"{active_sec:.2f}",
                "silence_ratio": f"{silence_ratio:.4f}",
                "rolloff_95_hz": f"{rolloff_95:.1f}",
                "md5": file_hash,
            }
        )

    # Artist concentration warnings (NON-BLOCKING)
    for sub, counter in sorted(artists_by_sub.items()):
        total_sub = sum(counter.values())
        if total_sub == 0:
            continue
        for artist_name, cnt in counter.most_common(5):
            share = cnt / total_sub
            if share > args.artist_warn_threshold:
                warnings.append(
                    {
                        "type": "artist_concentration",
                        "sub_genre": sub,
                        "path": "",
                        "detail": f"{artist_name}: {cnt}/{total_sub} tracks ({share:.1%})",
                    }
                )

    medians = {sub: float(np.median(vals)) for sub, vals in rolloffs_by_sub.items() if vals}
    if medians:
        lo_sub = min(medians, key=medians.get)
        hi_sub = max(medians, key=medians.get)
        if medians[hi_sub] - medians[lo_sub] > 2500.0:
            warnings.append(
                {
                    "type": "bandwidth_skew",
                    "sub_genre": f"{lo_sub} vs {hi_sub}",
                    "path": "",
                    "detail": f"Median 95% rolloff spans {medians[lo_sub]:.0f} Hz ({lo_sub}) to {medians[hi_sub]:.0f} Hz ({hi_sub})",
                }
            )

    inv_path = args.report_dir / "audit_inventory.csv"
    if inventory:
        with inv_path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(inventory[0].keys()))
            writer.writeheader()
            writer.writerows(inventory)

    warn_path = args.report_dir / "audit_warnings.csv"
    with warn_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["type", "sub_genre", "path", "detail"])
        writer.writeheader()
        writer.writerows(warnings)

    err_path = args.report_dir / "audit_errors.csv"
    with err_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["type", "path", "detail"])
        writer.writeheader()
        writer.writerows(blocking_errors)

    print("\n================ AUDIT SUMMARY ================")
    print(f"  Valid tracks     : {len(inventory)}")
    print(f"  Blocking errors  : {len(blocking_errors)} (saved to {err_path})")
    print(f"  Warnings (info)  : {len(warnings)} (saved to {warn_path})")
    print(f"  Inventory saved  : {inv_path}")

    by_sub = Counter(str(r["sub_genre"]) for r in inventory)
    for sub, cnt in sorted(by_sub.items()):
        med_ro = medians.get(sub, 0.0)
        print(f"    {sub:22s}: {cnt:3d} valid | median 95% rolloff = {med_ro:6.0f} Hz")

    if blocking_errors and not args.no_fail:
        print("AUDIT FAILED due to blocking errors. Inspect reports/audit_errors.csv.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
