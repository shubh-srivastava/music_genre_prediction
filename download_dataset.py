"""Resumable audio downloader for approved selected tracks in data_plan.csv.

Enforces a hard disk-size safety cap (default 50 GB) across data_raw/ and features/
and saves uniform 192 kbps MP3 audio into data_raw/<parent_genre>/<sub_genre>/.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm


BYTES_PER_GB = 1024 ** 3


def safe_filename(text: str, max_len: int = 80) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return (cleaned[:max_len].strip(" .")) or "track"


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


def find_existing_file(out_dir: Path, video_id: str) -> Path | None:
    if not out_dir.exists():
        return None
    matches = list(out_dir.glob(f"{video_id}__*.mp3"))
    for m in matches:
        if m.is_file() and m.stat().st_size > 10_000:
            return m
    return None


def download_one(
    row: dict[str, str],
    output_root: Path,
    audio_quality: str,
    max_bytes: int,
    watched_dirs: list[Path],
    size_lock: threading.Lock,
    stop_event: threading.Event,
) -> dict[str, object]:
    parent = row["parent_genre"].strip()
    sub = row["sub_genre"].strip()
    video_id = row["video_id"].strip()
    title = row["title"].strip()
    url = row["track_url"].strip()

    out_dir = output_root / parent / sub
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = find_existing_file(out_dir, video_id)
    if existing is not None:
        return {
            "video_id": video_id,
            "parent_genre": parent,
            "sub_genre": sub,
            "title": title,
            "status": "skipped_existing",
            "output_path": str(existing),
            "size_bytes": existing.stat().st_size,
            "error": "",
        }

    if stop_event.is_set():
        return {
            "video_id": video_id,
            "parent_genre": parent,
            "sub_genre": sub,
            "title": title,
            "status": "aborted_size_cap",
            "output_path": "",
            "size_bytes": 0,
            "error": "50GB disk cap reached",
        }

    with size_lock:
        current_bytes = directory_size_bytes(watched_dirs)
        if current_bytes >= max_bytes:
            stop_event.set()
            return {
                "video_id": video_id,
                "parent_genre": parent,
                "sub_genre": sub,
                "title": title,
                "status": "aborted_size_cap",
                "output_path": "",
                "size_bytes": 0,
                "error": f"Disk cap exceeded ({current_bytes / BYTES_PER_GB:.2f} GB >= {max_bytes / BYTES_PER_GB:.2f} GB)",
            }

    stem = f"{video_id}__{safe_filename(title)}"
    out_template = str(out_dir / f"{stem}.%(ext)s")
    expected_mp3 = out_dir / f"{stem}.mp3"

    cmd = [
        "yt-dlp",
        "-x",
        "--audio-format",
        "mp3",
        "--audio-quality",
        audio_quality,
        "--no-playlist",
        "--no-warnings",
        "--retries",
        "2",
        "--fragment-retries",
        "2",
        "-o",
        out_template,
        url,
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
        )
    except subprocess.TimeoutExpired:
        return {
            "video_id": video_id,
            "parent_genre": parent,
            "sub_genre": sub,
            "title": title,
            "status": "failed",
            "output_path": "",
            "size_bytes": 0,
            "error": "download timeout (240s)",
        }

    if proc.returncode == 0 and expected_mp3.exists() and expected_mp3.stat().st_size > 10_000:
        fsize = expected_mp3.stat().st_size
        with size_lock:
            current_bytes = directory_size_bytes(watched_dirs)
            if current_bytes >= max_bytes:
                stop_event.set()
        return {
            "video_id": video_id,
            "parent_genre": parent,
            "sub_genre": sub,
            "title": title,
            "status": "downloaded",
            "output_path": str(expected_mp3),
            "size_bytes": fsize,
            "error": "",
        }

    # Check if yt-dlp wrote a slightly different sanitized filename with the same video_id prefix
    found = find_existing_file(out_dir, video_id)
    if found is not None:
        return {
            "video_id": video_id,
            "parent_genre": parent,
            "sub_genre": sub,
            "title": title,
            "status": "downloaded",
            "output_path": str(found),
            "size_bytes": found.stat().st_size,
            "error": "",
        }

    err_msg = (proc.stderr or proc.stdout or "unknown error").strip().splitlines()
    short_err = err_msg[-1][:300] if err_msg else "unknown error"
    return {
        "video_id": video_id,
        "parent_genre": parent,
        "sub_genre": sub,
        "title": title,
        "status": "failed",
        "output_path": "",
        "size_bytes": 0,
        "error": short_err,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-csv", type=Path, default=Path("data_plan.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data_raw"))
    parser.add_argument("--features-dir", type=Path, default=Path("features"))
    parser.add_argument("--log-csv", type=Path, default=Path("reports/download_log.csv"))
    parser.add_argument("--audio-quality", default="192K")
    parser.add_argument("--max-gb", type=float, default=50.0, help="Hard stop if watched dirs reach this size in GB.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of tracks to download (0 = all).")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.plan_csv.exists():
        raise SystemExit(f"Missing plan CSV: {args.plan_csv}")

    with args.plan_csv.open("r", newline="", encoding="utf-8") as fp:
        rows = [r for r in csv.DictReader(fp) if r.get("status", "selected") == "selected"]

    if args.limit > 0:
        rows = rows[: args.limit]

    max_bytes = int(args.max_gb * BYTES_PER_GB)
    watched_dirs = [args.output_dir, args.features_dir]
    initial_bytes = directory_size_bytes(watched_dirs)

    print(f"Loaded {len(rows)} selected tracks from {args.plan_csv}")
    print(f"Output root: {args.output_dir} | Hard disk cap: {args.max_gb:.1f} GB (current: {initial_bytes / BYTES_PER_GB:.2f} GB)")
    if initial_bytes >= max_bytes:
        print("STOPPING: Disk cap already reached before download started.")
        sys.exit(2)

    size_lock = threading.Lock()
    stop_event = threading.Event()
    results: list[dict[str, object]] = []

    args.log_csv.parent.mkdir(parents=True, exist_ok=True)
    counts = {"downloaded": 0, "skipped_existing": 0, "failed": 0, "aborted_size_cap": 0}

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(
                download_one,
                row,
                args.output_dir,
                args.audio_quality,
                max_bytes,
                watched_dirs,
                size_lock,
                stop_event,
            )
            for row in rows
        ]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading"):
            res = fut.result()
            results.append(res)
            st = str(res["status"])
            counts[st] = counts.get(st, 0) + 1
            if st == "aborted_size_cap":
                stop_event.set()

    fieldnames = ["video_id", "parent_genre", "sub_genre", "title", "status", "output_path", "size_bytes", "error"]
    with args.log_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    final_bytes = directory_size_bytes(watched_dirs)
    print("\n================ DOWNLOAD SUMMARY ================")
    for k, v in counts.items():
        print(f"  {k:18s}: {v}")
    print(f"  Total size on disk: {final_bytes / BYTES_PER_GB:.2f} GB / {args.max_gb:.1f} GB cap")
    print(f"  Download log saved: {args.log_csv}")

    if stop_event.is_set():
        print("STOPPED EARLY: 50 GB disk cap reached.", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
