"""Create leakage-free random song-level 5-fold StratifiedKFold splits.

Splits unique songs strictly BEFORE any windowing or feature extraction.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from sklearn.model_selection import StratifiedKFold


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-csv", type=Path, default=Path("reports/audit_inventory.csv"))
    parser.add_argument("--output-csv", type=Path, default=Path("data_manifest.csv"))
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.inventory_csv.exists():
        raise SystemExit(f"Missing audit inventory: {args.inventory_csv}. Run audit_dataset.py first.")

    with args.inventory_csv.open("r", newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))

    if not rows:
        raise SystemExit("Audit inventory is empty.")

    labels = [r["sub_genre"] for r in rows]
    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)

    fold_assignments = [0] * len(rows)
    for fold_idx, (_, val_indices) in enumerate(skf.split(rows, labels)):
        for i in val_indices:
            fold_assignments[i] = fold_idx

    out_rows: list[dict[str, object]] = []
    for row, fold in zip(rows, fold_assignments):
        out_rows.append(
            {
                "song_id": row["song_id"],
                "video_id": row["video_id"],
                "parent_genre": row["parent_genre"],
                "sub_genre": row["sub_genre"],
                "fold": fold,
                "path": row["path"],
                "title": row["title"],
                "artist_or_channel": row["artist_or_channel"],
                "total_seconds": row["total_seconds"],
                "active_seconds": row["active_seconds"],
            }
        )

    with args.output_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Wrote {len(out_rows)} songs across {args.n_splits} stratified song-level folds to {args.output_csv}")
    for fold in range(args.n_splits):
        sub_counts = Counter(r["sub_genre"] for r in out_rows if r["fold"] == fold)
        summary = ", ".join(f"{k}:{v}" for k, v in sorted(sub_counts.items()))
        print(f"  Fold {fold}: {summary}")


if __name__ == "__main__":
    main()
