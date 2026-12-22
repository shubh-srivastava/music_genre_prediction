"""Fetch YouTube Music playlist track metadata (without downloading audio)
and generate a clean, deduplicated dataset plan CSV for user review/approval.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

PLAYLISTS: list[dict[str, str]] = [
    # 1. indian_traditional / indian_classical
    {
        "parent_genre": "indian_traditional",
        "sub_genre": "indian_classical",
        "playlist_title": "Hindustani Essentials",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_lyuGyT2hcVaZaLltpUTw-2zy-9Jz0nTlY",
    },
    {
        "parent_genre": "indian_traditional",
        "sub_genre": "indian_classical",
        "playlist_title": "Iconic Hindustani Instrumentalists",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_neF4do5j5neMO-95aOvORVHscbY4RPWXE",
    },
    {
        "parent_genre": "indian_traditional",
        "sub_genre": "indian_classical",
        "playlist_title": "Legendary Carnatic Instrumentalists",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_kRneT6FqFp0L8_i1YNetN8TuPmNKtRf6U",
    },
    {
        "parent_genre": "indian_traditional",
        "sub_genre": "indian_classical",
        "playlist_title": "Carnatic Essentials",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_lGCIuty60Rwpfv_C841kKqn-1jZvggfZY",
    },
    {
        "parent_genre": "indian_traditional",
        "sub_genre": "indian_classical",
        "playlist_title": "Morning Ragas",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_kray03jCpPlx-c1-IZzdl95dJgpvIUsyQ",
    },
    {
        "parent_genre": "indian_traditional",
        "sub_genre": "indian_classical",
        "playlist_title": "Women in Hindustani Classical Music",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_kmJISQVSFfSBxFHpm5aqrXbp0DpR673Gc",
    },
    # 2. indian_traditional / ghazal
    {
        "parent_genre": "indian_traditional",
        "sub_genre": "ghazal",
        "playlist_title": "Karvaan-e-Ghazal",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_lUmSYUAE42YwpZmrRmLS6rBvfeaZ1y_P4",
    },
    {
        "parent_genre": "indian_traditional",
        "sub_genre": "ghazal",
        "playlist_title": "Ghazal Essentials",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_nusa99pjb23HT86uCZf-JW2rjJIGnpp_g",
    },
    {
        "parent_genre": "indian_traditional",
        "sub_genre": "ghazal",
        "playlist_title": "Ghazal Essential (Community)",
        "playlist_url": "https://music.youtube.com/playlist?list=PLW45Dblc4RKaqlk2FLuTnBraUyF0KDtbj",
    },
    # 3. retro_bollywood
    {
        "parent_genre": "retro_bollywood",
        "sub_genre": "retro_bollywood",
        "playlist_title": "'50s Bollywood",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_k7C45LJUeWDCzs4IuKwKaCk-JZtMIkhCI",
    },
    {
        "parent_genre": "retro_bollywood",
        "sub_genre": "retro_bollywood",
        "playlist_title": "'60s Bollywood",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_lISh_qn3hnV_pcM0XNDl7kKMfW9rIruUY",
    },
    {
        "parent_genre": "retro_bollywood",
        "sub_genre": "retro_bollywood",
        "playlist_title": "70s Bollywood Romance",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_nuzXeIyp6SaQDL_0PRF0T-dh6g6SjMw6Y",
    },
    # 4. edm
    {
        "parent_genre": "edm",
        "sub_genre": "edm",
        "playlist_title": "Energizing EDM",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_kIlC_He_q02_we1RKAq1_4JEYmueTqnGs",
    },
    {
        "parent_genre": "edm",
        "sub_genre": "edm",
        "playlist_title": "'10s EDM",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_mGt2vOEjyX4yUCxY4OrzVzZLR8nPXGPgE",
    },
    {
        "parent_genre": "edm",
        "sub_genre": "edm",
        "playlist_title": "Feeling Epic EDM",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_nBQm8_YpP--R6zU8p3dypKm1QKqzWY6qU",
    },
    # 5. hiphop / punjabi_hiphop_trap (processed BEFORE desi_hiphop so shared Punjabi trap tracks stay here)
    {
        "parent_genre": "hiphop",
        "sub_genre": "punjabi_hiphop_trap",
        "playlist_title": "Punjabi Hip Hop Hits",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_k5OicslPLzEMgpcyeTgam0J1rvvt0h6Ys",
    },
    {
        "parent_genre": "hiphop",
        "sub_genre": "punjabi_hiphop_trap",
        "playlist_title": "punjabi hip hop hits (Community)",
        "playlist_url": "https://music.youtube.com/playlist?list=PLmSRmeiZHhfWZrFZW4CjFrkQmpjvoQQ__",
    },
    {
        "parent_genre": "hiphop",
        "sub_genre": "punjabi_hiphop_trap",
        "playlist_title": "Top 50 Punjabi Gangster songs & Mafia Hits",
        "playlist_url": "https://music.youtube.com/playlist?list=PLL9nImW1fpzBo8JufQP2-Igcg9mZi_2yh",
    },
    # 6. hiphop / desi_hiphop
    {
        "parent_genre": "hiphop",
        "sub_genre": "desi_hiphop",
        "playlist_title": "Next Wave: Desi Hip Hop",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_lkfuM4Tjwc_1D3cyzECzM2TjcjWj0AZ5k",
    },
    {
        "parent_genre": "hiphop",
        "sub_genre": "desi_hiphop",
        "playlist_title": "Seedhe Maut | Krsna",
        "playlist_url": "https://music.youtube.com/playlist?list=PLjO_y5MnGYt4eQgLhkeDBPvcqMBCyvc76",
    },
    {
        "parent_genre": "hiphop",
        "sub_genre": "desi_hiphop",
        "playlist_title": "DESI HIP HOP PLAYLIST (Community)",
        "playlist_url": "https://music.youtube.com/playlist?list=PLtlu7gv0lIvEO-MozJ4UNW0YgA8rhWifg",
    },
    # 7. modern_melodic / acoustic_indie
    {
        "parent_genre": "modern_melodic",
        "sub_genre": "acoustic_indie",
        "playlist_title": "Uncut Indian Indie",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_n6jK9GV8FBmdPDSDCmBlo6PA1QNklTAYM",
    },
    {
        "parent_genre": "modern_melodic",
        "sub_genre": "acoustic_indie",
        "playlist_title": "Indie Baarish",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_lr9crIng62P8YJNuQBOnaEdxCcs8Wwlm0",
    },
    {
        "parent_genre": "modern_melodic",
        "sub_genre": "acoustic_indie",
        "playlist_title": "Indian Indie Blues",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_msj5es93b9kQbZ-aeMA9djcJU80cdg-GE",
    },
    # 8. modern_melodic / bollywood_romantic
    {
        "parent_genre": "modern_melodic",
        "sub_genre": "bollywood_romantic",
        "playlist_title": "Bollywood Love Aaj Kal",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_kvB-Tek1AZcCVmlbyA8iDfBgD4hPxgec8",
    },
    {
        "parent_genre": "modern_melodic",
        "sub_genre": "bollywood_romantic",
        "playlist_title": "Midnight Romance: Hindi",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_mcMBXir4RT5m0mkGIRtbwFOtD4nbiVSvg",
    },
    {
        "parent_genre": "modern_melodic",
        "sub_genre": "bollywood_romantic",
        "playlist_title": "Bollywood Romance Essentials",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_mgEm8q7vw-VJ8DeKUOCZqKgileRj9GnQ4",
    },
    # 9. desi_dance / punjabi (Traditional / high-energy dhol Bhangra & Folk)
    {
        "parent_genre": "desi_dance",
        "sub_genre": "punjabi",
        "playlist_title": "90s Punjabi Party",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_m5Xb_W2S5KWSphNrfhLmT4tD2tJCI95I4",
    },
    {
        "parent_genre": "desi_dance",
        "sub_genre": "punjabi",
        "playlist_title": "Bhangra Bangers",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_kPXMN4aEfutjBW-XB5MKv6KNe0AtTcBtc",
    },
    {
        "parent_genre": "desi_dance",
        "sub_genre": "punjabi",
        "playlist_title": "Old Wedding Bhangra Songs",
        "playlist_url": "https://music.youtube.com/playlist?list=PLHZ_uB4Na28xi5LO37W59YulOJHjlTrCF",
    },
    # 10. desi_dance / bollywood_dance (Upbeat modern 2005-2026 Bollywood dance / party / item hits)
    {
        "parent_genre": "desi_dance",
        "sub_genre": "bollywood_dance",
        "playlist_title": "10s Bollywood Dance",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_kkmYQJUx6MqEE1Uj3Y0UhBxzwOfAWpHm0",
    },
    {
        "parent_genre": "desi_dance",
        "sub_genre": "bollywood_dance",
        "playlist_title": "Bollywood Dance Essentials",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_m1SfwuulEBVcweY5bCV8jJ6ZCn8M2gKGM",
    },
    {
        "parent_genre": "desi_dance",
        "sub_genre": "bollywood_dance",
        "playlist_title": "00s Bollywood Dance",
        "playlist_url": "https://music.youtube.com/playlist?list=RDCLAK5uy_nWw3L1vcgAaz_YeU70VZkhHeomK4IBUBo",
    },
]

# Known Punjabi trap/hip-hop artists to exclude if they accidentally show up in desi_hiphop or punjabi bhangra
PUNJABI_TRAP_ARTISTS = {
    "sidhu moose wala",
    "ap dhillon",
    "karan aujla",
    "shubh",
    "wazir patar",
    "cheema y",
    "prem dhillon",
    "navaan sandhu",
    "gurinder gill",
}

TARGET_PER_LEAF = 125
OOD_RESERVE_PER_LEAF = 20


def assign_balanced_statuses(all_rows: list[dict[str, object]]) -> None:
    """Round-robin select tracks evenly across playlists within each leaf genre."""
    # Group non-excluded row indices by (sub_genre, playlist_title)
    by_sub_pl: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(all_rows):
        if row["status"] != "excluded":
            by_sub_pl[str(row["sub_genre"])][str(row["playlist_title"])].append(i)

    for sub, pl_map in by_sub_pl.items():
        # Preserve original playlist declaration order for this sub_genre
        pl_names = list(pl_map.keys())
        cursors = {p: 0 for p in pl_names}
        ordered_indices: list[int] = []
        while True:
            progressed = False
            for p in pl_names:
                if cursors[p] < len(pl_map[p]):
                    ordered_indices.append(pl_map[p][cursors[p]])
                    cursors[p] += 1
                    progressed = True
            if not progressed:
                break

        for rank, idx in enumerate(ordered_indices):
            if rank < TARGET_PER_LEAF:
                all_rows[idx]["status"] = "selected"
            elif rank < TARGET_PER_LEAF + OOD_RESERVE_PER_LEAF:
                all_rows[idx]["status"] = "ood_reserve"
            else:
                all_rows[idx]["status"] = "overflow_reserve"


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def fetch_playlist_entries(url: str) -> list[dict]:
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--dump-json",
        "--no-warnings",
        "--ignore-errors",
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    entries: list[dict] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not entries and proc.returncode != 0:
        print(f"  WARNING: failed to fetch {url}: {proc.stderr.strip()[:300]}", file=sys.stderr)
    return entries


def main() -> None:
    seen_video_ids: dict[str, str] = {}
    seen_titles: dict[str, str] = {}

    playlist_summaries: list[dict[str, object]] = []
    all_rows: list[dict[str, object]] = []
    selected_counts: Counter[str] = Counter()
    ood_counts: Counter[str] = Counter()

    rebalance_only = "--from-audit" in sys.argv
    fetch_missing = "--fetch-missing" in sys.argv
    append_sub: str | None = None
    if "--append-subgenre" in sys.argv:
        pos = sys.argv.index("--append-subgenre")
        if pos + 1 < len(sys.argv):
            append_sub = sys.argv[pos + 1]

    plan_out = Path("data_plan.csv")
    pl_out = Path("playlists_catalog.csv")
    full_out = Path("data_plan_full_audit.csv")

    # Fast incremental mode: keep all existing selected rows in data_plan.csv,
    # migrate punjabi -> desi_dance, and fetch only the newly added sub_genre playlists.
    if append_sub is not None and plan_out.exists():
        print(f"Incremental update of {plan_out}: migrating parent_genre and adding sub_genre={append_sub!r} ...")
        with plan_out.open("r", newline="", encoding="utf-8") as fp:
            existing_rows = list(csv.DictReader(fp))
        # Update punjabi parent_genre -> desi_dance and drop any previous rows of append_sub
        kept_existing: list[dict[str, object]] = []
        for r in existing_rows:
            if r["sub_genre"] == "punjabi":
                r["parent_genre"] = "desi_dance"
            if r["sub_genre"] == append_sub:
                continue
            kept_existing.append(r)
            seen_video_ids[str(r["video_id"])] = str(r["sub_genre"])
            nt = normalize_text(str(r["title"]))
            if nt:
                seen_titles[nt] = str(r["sub_genre"])

        new_rows: list[dict[str, object]] = []
        new_pl_summaries: list[dict[str, object]] = []
        target_pls = [p for p in PLAYLISTS if p["sub_genre"] == append_sub]
        for idx, pl in enumerate(target_pls, start=1):
            parent, sub, pl_title, pl_url = pl["parent_genre"], pl["sub_genre"], pl["playlist_title"], pl["playlist_url"]
            max_dur = 1800 if sub == "indian_classical" else 720
            min_dur = 90
            print(f"[{idx:02d}/{len(target_pls)}] Fetching {parent}/{sub} :: {pl_title} ...")
            entries = fetch_playlist_entries(pl_url)
            for entry in entries:
                video_id = entry.get("id") or ""
                title = (entry.get("title") or "").strip()
                channel = re.sub(r"\s*-\s*Topic$", "", (entry.get("channel") or entry.get("uploader") or "").strip())
                duration = entry.get("duration")
                if not video_id or not title or title in {"[Deleted video]", "[Private video]"}:
                    continue
                norm_title = normalize_text(title)
                combined_lower = f"{title} {channel}".lower()
                status, reason = "valid", ""
                if duration is None:
                    status, reason = "excluded", "missing_duration"
                elif duration < min_dur:
                    status, reason = "excluded", f"too_short(<{min_dur}s)"
                elif duration > max_dur:
                    status, reason = "excluded", f"too_long(>{max_dur}s)"
                elif video_id in seen_video_ids:
                    prev_sub = seen_video_ids[video_id]
                    status = "excluded"
                    reason = "duplicate_within_genre" if prev_sub == sub else f"duplicate_cross_genre({prev_sub})"
                elif norm_title and norm_title in seen_titles:
                    prev_sub = seen_titles[norm_title]
                    status = "excluded"
                    reason = "dup_title_within_genre" if prev_sub == sub else f"dup_title_cross_genre({prev_sub})"
                elif any(a in combined_lower for a in PUNJABI_TRAP_ARTISTS):
                    status, reason = "excluded", "punjabi_trap_artist_filter"

                if status == "valid":
                    seen_video_ids[video_id] = sub
                    if norm_title:
                        seen_titles[norm_title] = sub

                new_rows.append(
                    {
                        "parent_genre": parent,
                        "sub_genre": sub,
                        "status": status,
                        "filter_reason": reason,
                        "title": title,
                        "artist_or_channel": channel,
                        "duration_seconds": int(duration) if duration is not None else "",
                        "duration_minutes": f"{duration / 60.0:.2f}" if duration is not None else "",
                        "video_id": video_id,
                        "track_url": f"https://music.youtube.com/watch?v={video_id}",
                        "playlist_title": pl_title,
                        "playlist_url": pl_url,
                    }
                )

        assign_balanced_statuses(new_rows)
        selected_new = [r for r in new_rows if r["status"] == "selected"]
        merged = kept_existing + selected_new

        with plan_out.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(merged[0].keys()))
            writer.writeheader()
            writer.writerows(merged)

        # Update playlists_catalog.csv cleanly
        existing_pls: list[dict[str, object]] = []
        if pl_out.exists():
            with pl_out.open("r", newline="", encoding="utf-8") as fp:
                for r in csv.DictReader(fp):
                    if r["sub_genre"] == "punjabi":
                        r["parent_genre"] = "desi_dance"
                    if r["sub_genre"] != append_sub:
                        existing_pls.append(r)
        for pl in target_pls:
            pr = [r for r in new_rows if r["playlist_url"] == pl["playlist_url"]]
            new_pl_summaries.append(
                {
                    "parent_genre": pl["parent_genre"],
                    "sub_genre": pl["sub_genre"],
                    "playlist_title": pl["playlist_title"],
                    "playlist_url": pl["playlist_url"],
                    "raw_tracks": len(pr),
                    "selected_tracks": sum(1 for r in pr if r["status"] == "selected"),
                    "ood_reserve_tracks": sum(1 for r in pr if r["status"] == "ood_reserve"),
                    "overflow_tracks": sum(1 for r in pr if r["status"] == "overflow_reserve"),
                    "filtered_or_dup": sum(1 for r in pr if r["status"] == "excluded"),
                }
            )
        all_pls = existing_pls + new_pl_summaries
        with pl_out.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(all_pls[0].keys()))
            writer.writeheader()
            writer.writerows(all_pls)

        by_sub = Counter(f"{r['parent_genre']} / {r['sub_genre']}" for r in merged)
        print("\n================ UPDATED data_plan.csv SUMMARY ================")
        for k, v in sorted(by_sub.items()):
            print(f"  {k:40s}: {v:3d} selected")
        print(f"Total selected tracks in {plan_out}: {len(merged)}")
        return

    existing_urls: set[str] = set()
    if (rebalance_only or fetch_missing) and full_out.exists():
        print(f"Loading existing audit rows from {full_out} ...")
        with full_out.open("r", newline="", encoding="utf-8") as fp:
            all_rows = list(csv.DictReader(fp))
        for r in all_rows:
            existing_urls.add(str(r["playlist_url"]))
            if r["status"] != "excluded":
                seen_video_ids[str(r["video_id"])] = str(r["sub_genre"])
                nt = normalize_text(str(r["title"]))
                if nt:
                    seen_titles[nt] = str(r["sub_genre"])

    if not rebalance_only:
        for idx, pl in enumerate(PLAYLISTS, start=1):
            parent = pl["parent_genre"]
            sub = pl["sub_genre"]
            pl_title = pl["playlist_title"]
            pl_url = pl["playlist_url"]
            if fetch_missing and pl_url in existing_urls:
                continue
            max_dur = 1800 if sub == "indian_classical" else 720
            min_dur = 90

            print(f"[{idx:02d}/{len(PLAYLISTS)}] Fetching {parent}/{sub} :: {pl_title} ...")
            entries = fetch_playlist_entries(pl_url)

            for entry in entries:
                video_id = entry.get("id") or ""
                title = (entry.get("title") or "").strip()
                channel = (entry.get("channel") or entry.get("uploader") or "").strip()
                channel = re.sub(r"\s*-\s*Topic$", "", channel)
                duration = entry.get("duration")

                if not video_id or not title or title in {"[Deleted video]", "[Private video]"}:
                    continue

                norm_title = normalize_text(title)
                combined_lower = f"{title} {channel}".lower()

                status = "valid"
                reason = ""

                if duration is None:
                    status = "excluded"
                    reason = "missing_duration"
                elif duration < min_dur:
                    status = "excluded"
                    reason = f"too_short(<{min_dur}s)"
                elif duration > max_dur:
                    status = "excluded"
                    reason = f"too_long(>{max_dur}s)"
                elif video_id in seen_video_ids:
                    prev_sub = seen_video_ids[video_id]
                    status = "excluded"
                    reason = "duplicate_within_genre" if prev_sub == sub else f"duplicate_cross_genre({prev_sub})"
                elif norm_title and norm_title in seen_titles:
                    prev_sub = seen_titles[norm_title]
                    status = "excluded"
                    reason = "dup_title_within_genre" if prev_sub == sub else f"dup_title_cross_genre({prev_sub})"
                elif sub in {"desi_hiphop", "punjabi"} and any(a in combined_lower for a in PUNJABI_TRAP_ARTISTS):
                    status = "excluded"
                    reason = "punjabi_trap_artist_filter"

                if status == "valid":
                    seen_video_ids[video_id] = sub
                    if norm_title:
                        seen_titles[norm_title] = sub

                all_rows.append(
                    {
                        "parent_genre": parent,
                        "sub_genre": sub,
                        "status": status,
                        "filter_reason": reason,
                        "title": title,
                        "artist_or_channel": channel,
                        "duration_seconds": int(duration) if duration is not None else "",
                        "duration_minutes": f"{duration / 60.0:.2f}" if duration is not None else "",
                        "video_id": video_id,
                        "track_url": f"https://music.youtube.com/watch?v={video_id}",
                        "playlist_title": pl_title,
                        "playlist_url": pl_url,
                    }
                )

    assign_balanced_statuses(all_rows)

    for pl in PLAYLISTS:
        pl_rows = [r for r in all_rows if r["playlist_url"] == pl["playlist_url"]]
        selected_here = sum(1 for r in pl_rows if r["status"] == "selected")
        ood_here = sum(1 for r in pl_rows if r["status"] == "ood_reserve")
        overflow_here = sum(1 for r in pl_rows if r["status"] == "overflow_reserve")
        excluded_here = sum(1 for r in pl_rows if r["status"] == "excluded")
        playlist_summaries.append(
            {
                "parent_genre": pl["parent_genre"],
                "sub_genre": pl["sub_genre"],
                "playlist_title": pl["playlist_title"],
                "playlist_url": pl["playlist_url"],
                "raw_tracks": len(pl_rows),
                "selected_tracks": selected_here,
                "ood_reserve_tracks": ood_here,
                "overflow_tracks": overflow_here,
                "filtered_or_dup": excluded_here,
            }
        )

    for r in all_rows:
        if r["status"] == "selected":
            selected_counts[str(r["sub_genre"])] += 1
        elif r["status"] == "ood_reserve":
            ood_counts[str(r["sub_genre"])] += 1

    # Write playlists_catalog.csv
    pl_out = Path("playlists_catalog.csv")
    with pl_out.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(playlist_summaries[0].keys()))
        writer.writeheader()
        writer.writerows(playlist_summaries)

    # Write data_plan.csv with ONLY selected tracks (no non-selected rows)
    plan_rows = [r for r in all_rows if r["status"] == "selected"]
    plan_out = Path("data_plan.csv")
    if plan_rows:
        with plan_out.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(plan_rows[0].keys()))
            writer.writeheader()
            writer.writerows(plan_rows)

    # Write full audit trace including excluded/overflow rows
    if all_rows:
        with full_out.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    print("\n================ SUMMARY BY LEAF GENRE ================")
    by_sub: dict[str, list[dict]] = defaultdict(list)
    for r in plan_rows:
        by_sub[f"{r['parent_genre']} / {r['sub_genre']}"].append(r)

    for key in sorted(by_sub.keys()):
        rows = by_sub[key]
        sel = [r for r in rows if r["status"] == "selected"]
        ood = [r for r in rows if r["status"] == "ood_reserve"]
        artists = Counter(r["artist_or_channel"] for r in sel if r["artist_or_channel"])
        top3 = ", ".join(f"{a} ({c})" for a, c in artists.most_common(3))
        durs = [int(r["duration_seconds"]) / 60.0 for r in sel if r["duration_seconds"] != ""]
        med = sorted(durs)[len(durs) // 2] if durs else 0.0
        print(f"  {key:40s} | selected={len(sel):3d} | ood={len(ood):2d} | med={med:4.1f}m | top artists: {top3}")

    print(f"\nTotal selected: {sum(selected_counts.values())} | Total OOD reserve: {sum(ood_counts.values())}")
    print(f"Wrote: {pl_out}, {plan_out}, {full_out}")


if __name__ == "__main__":
    main()
