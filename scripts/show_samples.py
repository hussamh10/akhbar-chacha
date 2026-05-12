#!/usr/bin/env python
"""Print readable samples from prod transcripts so a human can spot-check quality.

For each video: pull info.json metadata (title/channel/upload_date/description),
read merged.json, print 3 evenly-spaced passages with timestamps + speaker tags,
and flag any segments with compression_ratio > 2.4 or avg_logprob < -1.0
(known proxies for hallucination / repetition loops / low confidence).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_info(video_dir: Path, video_id: str) -> dict:
    p = video_dir / f"{video_id}.info.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def fmt_ts(s: float) -> str:
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = s - h * 3600 - m * 60
    if h > 0:
        return f"{h:d}:{m:02d}:{sec:05.2f}"
    return f"{m:02d}:{sec:05.2f}"


def show_video(video_id: str, work_dir: Path, video_dir: Path, run_tag: str) -> None:
    merged_path = work_dir / video_id / run_tag / "merged.json"
    if not merged_path.exists():
        print(f"!! {video_id}: no merged.json at {merged_path}")
        return
    d = json.loads(merged_path.read_text(encoding="utf-8"))
    info = load_info(video_dir, video_id)

    title = (info.get("title") or "").strip() or "(no title)"
    channel = info.get("channel") or info.get("uploader") or "?"
    upload = info.get("upload_date") or "?"
    description = (info.get("description") or "").strip().splitlines()[:1]
    descline = description[0] if description else ""

    print("=" * 88)
    print(f"# {video_id}    [{channel}, {upload}]")
    print(f"  Title: {title[:120]}")
    if descline:
        print(f"  Desc:  {descline[:120]}")
    print(f"  Duration: {d['audio_duration_s']:.0f}s  |  Segments: {len(d['segments'])}  |  "
          f"RTF: {d['rtf']:.4f}  |  Backend: {d['backend']}/{d['model']}")

    segs = d["segments"]
    if not segs:
        print("  (no transcribed segments)")
        return

    # Speaker counts
    speakers: dict[str, float] = {}
    for s in segs:
        if s.get("speaker"):
            speakers[s["speaker"]] = speakers.get(s["speaker"], 0.0) + (s["end"] - s["start"])
    if speakers:
        print(f"  Speakers ({len(speakers)}): "
              + ", ".join(f"{k}={v:.0f}s" for k, v in sorted(speakers.items(), key=lambda x: -x[1])))

    # Pick 3 evenly-spaced segments (early/mid/late) — but skip very short ones
    long_enough = [s for s in segs if (s["end"] - s["start"]) >= 5.0]
    if len(long_enough) >= 3:
        picks = [long_enough[i * (len(long_enough) - 1) // 2] for i in range(3)]
    else:
        picks = segs[: min(3, len(segs))]

    for label, s in zip(["EARLY", "MID  ", "LATE "], picks):
        spk = s.get("speaker") or "—"
        lp = s.get("avg_logprob")
        cr = s.get("compression_ratio")
        flag = ""
        if lp is not None and lp < -1.0:
            flag += " [LOW_LOGPROB]"
        if cr is not None and cr > 2.4:
            flag += " [HIGH_CR]"
        print(f"\n  -- {label} {fmt_ts(s['start'])}–{fmt_ts(s['end'])} "
              f"[{spk}] lp={lp:.2f} cr={cr:.2f}{flag}")
        print(f"     {s['text']}")

    # Flag any worrying segments anywhere
    flagged = []
    for s in segs:
        bad = []
        if s.get("avg_logprob") is not None and s["avg_logprob"] < -1.0:
            bad.append(f"lp={s['avg_logprob']:.2f}")
        if s.get("compression_ratio") is not None and s["compression_ratio"] > 2.4:
            bad.append(f"cr={s['compression_ratio']:.2f}")
        if bad:
            flagged.append((s, bad))
    if flagged:
        print(f"\n  ⚠ {len(flagged)} flagged segment(s) (low confidence or possible hallucination):")
        for s, bad in flagged[:5]:
            print(f"    {fmt_ts(s['start'])}–{fmt_ts(s['end'])} [{','.join(bad)}] {s['text'][:120]}")
        if len(flagged) > 5:
            print(f"    ... and {len(flagged) - 5} more")
    else:
        print("\n  ✓ No segments flagged for low confidence / hallucination.")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--video-id", action="append", default=[], required=True)
    p.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parent.parent / "work")
    p.add_argument("--video-dir", type=Path, default=Path("/data/hussam/PCSS/videos/@geonews"))
    p.add_argument("--run-tag", type=str, default="prod")
    args = p.parse_args()
    for vid in args.video_id:
        show_video(vid, args.work_dir, args.video_dir, args.run_tag)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
