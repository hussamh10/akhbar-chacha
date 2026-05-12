#!/usr/bin/env python
"""Batch transcribe a directory (or list) of videos across multiple GPUs."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.asr import AsrConfig
from pipeline.batch import run_batch
from pipeline.diarize import DiarizeConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch-transcribe Urdu news videos.")
    p.add_argument("--video-dir", action="append", default=[], type=Path, required=True,
                   help="Directory of .mp4 videos to process. Repeat for multiple dirs.")
    p.add_argument("--pattern", type=str, default="*.mp4")
    p.add_argument("--work-dir", type=Path, default=REPO_ROOT / "work")
    p.add_argument("--log-file", type=Path, default=REPO_ROOT / "logs" / "batch.jsonl")
    p.add_argument("--run-tag", type=str, default="prod")
    p.add_argument("--gpus", type=str, default="0",
                   help="Comma-separated GPU indices, e.g. '0,1' for both GPUs.")
    p.add_argument("--model", type=str, default="large-v3")
    p.add_argument("--language", type=str, default="ur")
    p.add_argument("--beam-size", type=int, default=5,
                   help="A/B finding: beam=5 sometimes meaningfully better on news.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--compute-type", type=str, default="float16")
    p.add_argument("--no-diarize", action="store_true")
    p.add_argument("--diar-model", type=str, default="pyannote/speaker-diarization-community-1")
    p.add_argument("--max-speakers", type=int, default=5,
                   help="Pyannote 4 over-segments news with intro stings; cap helps.")
    p.add_argument("--no-resume", action="store_true",
                   help="Don't skip videos whose merged.json already exists.")
    p.add_argument("--limit", type=int, default=None,
                   help="Process at most this many videos (after sorting).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    missing = [d for d in args.video_dir if not d.exists()]
    if missing:
        print(f"video-dir(s) not found: {missing}", file=sys.stderr)
        return 2

    # Collect from each dir; dedupe by video_id (filename stem) so the same
    # YouTube ID copied across dirs doesn't process twice.
    seen_ids: set[str] = set()
    videos: list[Path] = []
    for d in args.video_dir:
        for v in sorted(d.glob(args.pattern)):
            if v.stem in seen_ids:
                print(f"[dedupe] skipping {v} — id '{v.stem}' already queued from another dir", file=sys.stderr)
                continue
            seen_ids.add(v.stem)
            videos.append(v)
    if args.limit is not None:
        videos = videos[: args.limit]
    if not videos:
        print(f"no videos found in {args.video_dir} matching {args.pattern}", file=sys.stderr)
        return 2
    print(f"[batch] queued {len(videos)} videos from {len(args.video_dir)} dir(s)")

    asr_kwargs = dict(
        model=args.model,
        device="cuda",
        compute_type=args.compute_type,
        language=args.language,
        beam_size=args.beam_size,
        batch_size=args.batch_size,
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    diar_kwargs = None
    if not args.no_diarize:
        diar_kwargs = dict(
            model=args.diar_model,
            device="cuda",
            max_speakers=args.max_speakers,
        )

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    summary = run_batch(
        videos=videos,
        work_dir=args.work_dir,
        log_file=args.log_file,
        asr_kwargs=asr_kwargs,
        diar_kwargs=diar_kwargs,
        run_tag=args.run_tag,
        gpus=gpus,
        skip_finished=not args.no_resume,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("fail", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
