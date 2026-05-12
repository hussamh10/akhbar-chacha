#!/usr/bin/env python
"""Transcribe a single video. CLI entrypoint for one-off runs and quick tests."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pipeline.asr import AsrConfig
from pipeline.diarize import DiarizeConfig
from pipeline.runner import run


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Transcribe an Urdu news video.")
    p.add_argument("video", type=Path, help="Path to video file")
    p.add_argument("--video-id", type=str, default=None, help="Override video_id (default: filename stem)")
    p.add_argument("--work-dir", type=Path, default=REPO_ROOT / "work")
    p.add_argument("--run-tag", type=str, default="default", help="Sub-directory under work/<id>/ for this run's outputs")
    p.add_argument("--model", type=str, default="large-v3")
    p.add_argument("--language", type=str, default="ur")
    p.add_argument("--beam-size", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--compute-type", type=str, default="float16")
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--initial-prompt", type=str, default=None)
    p.add_argument("--no-vad", action="store_true")
    p.add_argument("--multilingual", action="store_true")
    p.add_argument("--no-diarize", action="store_true")
    p.add_argument("--diar-model", type=str, default="pyannote/speaker-diarization-community-1")
    p.add_argument("--min-speakers", type=int, default=None)
    p.add_argument("--max-speakers", type=int, default=None)
    p.add_argument("--force", action="store_true", help="Force re-run all stages")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.video.exists():
        print(f"video not found: {args.video}", file=sys.stderr)
        return 2

    video_id = args.video_id or args.video.stem
    asr_cfg = AsrConfig(
        model=args.model,
        device="cuda",
        device_index=args.device_index,
        compute_type=args.compute_type,
        language=args.language,
        beam_size=args.beam_size,
        batch_size=args.batch_size,
        vad_filter=not args.no_vad,
        initial_prompt=args.initial_prompt,
        multilingual=args.multilingual,
    )
    diar_cfg = None if args.no_diarize else DiarizeConfig(
        model=args.diar_model,
        device_index=args.device_index,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )

    status = run(
        src_video=args.video,
        video_id=video_id,
        work_dir=args.work_dir,
        asr_cfg=asr_cfg,
        diar_cfg=diar_cfg,
        run_tag=args.run_tag,
        force_audio=args.force,
        force_asr=args.force,
        force_diar=args.force,
    )
    print(json.dumps(status, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
