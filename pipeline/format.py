"""Output formats: SRT subtitles and CSV per turn from a TranscriptionResult."""

from __future__ import annotations

import csv
from pathlib import Path

from .schema import TranscriptionResult


def _ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds - h * 3600 - m * 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


def to_srt(result: TranscriptionResult, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for i, s in enumerate(result.segments, 1):
        speaker = f"[{s.speaker}] " if s.speaker else ""
        lines.append(str(i))
        lines.append(f"{_ts(s.start)} --> {_ts(s.end)}")
        lines.append(f"{speaker}{s.text}")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def to_csv(result: TranscriptionResult, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seg_id", "start", "end", "speaker", "text", "avg_logprob", "no_speech_prob", "compression_ratio"])
        for s in result.segments:
            w.writerow([
                s.id, f"{s.start:.3f}", f"{s.end:.3f}", s.speaker or "",
                s.text,
                f"{s.avg_logprob:.4f}" if s.avg_logprob is not None else "",
                f"{s.no_speech_prob:.4f}" if s.no_speech_prob is not None else "",
                f"{s.compression_ratio:.4f}" if s.compression_ratio is not None else "",
            ])
