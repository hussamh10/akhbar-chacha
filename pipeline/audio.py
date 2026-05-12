"""Audio extraction from video files for ASR.

Extracts mono 16 kHz signed-16 PCM WAV from any container ffmpeg can read.
Skips files lacking an audio stream and surfaces that as has_audio=False.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AudioInfo:
    src: Path
    wav: Path | None
    duration_s: float
    sample_rate: int
    channels: int
    has_audio: bool


def _safe_path(p: Path) -> str:
    """ffmpeg/ffprobe interpret leading '-' as a flag; force absolute path or './' prefix."""
    s = str(p)
    if s.startswith("-"):
        return f"./{s}" if not p.is_absolute() else s
    return s


def probe(src: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", _safe_path(src),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def has_audio_stream(src: Path) -> bool:
    info = probe(src)
    return any(s.get("codec_type") == "audio" for s in info.get("streams", []))


def extract(src: Path, out_wav: Path, sample_rate: int = 16000, force: bool = False) -> AudioInfo:
    """Extract mono PCM WAV at sample_rate. Returns AudioInfo (has_audio=False if no audio stream)."""
    if not has_audio_stream(src):
        return AudioInfo(src=src, wav=None, duration_s=0.0, sample_rate=0, channels=0, has_audio=False)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if out_wav.exists() and not force:
        info = probe(out_wav)
        a = next(s for s in info["streams"] if s["codec_type"] == "audio")
        return AudioInfo(
            src=src, wav=out_wav,
            duration_s=float(info["format"].get("duration", 0.0)),
            sample_rate=int(a["sample_rate"]),
            channels=int(a["channels"]),
            has_audio=True,
        )

    cmd = [
        "ffmpeg", "-y", "-i", _safe_path(src),
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        "-loglevel", "error",
        _safe_path(out_wav),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)

    info = probe(out_wav)
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    return AudioInfo(
        src=src, wav=out_wav,
        duration_s=float(info["format"].get("duration", 0.0)),
        sample_rate=int(a["sample_rate"]),
        channels=int(a["channels"]),
        has_audio=True,
    )
